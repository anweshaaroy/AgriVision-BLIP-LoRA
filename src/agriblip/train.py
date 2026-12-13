"""LoRA fine-tuning loops for the caption and VQA heads (on cached image embeddings)."""
from __future__ import annotations

import math
import random
import time
from collections import defaultdict

import torch

from .models.blip_tasks import CaptionHead, VQAHead


def _schedule(opt, total_steps: int, warmup_frac: float):
    warm = max(1, int(warmup_frac * total_steps))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _trainable_state(model):
    return {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}


def _load_trainable(model, state):
    params = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            params[k].copy_(v)


def _best_epoch(history):
    if all("val_loss" in r for r in history):
        return min(history, key=lambda r: r["val_loss"])["epoch"]
    return history[-1]["epoch"]


def _optimizer(model, lr, wd):
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)


def train_caption(model, tok, cache, train_ids, captions, cfg, val_ids=None, hedge=True, seed=0, log=print):
    """Fine-tune the caption decoder. ``captions[id]["hedge"|"hard"]`` hold the reference list."""
    key = "hedge" if hedge else "hard"
    head = CaptionHead(model, tok)
    bs, epochs = cfg.train.caption_batch, cfg.train.caption_epochs
    steps = epochs * math.ceil(len(train_ids) / bs)
    opt = _optimizer(model, cfg.lora.lr, cfg.lora.weight_decay)
    sched = _schedule(opt, steps, cfg.lora.warmup_frac)
    rng = random.Random(seed)
    history, best, best_state = [], float("inf"), None
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train()
        ids = list(train_ids)
        rng.shuffle(ids)
        run = 0.0
        for s in range(0, len(ids), bs):
            b = ids[s:s + bs]
            emb = cache.get(b)
            caps = [rng.choice(captions[i][key]) for i in b]  # a random reference phrasing each time
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
                loss = head.loss(emb, caps, cfg.train.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run += loss.item()
            step += 1
            if step % 25 == 0:
                log(f"    [caption] ep {ep + 1} step {step}/{steps} loss {run / ((s // bs) + 1):.4f} "
                    f"({(time.time() - t0) / step:.2f}s/step)")
        rec = {"epoch": ep + 1, "train_loss": run / math.ceil(len(ids) / bs)}
        if val_ids:
            rec["val_loss"] = caption_val_loss(model, tok, cache, val_ids, captions, key, cfg)
            if rec["val_loss"] < best:
                best, best_state = rec["val_loss"], _trainable_state(model)
        history.append(rec)
        log(f"    [caption] epoch {ep + 1}: {rec}")
    if best_state is not None:
        _load_trainable(model, best_state)
    model.eval()
    return {"history": history, "best_epoch": _best_epoch(history), "train_seconds": time.time() - t0}


@torch.no_grad()
def caption_val_loss(model, tok, cache, ids, captions, key, cfg, bs=32):
    model.eval()
    head = CaptionHead(model, tok)
    tot, n = 0.0, 0
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            tot += head.loss(cache.get(b), [captions[i][key][0] for i in b], 0.0).item() * len(b)
        n += len(b)
    return tot / max(n, 1)


def _group(items):
    g = defaultdict(list)
    for it in items:
        g[it["image_id"]].append(it)
    return g


def train_vqa(model, tok, cache, train_items, cfg, val_items=None, hedge=True, seed=0, log=print):
    """Fine-tune encoder+decoder of the VQA model; a step = all questions of ``vqa_images_per_step`` tiles."""
    key = "answer" if hedge else "answer_hard"
    head = VQAHead(model, tok)
    groups = _group(train_items)
    tiles = sorted(groups)
    per_step, epochs = cfg.train.vqa_images_per_step, cfg.train.vqa_epochs
    steps = epochs * math.ceil(len(tiles) / per_step)
    opt = _optimizer(model, cfg.lora.lr, cfg.lora.weight_decay)
    sched = _schedule(opt, steps, cfg.lora.warmup_frac)
    rng = random.Random(seed)
    history, best, best_state = [], float("inf"), None
    step, t0 = 0, time.time()
    for ep in range(epochs):
        model.train()
        rng.shuffle(tiles)
        run, nb = 0.0, 0
        for s in range(0, len(tiles), per_step):
            chunk = tiles[s:s + per_step]
            qs = [[rng.choice(it["variants"]) for it in groups[i]] for i in chunk]  # random training phrasing
            ans = [[it[key] for it in groups[i]] for i in chunk]
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
                loss = head.loss(cache.get(chunk), qs, ans, cfg.train.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            run += loss.item()
            nb += 1
            step += 1
            if step % 25 == 0:
                log(f"    [vqa] ep {ep + 1} step {step}/{steps} loss {run / nb:.4f} "
                    f"({(time.time() - t0) / step:.2f}s/step)")
        rec = {"epoch": ep + 1, "train_loss": run / max(nb, 1)}
        if val_items:
            rec["val_loss"] = vqa_val_loss(model, tok, cache, val_items, key, cfg)
            if rec["val_loss"] < best:
                best, best_state = rec["val_loss"], _trainable_state(model)
        history.append(rec)
        log(f"    [vqa] epoch {ep + 1}: {rec}")
    if best_state is not None:
        _load_trainable(model, best_state)
    model.eval()
    return {"history": history, "best_epoch": _best_epoch(history), "train_seconds": time.time() - t0}


@torch.no_grad()
def vqa_val_loss(model, tok, cache, items, key, cfg, per_batch=16):
    """Token-averaged answer loss (no label smoothing) on held-out tiles."""
    model.eval()
    head = VQAHead(model, tok)
    groups = _group(items)
    tiles = sorted(groups)
    tot, n = 0.0, 0
    for s in range(0, len(tiles), per_batch):
        chunk = tiles[s:s + per_batch]
        ans = [[it[key] for it in groups[i]] for i in chunk]
        ntok = sum(len(tok(a).input_ids) - 1 for aa in ans for a in aa)  # target tokens incl. [SEP]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            loss = head.loss(cache.get(chunk), [[it["question"] for it in groups[i]] for i in chunk], ans, 0.0)
        tot += loss.item() * ntok
        n += ntok
    return tot / max(n, 1)
