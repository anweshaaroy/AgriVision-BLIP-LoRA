"""Inference + scoring for captions and VQA (zero-shot or LoRA), on cached embeddings."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from .constants import QTYPES, SEVERITIES
from .data.qa_generation import CANDIDATES
from .eval.hedging import caption_hedging, probabilistic_hedging, verbal_hedging
from .eval.metrics import caption_metrics, is_hedged, mention_metrics, score_vqa_item
from .models.blip_tasks import CaptionHead, VQAHead


@torch.no_grad()
def predict_captions(model, tok, cache, ids, cfg, bs=8, log=print, **gen_kwargs):
    model.eval()
    head = CaptionHead(model, tok)
    preds, t0 = {}, time.time()
    gen = dict(num_beams=cfg.eval.caption_beams, max_new_tokens=cfg.eval.caption_max_new_tokens,
               min_new_tokens=cfg.eval.caption_min_length)
    gen.update(gen_kwargs)
    for s in range(0, len(ids), bs):
        b = ids[s:s + bs]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            texts = head.generate(cache.get(b), **gen)
        preds.update(zip(b, texts))
        if (s // bs) % 25 == 0:
            log(f"    captioned {s + len(b)}/{len(ids)} ({(time.time() - t0) / (s + len(b)):.2f}s/tile)")
    return preds


def score_captions(preds, captions) -> dict:
    ids = sorted(preds)
    m = caption_metrics(preds, {i: captions[i]["hedge"] for i in ids})
    m.update(mention_metrics(preds, {i: captions[i]["mentions"] for i in ids}))
    hedged_ref = {i: captions[i]["hedge"][0] != captions[i]["hard"][0] for i in ids}
    m.update(caption_hedging(preds, hedged_ref))
    m["n"] = len(ids)
    return m


@torch.no_grad()
def predict_vqa(model, tok, cache, items, cfg, field="question", rank=True, log=print, tiles_per_batch=16):
    """Generated answer (+ ranked closed-set answer and severity distribution) for every item."""
    model.eval()
    head = VQAHead(model, tok)
    groups = defaultdict(list)
    for it in items:
        groups[it["image_id"]].append(it)
    tiles = list(groups)
    rows, t0 = [], time.time()
    for s in range(0, len(tiles), tiles_per_batch):
        chunk = tiles[s:s + tiles_per_batch]
        its = [it for i in chunk for it in groups[i]]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            gen, lps = head.answer(cache.get(chunk), [[it[field] for it in groups[i]] for i in chunk],
                                   [CANDIDATES[it["qtype"]] for it in its] if rank else None,
                                   max_new_tokens=cfg.eval.vqa_max_new_tokens)
        lps = lps or [None] * len(its)
        for it, g, lp in zip(its, gen, lps):
            r = {k: it[k] for k in ("qid", "image_id", "qtype", "cls", "answer", "answer_hard", "acceptable",
                                    "ambiguous", "coverage")}
            r["question"] = it[field]
            r["pred"] = g
            r.update(score_vqa_item(g, it))
            r["hedged"] = is_hedged(g)
            if lp is not None:
                cands = CANDIDATES[it["qtype"]]
                p = torch.softmax(lp, 0).numpy()
                r["rank_pred"] = cands[int(p.argmax())]
                r["rank_acc"] = float(r["rank_pred"] in it["acceptable"])
                r["sev_probs"] = p.tolist() if it["qtype"] == "severity" else None
            rows.append(r)
        if (s // tiles_per_batch) % 10 == 0:
            done = s + len(chunk)
            log(f"    answered {done}/{len(tiles)} tiles ({(time.time() - t0) / done:.2f}s/tile)")
    return pd.DataFrame(rows)


def score_vqa(df: pd.DataFrame) -> dict:
    out = {"n": len(df)}
    for k in ("acc", "em", "lenient", "rank_acc"):
        if k in df:
            out[k] = float(df[k].mean())
    for qt in QTYPES:
        d = df[df.qtype == qt]
        if len(d):
            out[f"acc_{qt}"] = float(d.acc.mean())
            out[f"lenient_{qt}"] = float(d.lenient.mean())
            if "rank_acc" in d:
                out[f"rank_acc_{qt}"] = float(d.rank_acc.mean())
    # yes/no balance check: accuracy of always answering "yes"
    pres = df[df.qtype == "presence"]
    if len(pres):
        out["presence_yes_rate_pred"] = float((pres.pred.str.strip().str.lower() == "yes").mean())
    out.update({f"hedge_{k}": v for k, v in verbal_hedging(df).items()})
    if "sev_probs" in df:
        out.update({f"prob_{k}": v for k, v in probabilistic_hedging(df).items()})
    return out


def severity_level_index(answer: str) -> int:
    return SEVERITIES.index(answer) if answer in SEVERITIES else -1


def mean_std(dicts: list[dict]) -> dict:
    keys = sorted({k for d in dicts for k, v in d.items() if isinstance(v, (int, float))})
    out = {}
    for k in keys:
        vals = np.array([d[k] for d in dicts if k in d and d[k] is not None], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals):
            out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                      "folds": [float(v) for v in vals]}
    return out
