"""Glue shared by the experiment scripts: data loading, models, caches, result I/O."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd
import torch

from .models.blip_loader import load_blip
from .models.embedding_cache import build_cache
from .models.lora import apply_lora, count_parameters


def setup(cfg):
    torch.set_num_threads(int(cfg.train.threads))
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    for name in ("transformers", "peft"):
        logging.getLogger(name).setLevel(logging.ERROR)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
    except Exception:  # pragma: no cover
        pass


def load_data(cfg):
    work = Path(cfg.paths.work_dir)
    pools = pd.read_csv(work / "pools.csv", keep_default_na=False)
    d = json.loads((work / "qa.json").read_text())
    return pools, d["qa"], d["captions"]


def base_model(task, cfg):
    return load_blip(task, cfg.paths.ckpt_dir, cfg.data.image_size)


def lora_model(task, cfg, r=None, alpha=None, dropout=None, targets=None):
    model, tok = base_model(task, cfg)
    r = r or cfg.lora.r
    alpha = alpha or cfg.lora.alpha
    model = apply_lora(model, r=r, alpha=alpha,
                       dropout=cfg.lora.dropout if dropout is None else dropout,
                       targets=targets or cfg.lora.targets)
    trainable, total = count_parameters(model)
    return model, tok, {"trainable_params": trainable, "total_params": total}


def cache_for(task, model, tiles_df, cfg, name, perturbation="clean", bf16=None):
    """Embedding cache of ``tiles_df`` for the ViT of ``task``'s model."""
    bf16 = bool(cfg.eval.get("vit_bf16", False)) if bf16 is None else bf16
    path = Path(cfg.paths.work_dir) / "emb" / f"{task}_{name}_{perturbation}{'_bf16' if bf16 else ''}.npy"
    tiles = list(zip(tiles_df.image_id, tiles_df.orig_split))
    return build_cache(model, tiles, cfg.paths.data_root, path, size=cfg.data.image_size,
                       perturbation=perturbation, bf16=bf16)


class Logger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def __call__(self, msg: str):
        line = f"[{time.strftime('%H:%M:%S')} +{(time.time() - self.t0) / 60:6.1f}m] {msg}"
        print(line, flush=True)
        with open(self.path, "a") as fh:
            fh.write(line + "\n")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))


def load_json(path):
    return json.loads(Path(path).read_text())
