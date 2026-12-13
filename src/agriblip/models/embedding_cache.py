"""Frozen ViT image embeddings, computed once per (model, tile) and memory-mapped.

Each BLIP checkpoint has its own fine-tuned ViT, so caption and VQA models get
separate caches: ``<work_dir>/emb_<task>_<channels>_<size>.npy`` (float16,
[n_tiles, 577, 768]) plus a JSON index of tile ids.
"""
from __future__ import annotations

import json
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..data.images import load_tile, perturb, to_blip_tensor
from .blip_tasks import _base


class EmbeddingCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.ids = json.loads(self.path.with_suffix(".json").read_text())
        self.index = {i: k for k, i in enumerate(self.ids)}
        self.arr = np.load(self.path, mmap_mode="r")

    def get(self, image_ids) -> torch.Tensor:
        rows = [self.index[i] for i in image_ids]
        return torch.from_numpy(np.stack([self.arr[r] for r in rows]).astype(np.float32))

    def __contains__(self, image_id):
        return image_id in self.index


@torch.no_grad()
def encode_tiles(model, tiles, data_root, size=384, channels="rgb", perturbation="clean", batch=8,
                 bf16=False, log_every=200) -> np.ndarray:
    """ViT embeddings for ``tiles`` (iterable of (image_id, orig_split)) -> float16 array."""
    vision = _base(model).vision_model
    tiles = list(tiles)
    out = None
    t0 = time.time()

    def prep(t):
        iid, split = t
        img = perturb(load_tile(data_root, split, iid, channels), perturbation, seed=zlib.crc32(iid.encode()))
        return to_blip_tensor(img, size)

    with ThreadPoolExecutor(2) as pool:
        for s in range(0, len(tiles), batch):
            x = torch.stack(list(pool.map(prep, tiles[s:s + batch])))
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                e = vision(pixel_values=x).last_hidden_state
            e = e.float().numpy().astype(np.float16)
            if out is None:
                out = np.empty((len(tiles),) + e.shape[1:], dtype=np.float16)
            out[s:s + len(e)] = e
            if log_every and (s // batch) % max(1, log_every // batch) == 0:
                done = s + len(e)
                print(f"    encoded {done}/{len(tiles)} tiles ({(time.time() - t0) / done:.2f}s/tile)", flush=True)
    return out


def build_cache(model, tiles, data_root, path, **kw) -> EmbeddingCache:
    path = Path(path)
    tiles = list(tiles)
    if path.exists() and path.with_suffix(".json").exists():
        cache = EmbeddingCache(path)
        if all(i in cache for i, _ in tiles):
            return cache
    arr = encode_tiles(model, tiles, data_root, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    path.with_suffix(".json").write_text(json.dumps([i for i, _ in tiles]))
    return EmbeddingCache(path)
