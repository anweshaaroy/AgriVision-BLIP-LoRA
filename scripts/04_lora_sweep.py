#!/usr/bin/env python
"""Step 4 - choose the LoRA rank, target modules and learning rate.

Runs on the *development pool* only (fields disjoint from the CV pool), with a
fresh field-grouped train/validation split, so CV test tiles never influence
hyper-parameters.  The VQA model is used for the sweep (it has both a text
encoder and a decoder, i.e. the larger adaptation surface); the chosen setting
is shared by the caption model.

Grid (one factor at a time around the default r=16 / q,v self+cross / 2e-4):
  rank          4, 16, 64
  targets       qv_self, qv_self_cross, all_linear
  learning rate 5e-5, 2e-4, 1e-3

    python scripts/04_lora_sweep.py [--epochs 3]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.data.splits import inner_split, resolve_seed  # noqa: E402
from agriblip.evaluate import predict_vqa, score_vqa  # noqa: E402
from agriblip.pipeline import Logger, base_model, cache_for, load_data, lora_model, save_json, setup  # noqa: E402
from agriblip.train import train_vqa  # noqa: E402

GRID = [
    dict(r=16, targets="qv_self_cross", lr=2e-4),
    dict(r=4, targets="qv_self_cross", lr=2e-4),
    dict(r=64, targets="qv_self_cross", lr=2e-4),
    dict(r=16, targets="qv_self", lr=2e-4),
    dict(r=16, targets="all_linear", lr=2e-4),
    dict(r=16, targets="qv_self_cross", lr=5e-5),
    dict(r=16, targets="qv_self_cross", lr=1e-3),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", default="auto")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    setup(cfg)
    if args.epochs:
        cfg["train"]["vqa_epochs"] = args.epochs
    out_dir = Path(cfg.paths.results_dir) / "lora_sweep"
    log = Logger(out_dir / "log.txt")

    pools, qa, _ = load_data(cfg)
    dev = pools[pools.pool == "dev"].reset_index(drop=True)
    seed = resolve_seed(args.seed)
    tr, va = inner_split(dev, 0.25, seed)
    tr_ids, va_ids = set(dev.image_id[tr]), set(dev.image_id[va])
    tr_items = [q for q in qa if q["image_id"] in tr_ids]
    va_items = [q for q in qa if q["image_id"] in va_ids]
    log(f"dev pool split (seed {seed}): {len(tr_ids)} train tiles / {len(va_ids)} val tiles; "
        f"{len(tr_items)} / {len(va_items)} QA pairs")

    zs, tok = base_model("vqa", cfg)
    cache = cache_for("vqa", zs, dev, cfg, f"dev{len(dev)}")
    rows = []
    df = predict_vqa(zs, tok, cache, va_items, cfg, log=lambda *_: None)
    rows.append({"name": "zero-shot", **score_vqa(df)})
    log(f"zero-shot dev-val acc {rows[-1]['acc']:.4f}")
    del zs

    for g in GRID:
        name = f"r{g['r']}_{g['targets']}_lr{g['lr']:g}"
        cfg["lora"]["lr"] = g["lr"]
        model, tok, info = lora_model("vqa", cfg, r=g["r"], alpha=2 * g["r"], targets=g["targets"])
        t0 = time.time()
        hist = train_vqa(model, tok, cache, tr_items, cfg, val_items=va_items, seed=seed, log=lambda *_: None)
        df = predict_vqa(model, tok, cache, va_items, cfg, log=lambda *_: None)
        rows.append({"name": name, **g, **info, **score_vqa(df), "best_epoch": hist["best_epoch"],
                     "val_loss": min(h["val_loss"] for h in hist["history"]), "history": hist["history"],
                     "minutes": (time.time() - t0) / 60})
        log(f"{name:32s} trainable={info['trainable_params']:>9,d}  acc={rows[-1]['acc']:.4f}  "
            f"rank_acc={rows[-1]['rank_acc']:.4f}  val_loss={rows[-1]['val_loss']:.4f}  "
            f"({rows[-1]['minutes']:.1f} min)")
        save_json({"seed": seed, "epochs": cfg.train.vqa_epochs, "rows": rows}, out_dir / "sweep.json")
        del model


if __name__ == "__main__":
    main()
