#!/usr/bin/env python
"""Step 1 - compute per-tile anomaly statistics for all labelled tiles.

Reads the boundary/mask/label PNGs of the pooled train+val tiles (75,278 tiles)
and writes one row per tile (coverage, region and blob count per anomaly type).

    python scripts/01_annotation_stats.py --config configs/default.yaml
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.constants import CLASSES  # noqa: E402
from agriblip.data.annotations import build_annotation_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N tiles per split")
    args = ap.parse_args()
    cfg = load_config(args.config)

    t0 = time.time()
    df = build_annotation_table(cfg.paths.data_root, splits=cfg.data.source_splits, limit=args.limit)
    out = Path(cfg.paths.work_dir) / "annotations.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(df)} tiles from {df.field_id.nunique()} fields in {time.time() - t0:.0f}s -> {out}")
    print("tiles containing each anomaly type:")
    for c in CLASSES:
        print(f"  {c:22s} {(df[f'cov_{c}'] > 0).sum():6d}")
    print(f"  {'(no anomaly)':22s} {(df.n_types == 0).sum():6d}")


if __name__ == "__main__":
    main()
