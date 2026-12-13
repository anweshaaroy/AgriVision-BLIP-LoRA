#!/usr/bin/env python
"""Reference point: how much anomaly-type information do the *frozen* BLIP image features carry?

Logistic regression on [CLS ; mean patch token] of the cached ViT output predicts the
dominant anomaly type (9-way), with field-grouped 5-fold cross-validation. This is not
a VQA model; it bounds what a frozen-ViT adaptation (our LoRA setting) can extract.

    python scripts/08_linear_probe.py --cache work/emb/vqa_dev400_clean.npy
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agriblip.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--C", type=float, default=0.05)
    args = ap.parse_args()
    cfg = load_config(args.config)
    arr = np.load(args.cache, mmap_mode="r")
    ids = json.loads(Path(args.cache).with_suffix(".json").read_text())
    pools = pd.read_csv(Path(cfg.paths.work_dir) / "pools.csv", keep_default_na=False).set_index("image_id")
    X = np.concatenate([arr[:, 0, :].astype(np.float32), arr[:, 1:, :].astype(np.float32).mean(1)], 1)
    y = pools.loc[ids, "dominant"].to_numpy()
    groups = pools.loc[ids, "field_id"].to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000))
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5))
    res = {"cache": Path(args.cache).name, "n_tiles": len(ids), "accuracy": float((pred == y).mean()),
           "majority_baseline": float(pd.Series(y).value_counts(normalize=True).max())}
    out = Path(cfg.paths.results_dir) / f"linear_probe_{Path(args.cache).stem}.json"
    out.write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
