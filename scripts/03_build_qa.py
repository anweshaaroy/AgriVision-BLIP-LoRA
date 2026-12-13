#!/usr/bin/env python
"""Step 3 - auto-generate VQA pairs and captions from the anomaly masks.

Generates QA/caption data for the experiment pools (``work/qa.json``) and, for
reference, statistics of the QA set obtained from *all* 75k labelled tiles
(``results/qa_dataset_stats.json``).

    python scripts/03_build_qa.py
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.constants import CLASSES  # noqa: E402
from agriblip.data.qa_generation import build_qa  # noqa: E402


def summarize(qa, caps, tiles):
    by_type = Counter(q["qtype"] for q in qa)
    amb = Counter(q["qtype"] for q in qa if q["ambiguous"])
    answers = {t: Counter(q["answer"] for q in qa if q["qtype"] == t).most_common() for t in by_type}
    hedged_caps = sum(c["hedge"][0] != c["hard"][0] for c in caps.values())
    return {
        "n_tiles": int(len(tiles)), "n_fields": int(tiles.field_id.nunique()),
        "n_qa": len(qa), "qa_per_tile": len(qa) / max(len(tiles), 1),
        "by_type": dict(by_type), "ambiguous_by_type": dict(amb),
        "answer_distribution": answers,
        "n_captions": len(caps) * len(next(iter(caps.values()))["hedge"]),
        "tiles_with_hedged_caption": int(hedged_caps),
        "tiles_per_class": {c: int((tiles[f"cov_{c}"] > 0).sum()) for c in CLASSES},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    work, res = Path(cfg.paths.work_dir), Path(cfg.paths.results_dir)
    res.mkdir(parents=True, exist_ok=True)

    pools = pd.read_csv(work / "pools.csv", keep_default_na=False)
    qa, caps = build_qa(pools, cfg.qa, cfg.seed)
    pool_of = dict(zip(pools.image_id, pools.pool))
    for q in qa:
        q["pool"] = pool_of[q["image_id"]]
    (work / "qa.json").write_text(json.dumps({"qa": qa, "captions": caps}))
    stats = {p: summarize([q for q in qa if q["pool"] == p], {i: caps[i] for i in pools[pools.pool == p].image_id},
                          pools[pools.pool == p]) for p in ("cv", "dev")}

    # the same generator applied to every labelled tile (scale of the auto-generated dataset)
    ann = pd.read_csv(work / "annotations.csv.gz", keep_default_na=False)
    ann = ann[ann.valid_frac >= cfg.data.min_valid_frac]
    qa_all, caps_all = build_qa(ann, cfg.qa, cfg.seed)
    stats["all_labelled_tiles"] = summarize(qa_all, caps_all, ann)
    (res / "qa_dataset_stats.json").write_text(json.dumps(stats, indent=1))

    for k, s in stats.items():
        print(f"[{k}] {s['n_tiles']} tiles, {s['n_qa']} QA pairs ({s['qa_per_tile']:.2f}/tile), "
              f"by type {s['by_type']}, ambiguous {s['ambiguous_by_type']}")
    ex = [q for q in qa if q["pool"] == "cv"][:12]
    for q in ex:
        print(f"  {q['question']!r:60s} -> {q['answer']!r} (hard: {q['answer_hard']!r}, ambiguous={q['ambiguous']})")
    print("  caption:", caps[ex[0]["image_id"]]["hedge"][0])


if __name__ == "__main__":
    main()
