#!/usr/bin/env python
"""Decoding ablation for captions on one fold of a finished CV run.

Compares BLIP's default beam search (3 beams, used in all main results) with beam
search + ``no_repeat_ngram_size=3`` and with greedy decoding, for the zero-shot and
the LoRA caption model of that fold (same test tiles, same cached embeddings).

    python scripts/09_caption_decoding.py --run results/cv_run_<timestamp> --fold 0
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.evaluate import predict_captions, score_captions  # noqa: E402
from agriblip.pipeline import base_model, cache_for, load_data, save_json, setup  # noqa: E402

VARIANTS = {
    "beam3": dict(),
    "beam3_norepeat3": dict(no_repeat_ngram_size=3),
    "greedy": dict(num_beams=1),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N test tiles")
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup(cfg)
    run = Path(args.run)
    fdir = run / f"fold{args.fold}"
    test_ids = json.loads((run / "fold_membership_audit.json").read_text())[f"fold{args.fold}"][:args.limit]
    pools, _, captions = load_data(cfg)
    n_cv = sum(len(v) for v in json.loads((run / "fold_membership_audit.json").read_text()).values())
    cv = pools[pools.image_id.isin(set(sum(json.loads((run / "fold_membership_audit.json").read_text()).values(), [])))]

    from peft import PeftModel
    zs, tok = base_model("caption", cfg)
    cache = cache_for("caption", zs, cv.set_index("image_id").loc[sorted(cv.image_id)].reset_index(), cfg, f"cv{n_cv}")
    lora = PeftModel.from_pretrained(base_model("caption", cfg)[0], fdir / "adapter_caption").eval()
    rows = []
    for name, kw in VARIANTS.items():
        for tag, model in (("zeroshot", zs), ("lora", lora)):
            saved = fdir / f"{tag}_captions.json"
            if name == "beam3" and saved.exists():  # identical setting to the main run: reuse
                preds = {i: p for i, p in json.loads(saved.read_text()).items() if i in set(test_ids)}
            else:
                preds = predict_captions(model, tok, cache, test_ids, cfg, log=lambda *_: None, **kw)
                if args.limit is None:
                    pd.Series(preds).to_json(fdir / f"{tag}_captions_{name}.json", indent=1)
            m = score_captions(preds, captions)
            rows.append({"decoding": name, "model": tag, **m})
            print(f"{name:16s} {tag:8s} bleu4={m['bleu4']:.4f} rougeL={m['rougeL']:.4f} cider={m['cider']:.4f} "
                  f"mentionP={m['mention_p']:.4f} mentionR={m['mention_r']:.4f} F1={m['mention_f1']:.4f}", flush=True)
    out = fdir / ("caption_decoding.json" if args.limit is None else f"caption_decoding_limit{args.limit}.json")
    save_json({"fold": args.fold, "n_tiles": len(test_ids), "rows": rows}, out)


if __name__ == "__main__":
    main()
