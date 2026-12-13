#!/usr/bin/env python
"""Inference: caption an aerial tile and answer questions with zero-shot BLIP or a trained LoRA adapter.

Examples
    # zero-shot
    python scripts/07_predict.py --image tile.jpg --question "is there standing water in this field?"
    # with the adapters saved by a CV run (fold 0)
    python scripts/07_predict.py --image tile.jpg \
        --caption-adapter results/cv_run_X/fold0/adapter_caption \
        --vqa-adapter results/cv_run_X/fold0/adapter_lora_vqa \
        --question "how severe is the drydown in this field?" --question "where is the weed cluster located?"

For each question the closed-set answer distribution of its question type is
printed as well (useful to see *how sure* the model is, e.g. mild vs moderate).
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.data.images import to_blip_tensor  # noqa: E402
from agriblip.data.qa_generation import CANDIDATES  # noqa: E402
from agriblip.models.blip_tasks import CaptionHead, VQAHead, _base  # noqa: E402
from agriblip.pipeline import base_model, setup  # noqa: E402


def guess_qtype(q: str) -> str:
    q = q.lower()
    if q.startswith(("where", "which region", "in which part")):
        return "location"
    if any(w in q for w in ("how severe", "how much", "extent", "how bad", "degree")):
        return "severity"
    if q.startswith(("what", "which", "name")):
        return "identification"
    return "presence"


def load(task, cfg, adapter):
    model, tok = base_model(task, cfg)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).eval()
    return model, tok


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image", required=True, nargs="+")
    ap.add_argument("--question", action="append", default=[])
    ap.add_argument("--caption-adapter", default=None)
    ap.add_argument("--vqa-adapter", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    setup(cfg)

    cap_model, tok = load("caption", cfg, args.caption_adapter)
    vqa_model, _ = load("vqa", cfg, args.vqa_adapter) if args.question else (None, None)
    for path in args.image:
        x = to_blip_tensor(Image.open(path).convert("RGB"), cfg.data.image_size)[None]
        emb = _base(cap_model).vision_model(pixel_values=x).last_hidden_state  # fp32 ViT, as in the experiments
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            caption = CaptionHead(cap_model, tok).generate(emb, num_beams=cfg.eval.caption_beams,
                                                           max_new_tokens=cfg.eval.caption_max_new_tokens)[0]
        print(f"\n{path}\n  caption: {caption}")
        if not args.question:
            continue
        emb = _base(vqa_model).vision_model(pixel_values=x).last_hidden_state
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=cfg.train.bf16):
            qtypes = [guess_qtype(q) for q in args.question]
            answers, lps = VQAHead(vqa_model, tok).answer(emb, [args.question], [CANDIDATES[t] for t in qtypes])
        for q, t, a, lp in zip(args.question, qtypes, answers, lps):
            p = torch.softmax(lp, 0)
            top = sorted(zip(CANDIDATES[t], p.tolist()), key=lambda z: -z[1])[:4]
            print(f"  Q: {q}\n     A: {a}    ({t} distribution: " + ", ".join(f"{c} {v:.2f}" for c, v in top) + ")")


if __name__ == "__main__":
    main()
