#!/usr/bin/env python
"""Step 5 - dynamic K-fold cross-validation: zero-shot vs. LoRA, hedging, robustness.

For each fold of a freshly drawn field-grouped split of the CV pool:

1. zero-shot BLIP baseline on the test fold (captions; VQA with in-distribution
   and held-out paraphrased questions)
2. LoRA fine-tuning of the caption model and of the VQA model on the training
   fold (10% of its fields held out for epoch selection), then the same tests
3. (``train.hard_ablation_folds``) VQA LoRA trained *without* hedged targets
4. (``robustness.folds``) image-perturbation robustness on a test subset

Every stage writes ``<run>/fold<k>/<stage>.json``; re-running with
``--resume <run>`` skips finished stages (the run's own split seed is re-used
so that a resumed run stays consistent - a *new* run always draws new folds).

    python scripts/05_cross_validate.py                 # new run, new folds
    python scripts/05_cross_validate.py --resume results/cv_run_20261024-1200
"""
import argparse
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.data.splits import dynamic_group_folds, fingerprint, inner_split, stratified_sample  # noqa: E402
from agriblip.evaluate import mean_std, predict_captions, predict_vqa, score_captions, score_vqa  # noqa: E402
from agriblip.pipeline import (Logger, base_model, cache_for, load_data, load_json, lora_model,  # noqa: E402
                               save_json, setup)
from agriblip.train import train_caption, train_vqa  # noqa: E402


class Run:
    def __init__(self, run_dir: Path, log):
        self.dir, self.log = run_dir, log

    def stage(self, fold, name, fn):
        path = self.dir / f"fold{fold}" / f"{name}.json"
        if path.exists():
            self.log(f"fold {fold}: {name} already done - skipping")
            return load_json(path)
        t0 = time.time()
        res = fn()
        gc.collect()  # LoRA models created inside a stage hold reference cycles; free them right away
        res["_minutes"] = (time.time() - t0) / 60
        save_json(res, path)
        self.log(f"fold {fold}: {name} done in {res['_minutes']:.1f} min -> "
                 + ", ".join(f"{k}={v:.4f}" for k, v in res.get("metrics", {}).items()
                             if k in ("acc", "rank_acc", "lenient", "bleu4", "rougeL", "cider", "mention_f1")))
        return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", default=None)
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="only run these folds")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    setup(cfg)

    if args.resume:
        run_dir = Path(args.resume)
        meta = load_json(run_dir / "meta.json")
        split_seed = meta["split_seed"]
    else:
        run_dir = Path(cfg.paths.results_dir) / f"cv_run_{time.strftime('%Y%m%d-%H%M')}"
        split_seed = cfg.cv.seed
        meta = None
    log = Logger(run_dir / "log.txt")
    run = Run(run_dir, log)
    sweep_file = Path(cfg.paths.results_dir) / "lora_sweep" / "sweep.json"
    if cfg.lora.get("from_sweep") and sweep_file.exists():
        # hyper-parameters chosen on the field-disjoint development pool (never on CV data)
        rows = [r for r in load_json(sweep_file)["rows"] if r["name"] != "zero-shot"]
        best = max(rows, key=lambda r: (round(r["acc"], 3), -r["trainable_params"]))
        cfg["lora"].update(r=best["r"], alpha=2 * best["r"], targets=best["targets"], lr=best["lr"])
        log(f"LoRA setting from dev-pool sweep: {best['name']} (dev acc {best['acc']:.4f})")

    pools, qa, captions = load_data(cfg)
    cv = pools[pools.pool == "cv"].reset_index(drop=True)
    if cfg.cv.get("n_tiles") and cfg.cv.n_tiles < len(cv):  # fixed (seeded) subsample of the pool
        cv = stratified_sample(cv, cfg.cv.n_tiles, np.random.default_rng(cfg.seed)).reset_index(drop=True)
    split_seed, folds = dynamic_group_folds(cv, cfg.cv.n_folds, split_seed)
    fold_ids = [(list(cv.image_id[tr]), list(cv.image_id[te])) for tr, te in folds]
    if meta is None:
        meta = {"split_seed": split_seed, "config": cfg.to_dict(), "started": time.ctime(),
                "folds": [{"n_train": len(a), "n_test": len(b), "test_fingerprint": fingerprint(b),
                           "test_fields": int(cv[cv.image_id.isin(b)].field_id.nunique())}
                          for a, b in fold_ids]}
        save_json(meta, run_dir / "meta.json")
        # audit record only: never read back as an input split
        save_json({f"fold{k}": b for k, (_, b) in enumerate(fold_ids)}, run_dir / "fold_membership_audit.json")
    log(f"run {run_dir.name}: split seed {split_seed}; folds "
        + "; ".join(f"{f['n_train']}/{f['n_test']} tiles" for f in meta["folds"]))

    qa_by_tile = {}
    for q in qa:
        qa_by_tile.setdefault(q["image_id"], []).append(q)

    # zero-shot models and frozen-ViT embedding caches (shared by every fold)
    zs_cap, tok = base_model("caption", cfg)
    zs_vqa, _ = base_model("vqa", cfg)
    log("encoding CV pool with the caption ViT ...")
    cap_cache = cache_for("caption", zs_cap, cv, cfg, f"cv{len(cv)}")
    log("encoding CV pool with the VQA ViT ...")
    vqa_cache = cache_for("vqa", zs_vqa, cv, cfg, f"cv{len(cv)}")

    for k, (tr_ids, te_ids) in enumerate(fold_ids):
        if args.folds is not None and k not in args.folds:
            continue
        tr_df = cv[cv.image_id.isin(tr_ids)].reset_index(drop=True)
        a, b = inner_split(tr_df, cfg.cv.inner_val_frac, split_seed + k)
        fit_ids, val_ids = list(tr_df.image_id[a]), list(tr_df.image_id[b])
        items = lambda ids: [q for i in ids for q in qa_by_tile[i]]  # noqa: E731
        te_items = items(te_ids)
        fdir = run_dir / f"fold{k}"
        fdir.mkdir(parents=True, exist_ok=True)
        log(f"=== fold {k}: fit {len(fit_ids)} / val {len(val_ids)} / test {len(te_ids)} tiles; "
            f"{len(te_items)} test QA pairs")

        def caption_eval(model, tag):
            preds = predict_captions(model, tok, cap_cache, te_ids, cfg, log=log)
            pd.Series(preds).to_json(fdir / f"{tag}_captions.json", indent=1)
            return {"metrics": score_captions(preds, captions)}

        def vqa_eval(model, tag):
            out = {}
            for field in ("question", "paraphrase"):
                df = predict_vqa(model, tok, vqa_cache, te_items, cfg, field=field, log=log)
                df.to_csv(fdir / f"{tag}_vqa_{field}.csv.gz", index=False)
                out["metrics" if field == "question" else "metrics_paraphrase"] = score_vqa(df)
            return out

        run.stage(k, "zeroshot_caption", lambda: caption_eval(zs_cap, "zeroshot"))
        run.stage(k, "zeroshot_vqa", lambda: vqa_eval(zs_vqa, "zeroshot"))

        def lora_caption():
            model, _, info = lora_model("caption", cfg)
            hist = train_caption(model, tok, cap_cache, fit_ids, captions, cfg, val_ids=val_ids,
                                 hedge=cfg.train.hedge_targets, seed=split_seed + k, log=log)
            model.save_pretrained(fdir / "adapter_caption")
            res = caption_eval(model, "lora")
            return {**res, "train": hist, "params": info}

        def lora_vqa(hedge=True, tag="lora"):
            def fn():
                model, _, info = lora_model("vqa", cfg)
                hist = train_vqa(model, tok, vqa_cache, items(fit_ids), cfg, val_items=items(val_ids),
                                 hedge=hedge, seed=split_seed + k, log=log)
                model.save_pretrained(fdir / f"adapter_{tag}_vqa")
                res = vqa_eval(model, tag)
                return {**res, "train": hist, "params": info}
            return fn

        run.stage(k, "lora_caption", lora_caption)
        run.stage(k, "lora_vqa", lora_vqa(hedge=cfg.train.hedge_targets))
        if k in cfg.train.get("hard_ablation_folds", []):
            run.stage(k, "lora_hard_vqa", lora_vqa(hedge=False, tag="lora_hard"))
        if k in cfg.robustness.folds:
            run.stage(k, "robustness", lambda: robustness(cfg, k, te_ids, cv, qa_by_tile, captions, zs_cap,
                                                          zs_vqa, tok, fdir, log))
    summarize(run_dir, cfg, log)


def robustness(cfg, k, te_ids, cv, qa_by_tile, captions, zs_cap, zs_vqa, tok, fdir, log):
    """Clean vs. perturbed images on a random subset of the test fold, zero-shot and LoRA."""
    from peft import PeftModel

    rng = random.Random(k)
    sub = sorted(rng.sample(te_ids, min(cfg.robustness.n_images, len(te_ids))))
    sub_df = cv[cv.image_id.isin(sub)]
    items = [q for i in sub for q in qa_by_tile[i]]
    lora_cap = PeftModel.from_pretrained(base_model("caption", cfg)[0], fdir / "adapter_caption").eval()
    lora_vqa = PeftModel.from_pretrained(base_model("vqa", cfg)[0], fdir / "adapter_lora_vqa").eval()
    out = {"n_tiles": len(sub), "n_qa": len(items), "results": []}
    for pert in ["clean"] + list(cfg.robustness.perturbations):
        name = f"fold{k}_robust{len(sub)}"
        bf = bool(cfg.robustness.get("vit_bf16", False))
        cc = cache_for("caption", zs_cap, sub_df, cfg, name, perturbation=pert, bf16=bf)
        vc = cache_for("vqa", zs_vqa, sub_df, cfg, name, perturbation=pert, bf16=bf)
        for tag, cm, vm in (("zeroshot", zs_cap, zs_vqa), ("lora", lora_cap, lora_vqa)):
            preds = predict_captions(cm, tok, cc, sub, cfg, log=lambda *_: None)
            cmet = score_captions(preds, captions)
            vmet = score_vqa(predict_vqa(vm, tok, vc, items, cfg, log=lambda *_: None))
            out["results"].append({"perturbation": pert, "model": tag, "caption": cmet, "vqa": vmet})
            log(f"  robustness {pert:18s} {tag:8s} vqa acc={vmet['acc']:.4f} rank={vmet['rank_acc']:.4f} "
                f"caption bleu4={cmet['bleu4']:.4f} mentionF1={cmet['mention_f1']:.4f}")
    return out


def summarize(run_dir: Path, cfg, log):
    rows = {}
    for f in sorted(run_dir.glob("fold*/*.json")):
        if f.parent.name.startswith("fold") and f.stem != "robustness":
            d = json.loads(f.read_text())
            for key in ("metrics", "metrics_paraphrase"):
                if key in d:
                    rows.setdefault(f"{f.stem}:{key}", []).append(d[key])
    summary = {name: mean_std(v) for name, v in rows.items()}
    summary["_n_folds_completed"] = {name: len(v) for name, v in rows.items()}
    save_json(summary, run_dir / "summary.json")
    log(f"summary written to {run_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
