#!/usr/bin/env python
"""Step 6 - figures and LaTeX tables for the report and the slides.

Reads a finished cross-validation run, the LoRA sweep and the QA statistics and
writes ``report/figures/*.pdf`` and ``report/tables/*.tex`` (also used by the
Beamer slides).

    python scripts/06_make_figures.py --run results/cv_run_<timestamp>
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agriblip.config import load_config  # noqa: E402
from agriblip.constants import CLASS_INFO, CLASSES, QTYPES  # noqa: E402
from agriblip.data.images import load_tile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "report" / "figures", ROOT / "report" / "tables"
C_ZS, C_LORA, C_HARD, C_RANK = "#8c8c8c", "#1f6fb4", "#e08a1e", "#6aa84f"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "savefig.dpi": 200, "font.family": "serif"})

MASK_COLORS = {"double_plant": (0.85, 0.37, 0.01), "drydown": (0.95, 0.85, 0.1), "endrow": (0.6, 0.3, 0.8),
               "nutrient_deficiency": (1.0, 0.45, 0.7), "planter_skip": (0.0, 0.8, 0.8),
               "storm_damage": (0.9, 0.1, 0.1), "water": (0.1, 0.35, 1.0), "waterway": (0.3, 0.75, 1.0),
               "weed_cluster": (0.2, 0.9, 0.2)}


def fmt(m, k, scale=100.0, digits=1, std=True):
    if k not in m:
        return "--"
    v = m[k]
    if std and v.get("std") is not None and len(v.get("folds", [])) > 1:
        return f"{scale * v['mean']:.{digits}f}\\,$\\pm$\\,{scale * v['std']:.{digits}f}"
    return f"{scale * v['mean']:.{digits}f}"


def load_fold_json(run, stage):
    return [json.loads(p.read_text()) for p in sorted(run.glob(f"fold*/{stage}.json"))]


def load_preds(run, tag, field="question"):
    """Pooled VQA predictions of all folds for a model tag (zeroshot / lora / lora_hard)."""
    import ast
    paths = sorted(run.glob(f"fold*/{tag}_vqa_{field}.csv.gz"))
    if not paths:
        return None
    df = pd.concat([pd.read_csv(p).assign(fold=p.parent.name) for p in paths], ignore_index=True)
    df["sev_probs"] = df.sev_probs.map(lambda v: json.loads(v) if isinstance(v, str) else None)
    df["acceptable"] = df.acceptable.map(ast.literal_eval)
    df["ambiguous"] = df.ambiguous.astype(str).str.lower().eq("true")
    return df


TAUS = np.round(np.arange(0.30, 1.001, 0.05), 2)


def hedge_curves(run, fold=None):
    from agriblip.eval.hedging import thresholded_hedging
    out = {}
    for tag in ("zeroshot", "lora", "lora_hard"):
        df = load_preds(run, tag)
        if df is not None and fold is not None:
            df = df[df.fold == f"fold{fold}"]
        if df is not None and len(df):
            out[tag] = [thresholded_hedging(df, float(t)) for t in TAUS]
    return out


# ----------------------------------------------------------------------------- tables
def table_main(summary, out):
    zc, lc = summary.get("zeroshot_caption:metrics", {}), summary.get("lora_caption:metrics", {})
    zv, lv = summary.get("zeroshot_vqa:metrics", {}), summary.get("lora_vqa:metrics", {})
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Metric & Zero-shot BLIP & BLIP + LoRA \\", r"\midrule",
             r"\multicolumn{3}{l}{\emph{Captioning}} \\"]
    for k, name in [("bleu1", "BLEU-1"), ("bleu4", "BLEU-4"), ("rougeL", "ROUGE-L"), ("cider", "CIDEr"),
                    ("mention_f1", "Anomaly-mention F1")]:
        lines.append(f"{name} & {fmt(zc, k)} & {fmt(lc, k)} \\\\")
    lines += [r"\midrule", r"\multicolumn{3}{l}{\emph{VQA accuracy (generated answer)}} \\"]
    for k, name in [("acc", "Overall"), ("acc_presence", "\\quad presence (yes/no)"),
                    ("acc_identification", "\\quad identification"), ("acc_severity", "\\quad severity"),
                    ("acc_location", "\\quad location"), ("lenient", "Overall, synonym-lenient"),
                    ("rank_acc", "Overall, closed-set ranking")]:
        lines.append(f"{name} & {fmt(zv, k)} & {fmt(lv, k)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def table_sweep(sweep, out, chosen=None):
    rows = sweep["rows"]
    tnames = {"qv_self": "$W_q,W_v$ (self)", "qv_self_cross": "$W_q,W_v$ (self+cross)", "all_linear": "all linear"}
    base = rows[1] if len(rows) > 1 else None  # first grid point = default setting
    lines = [r"\begin{tabular}{llrlrrr}", r"\toprule",
             r"Varied & targets & $r$ & LR & trainable & val.\ loss & acc.\ (\%) \\", r"\midrule"]
    for r in rows:
        if r["name"] == "zero-shot":
            lines.append(f"zero-shot & -- & -- & -- & 0 & -- & {100 * r['acc']:.1f} \\\\")
            continue
        if r is base:
            what = "default"
        elif r["r"] != base["r"]:
            what = "rank"
        elif r["targets"] != base["targets"]:
            what = "targets"
        else:
            what = "LR"
        lr = f"{r['lr']:.0e}".replace("e-0", "e-")
        cells = [what, tnames.get(r["targets"], r["targets"]), str(r["r"]), lr,
                 f"{r['trainable_params'] / 1e6:.2f}M", f"{r['val_loss']:.3f}", f"{100 * r['acc']:.1f}"]
        if chosen and r["name"] == chosen:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def table_hedging(run, out):
    """Hedging metrics on severity+identification items: 3-fold means, plus a like-for-like fold-0 comparison."""
    keys = ["hedge_hedge_rate_ambiguous", "hedge_hedge_rate_clear", "hedge_acc_ambiguous", "hedge_acc_clear",
            "prob_entropy_ambiguous", "prob_entropy_clear", "prob_entropy_auroc", "prob_ece", "prob_ordinal_mae"]

    def agg(stage, fold=None):
        ms = [d["metrics"] for d in load_fold_json(run, stage)]
        if fold is not None:
            ms = ms[fold:fold + 1]
        return {k: np.nanmean([m.get(k, np.nan) for m in ms]) for k in keys} if ms else None

    all_c, f0_c = hedge_curves(run), hedge_curves(run, fold=0)
    i5 = int(np.argmin(np.abs(TAUS - 0.5)))
    cols = [("ZS", agg("zeroshot_vqa"), all_c.get("zeroshot")),
            ("LoRA$_\\text{hedge}$", agg("lora_vqa"), all_c.get("lora")),
            ("LoRA$_\\text{hedge}$", agg("lora_vqa", 0), f0_c.get("lora")),
            ("LoRA$_\\text{hard}$", agg("lora_hard_vqa", 0), f0_c.get("lora_hard"))]
    cols = [c for c in cols if c[1]]
    n_all = len(load_fold_json(run, "lora_vqa"))
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             " & " + " & ".join(n for n, _, _ in cols) + r" \\",
             " & " + " & ".join([f"\\scriptsize {n_all} folds"] * 2 + ["\\scriptsize fold 0"] * (len(cols) - 2)) + r" \\",
             r"\midrule"]
    spec = [("hedge_hedge_rate_ambiguous", "Verbal hedge rate, ambiguous", 100, 1),
            ("hedge_hedge_rate_clear", "Verbal hedge rate, clear", 100, 1),
            ("hedge_acc_ambiguous", "Accuracy, ambiguous items", 100, 1),
            ("hedge_acc_clear", "Accuracy, clear items", 100, 1),
            ("prob_entropy_ambiguous", "Severity entropy, ambiguous", 1, 2),
            ("prob_entropy_clear", "Severity entropy, clear", 1, 2),
            ("prob_entropy_auroc", "AUROC(entropy $\\rightarrow$ ambiguous)", 1, 2),
            ("prob_ece", "ECE (severity ranking)", 1, 3),
            ("prob_ordinal_mae", "Ordinal MAE (severity)", 1, 2)]
    for k, name, sc, d in spec:
        vals = ["--" if np.isnan(c[k]) else f"{sc * c[k]:.{d}f}" for _, c, _ in cols]
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    lines.append(r"\midrule")
    for key, name in [("hedge_rate_ambiguous", "$\\tau{=}0.5$ rule: hedge rate, ambiguous"),
                      ("hedge_rate_clear", "$\\tau{=}0.5$ rule: hedge rate, clear"),
                      ("acc", "$\\tau{=}0.5$ rule: severity accuracy")]:
        vals = [f"{100 * cur[i5][key]:.1f}" if cur else "--" for _, _, cur in cols]
        lines.append(f"{name} & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def table_paraphrase(summary, out):
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Zero-shot} & \multicolumn{2}{c}{LoRA} \\",
             r"Question type & seen & paraphrased & seen & paraphrased \\", r"\midrule"]
    zq, zp = summary.get("zeroshot_vqa:metrics", {}), summary.get("zeroshot_vqa:metrics_paraphrase", {})
    lq, lp = summary.get("lora_vqa:metrics", {}), summary.get("lora_vqa:metrics_paraphrase", {})
    for k, name in [("acc", "All"), ("acc_presence", "presence"), ("acc_identification", "identification"),
                    ("acc_severity", "severity"), ("acc_location", "location")]:
        lines.append(f"{name} & {fmt(zq, k, std=False)} & {fmt(zp, k, std=False)} & {fmt(lq, k, std=False)} & "
                     f"{fmt(lp, k, std=False)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")


def table_robustness(run, out):
    rob = load_fold_json(run, "robustness")
    if not rob:
        return None
    df = pd.DataFrame([{"pert": r["perturbation"], "model": r["model"], "vqa_acc": r["vqa"]["acc"],
                        "vqa_rank": r["vqa"]["rank_acc"], "cap_f1": r["caption"]["mention_f1"],
                        "bleu4": r["caption"]["bleu4"]} for d in rob for r in d["results"]])
    names = {"clean": "clean", "gauss_noise_0.05": "Gaussian noise $\\sigma{=}0.05$",
             "gauss_noise_0.10": "Gaussian noise $\\sigma{=}0.10$", "blur_2": "Gaussian blur $r{=}2$",
             "jpeg_10": "JPEG $q{=}10$", "dark_0.6": "brightness $\\times0.6$", "haze_0.4": "haze $\\alpha{=}0.4$"}
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{VQA accuracy} & \multicolumn{2}{c}{Caption mention-F1} \\",
             r"Image condition & Zero-shot & LoRA & Zero-shot & LoRA \\", r"\midrule"]
    for p in df.pert.unique():
        z = df[(df.pert == p) & (df.model == "zeroshot")].mean(numeric_only=True)
        lo = df[(df.pert == p) & (df.model == "lora")].mean(numeric_only=True)
        lines.append(f"{names.get(p, p)} & {100 * z.vqa_acc:.1f} & {100 * lo.vqa_acc:.1f} & "
                     f"{100 * z.cap_f1:.1f} & {100 * lo.cap_f1:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")
    return df


def cv_tile_stats(run, cfg):
    """QA statistics of the tiles actually used in the CV run (union of its test folds)."""
    from agriblip.pipeline import load_data
    pools, qa, _ = load_data(cfg)
    audit = json.loads((run / "fold_membership_audit.json").read_text())
    ids = {i for v in audit.values() for i in v}
    items = [q for q in qa if q["image_id"] in ids]
    by_type = {t: sum(q["qtype"] == t for q in items) for t in QTYPES}
    amb = {t: sum(q["qtype"] == t and q["ambiguous"] for q in items) for t in QTYPES}
    used = pools[pools.image_id.isin(ids)]
    return {"n_tiles": len(ids), "n_fields": int(used.field_id.nunique()), "n_qa": len(items), "by_type": by_type,
            "ambiguous_by_type": amb, "n_captions": 4 * len(ids)}


def table_qa_stats(stats, cvs, out):
    a, c = stats["all_labelled_tiles"], cvs
    dev = stats["dev"]
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r" & all labelled & CV tiles & dev pool \\", r"\midrule",
             f"Tiles & {a['n_tiles']:,} & {c['n_tiles']:,} & {dev['n_tiles']:,} \\\\",
             f"Fields & {a['n_fields']:,} & {c['n_fields']:,} & {dev['n_fields']:,} \\\\",
             f"QA pairs & {a['n_qa']:,} & {c['n_qa']:,} & {dev['n_qa']:,} \\\\"]
    for t in QTYPES:
        lines.append(f"\\quad {t} & {a['by_type'].get(t, 0):,} & {c['by_type'].get(t, 0):,} & "
                     f"{dev['by_type'].get(t, 0):,} \\\\")
    lines.append(f"\\quad ambiguous & {sum(a['ambiguous_by_type'].values()):,} & "
                 f"{sum(c['ambiguous_by_type'].values()):,} & {sum(dev['ambiguous_by_type'].values()):,} \\\\")
    lines.append(f"Captions & {a['n_captions']:,} & {c['n_captions']:,} & {dev['n_captions']:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines).replace(",", "{,}") + "\n")


def write_numbers(run, summary, stats, cvs, out):
    """LaTeX macros with every number quoted in the report text (single source of truth)."""
    def m(key, metric, scale=100, d=1):
        v = summary.get(key, {}).get(metric)
        return f"{scale * v['mean']:.{d}f}" if v else "?"

    def fold_mean(stage, metric, scale=100, d=1):
        vals = [x["metrics"].get(metric) for x in load_fold_json(run, stage) if x["metrics"].get(metric) is not None]
        vals = [v for v in vals if v == v]
        return f"{scale * np.mean(vals):.{d}f}" if vals else "?"

    a = stats["all_labelled_tiles"]
    lv = load_fold_json(run, "lora_vqa")
    lc = load_fold_json(run, "lora_caption")
    pct = 100 * lv[0]["params"]["trainable_params"] / lv[0]["params"]["total_params"] if lv else float("nan")
    meta = json.loads((run / "meta.json").read_text())
    lora = meta["config"]["lora"]
    macros = {
        "NumQAAll": f"{a['n_qa']:,}".replace(",", "{,}"),
        "NumCapAll": f"{a['n_captions']:,}".replace(",", "{,}"),
        "NumTilesAll": f"{a['n_tiles']:,}".replace(",", "{,}"),
        "PctSevAmb": f"{100 * a['ambiguous_by_type'].get('severity', 0) / a['by_type']['severity']:.1f}",
        "NumTrainablePct": f"{pct:.2f}",
        "NumTrainableVqa": f"{lv[0]['params']['trainable_params'] / 1e6:.2f}M" if lv else "?",
        "NumTrainableCap": f"{lc[0]['params']['trainable_params'] / 1e6:.2f}M" if lc else "?",
        "NumTilesCV": f"{cvs['n_tiles']:,}".replace(",", "{,}"),
        "NumFieldsCV": f"{cvs['n_fields']:,}".replace(",", "{,}"),
        "LoraRank": str(lora["r"]), "LoraAlpha": str(lora["alpha"]), "LoraLR": f"{lora['lr']:.0e}".replace("e-0", "e-"),
        "LoraTargets": {"qv_self": "$W_q,W_v$ of self-attention", "qv_self_cross": "$W_q,W_v$ of self- and cross-attention",
                        "all_linear": "all linear layers"}.get(lora["targets"], lora["targets"]),
        "SplitSeed": str(meta["split_seed"]),
        "CapEpochs": str(meta["config"]["train"]["caption_epochs"]),
        "VqaEpochs": str(meta["config"]["train"]["vqa_epochs"]),
        "ZSVqaAcc": m("zeroshot_vqa:metrics", "acc"), "LoraVqaAcc": m("lora_vqa:metrics", "acc"),
        "ZSVqaRank": m("zeroshot_vqa:metrics", "rank_acc"), "LoraVqaRank": m("lora_vqa:metrics", "rank_acc"),
        "ZSVqaLen": m("zeroshot_vqa:metrics", "lenient"), "LoraVqaLen": m("lora_vqa:metrics", "lenient"),
        "ZSCapF": m("zeroshot_caption:metrics", "mention_f1"), "LoraCapF": m("lora_caption:metrics", "mention_f1"),
        "ZSCapB": m("zeroshot_caption:metrics", "bleu4"), "LoraCapB": m("lora_caption:metrics", "bleu4"),
        "ZSCapC": m("zeroshot_caption:metrics", "cider"), "LoraCapC": m("lora_caption:metrics", "cider"),
        "ZSCapR": m("zeroshot_caption:metrics", "rougeL"), "LoraCapR": m("lora_caption:metrics", "rougeL"),
        "LoraHedgeAmb": fold_mean("lora_vqa", "hedge_hedge_rate_ambiguous"),
        "LoraHedgeClr": fold_mean("lora_vqa", "hedge_hedge_rate_clear"),
        "LoraParaAcc": m("lora_vqa:metrics_paraphrase", "acc"), "ZSParaAcc": m("zeroshot_vqa:metrics_paraphrase", "acc"),
    }
    for q, short in [("presence", "Pres"), ("identification", "Ident"), ("severity", "Sev"), ("location", "Loc")]:
        macros[f"ZSAcc{short}"] = m("zeroshot_vqa:metrics", f"acc_{q}")
        macros[f"LoraAcc{short}"] = m("lora_vqa:metrics", f"acc_{q}")
        macros[f"ZSRank{short}"] = m("zeroshot_vqa:metrics", f"rank_acc_{q}")
        macros[f"LoraRank{short}"] = m("lora_vqa:metrics", f"rank_acc_{q}")
        macros[f"LoraLen{short}"] = m("lora_vqa:metrics", f"lenient_{q}")
        macros[f"LoraPara{short}"] = m("lora_vqa:metrics_paraphrase", f"acc_{q}")
        macros[f"ZSPara{short}"] = m("zeroshot_vqa:metrics_paraphrase", f"acc_{q}")
    for tag, pre in [("zeroshot_vqa", "ZS"), ("lora_vqa", "Lora"), ("lora_hard_vqa", "Hard")]:
        macros[f"{pre}EntAUROC"] = fold_mean(tag, "prob_entropy_auroc", 1, 2)
        macros[f"{pre}ECE"] = fold_mean(tag, "prob_ece", 1, 3)
        macros[f"{pre}OrdMAE"] = fold_mean(tag, "prob_ordinal_mae", 1, 2)
        macros[f"{pre}AccAmb"] = fold_mean(tag, "hedge_acc_ambiguous")
        macros[f"{pre}AccClr"] = fold_mean(tag, "hedge_acc_clear")
        macros[f"{pre}HedgeAmbGen"] = fold_mean(tag, "hedge_hedge_rate_ambiguous")
        macros[f"{pre}Acc"] = fold_mean(tag, "acc")
        macros[f"{pre}AccSevFold"] = fold_mean(tag, "acc_severity")
    curves = hedge_curves(run)
    for tag, pre in [("zeroshot", "ZS"), ("lora", "Lora"), ("lora_hard", "Hard")]:
        if tag in curves:
            c5 = curves[tag][int(np.argmin(np.abs(TAUS - 0.5)))]
            c7 = curves[tag][int(np.argmin(np.abs(TAUS - 0.7)))]
            macros[f"{pre}TauAmb"] = f"{100 * c5['hedge_rate_ambiguous']:.1f}"
            macros[f"{pre}TauClr"] = f"{100 * c5['hedge_rate_clear']:.1f}"
            macros[f"{pre}TauSevenAmb"] = f"{100 * c7['hedge_rate_ambiguous']:.1f}"
            macros[f"{pre}TauSevenClr"] = f"{100 * c7['hedge_rate_clear']:.1f}"
    # like-for-like fold-0 comparison of hedge-aware vs hard-label VQA LoRA
    f0 = hedge_curves(run, fold=0)
    i5 = int(np.argmin(np.abs(TAUS - 0.5)))
    for stage, pre, ctag in [("lora_vqa", "LoraFz", "lora"), ("lora_hard_vqa", "HardFz", "lora_hard")]:
        js = load_fold_json(run, stage)
        if not js:
            continue
        mz = js[0]["metrics"]
        for k, name in [("acc", "Acc"), ("acc_identification", "Ident"), ("acc_severity", "Sev"),
                        ("acc_location", "Loc"), ("acc_presence", "Pres"), ("hedge_acc_ambiguous", "AccAmb"),
                        ("hedge_acc_clear", "AccClr")]:
            macros[f"{pre}{name}"] = f"{100 * mz[k]:.1f}"
        macros[f"{pre}AUROC"] = f"{mz['prob_entropy_auroc']:.2f}"
        macros[f"{pre}ECE"] = f"{mz['prob_ece']:.3f}"
        macros[f"{pre}Epoch"] = str(js[0]["train"]["best_epoch"])
        if ctag in f0:
            macros[f"{pre}TauAmb"] = f"{100 * f0[ctag][i5]['hedge_rate_ambiguous']:.1f}"
            macros[f"{pre}TauClr"] = f"{100 * f0[ctag][i5]['hedge_rate_clear']:.1f}"
    # per-fold verbal hedging of the hedge-aware VQA model (it varies a lot between folds)
    letters = "ABCDEFGH"
    lvs = load_fold_json(run, "lora_vqa")
    for k, d in enumerate(lvs):
        mk = d["metrics"]
        macros[f"LoraHedgeAmbFold{letters[k]}"] = f"{100 * mk['hedge_hedge_rate_ambiguous']:.1f}"
        macros[f"LoraHedgeClrFold{letters[k]}"] = f"{100 * mk['hedge_hedge_rate_clear']:.1f}"
        macros[f"LoraHedgePrecFold{letters[k]}"] = f"{100 * mk['hedge_hedge_precision']:.0f}"
    if lvs:
        n_amb = sum(d["metrics"]["hedge_n_ambiguous"] for d in lvs)
        n_clr = sum(d["metrics"]["hedge_n_clear"] for d in lvs)
        macros["AmbBaseRate"] = f"{100 * n_amb / max(n_amb + n_clr, 1):.0f}"
        macros["NumFoldsHedging"] = str(sum(d["metrics"]["hedge_hedge_rate_ambiguous"] > 0 for d in lvs))
        macros["LoraHedgeClrGen"] = fold_mean("lora_vqa", "hedge_hedge_rate_clear")
    macros["LoraBestEpochs"] = "/".join(str(d["train"]["best_epoch"]) for d in load_fold_json(run, "lora_vqa"))
    macros["CapBestEpochs"] = "/".join(str(d["train"]["best_epoch"]) for d in load_fold_json(run, "lora_caption"))
    macros["LoraCapHedgeAmb"] = fold_mean("lora_caption", "caption_hedge_rate_ambiguous")
    macros["LoraCapHedgeClr"] = fold_mean("lora_caption", "caption_hedge_rate_clear")
    macros["LoraCapP"] = m("lora_caption:metrics", "mention_p")
    macros["LoraCapRec"] = m("lora_caption:metrics", "mention_r")
    macros["ZSCapP"] = m("zeroshot_caption:metrics", "mention_p")
    macros["ZSCapRec"] = m("zeroshot_caption:metrics", "mention_r")
    rob = load_fold_json(run, "robustness")
    if rob:
        r = pd.DataFrame([{"pert": x["perturbation"], "model": x["model"], "acc": x["vqa"]["acc"],
                           "f1": x["caption"]["mention_f1"]} for x in rob[0]["results"]])
        piv = r.pivot(index="pert", columns="model", values="acc")
        drop = (piv.loc["clean"] - piv.drop("clean")) * 100
        worst = drop["lora"].idxmax()
        nice = {"gauss_noise_0.05": "Gaussian noise ($\\sigma{=}0.05$)", "gauss_noise_0.10": "Gaussian noise ($\\sigma{=}0.10$)",
                "blur_2": "blur", "jpeg_10": "JPEG compression", "dark_0.6": "darkening", "haze_0.4": "haze"}
        macros["RobCleanLora"] = f"{100 * piv.loc['clean', 'lora']:.1f}"
        macros["RobCleanZS"] = f"{100 * piv.loc['clean', 'zeroshot']:.1f}"
        macros["RobWorstName"] = nice.get(worst, worst)
        macros["RobWorstDrop"] = f"{drop.loc[worst, 'lora']:.1f}"
        macros["RobMeanDropLora"] = f"{drop['lora'].mean():.1f}"
        macros["RobMeanDropZS"] = f"{drop['zeroshot'].mean():.1f}"
        best = drop["lora"].idxmin()
        macros["RobBestName"] = nice.get(best, best)
        macros["RobBestDrop"] = f"{drop.loc[best, 'lora']:.1f}"
    out.write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    return macros


# ----------------------------------------------------------------------------- figures
def fig_coverage(cfg):
    ann = pd.read_csv(Path(cfg.paths.work_dir) / "annotations.csv.gz", keep_default_na=False)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    cov = np.concatenate([ann[f"cov_{c}"][ann[f"cov_{c}"] > 0].to_numpy() for c in CLASSES])
    bins = np.logspace(np.log10(2e-3), 0, 50)
    ax.hist(np.clip(cov, 2e-3, 1), bins=bins, color="#9bb7d4", edgecolor="white", linewidth=0.3)
    ax.set_xlim(2e-3, 1)
    t0, t1 = cfg.qa.severity_thresholds
    r = cfg.qa.ambiguity_ratio
    for t in (t0, t1):
        ax.axvspan(t / r, t * r, color="#e08a1e", alpha=0.25, lw=0)
        ax.axvline(t, color="#c0392b", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("anomaly coverage of the field area (log scale)")
    ax.set_ylabel("anomaly instances")
    ymax = ax.get_ylim()[1]
    for x, s, y in [(0.02, "mild", 0.93), (0.187, "moderate", 1.02), (0.6, "severe", 0.93)]:
        ax.text(x, ymax * y, s, ha="center", fontsize=7)
    fig.savefig(FIG / "coverage_hist.pdf")
    plt.close(fig)


def fig_qtype(summary):
    zv, lv = summary.get("zeroshot_vqa:metrics", {}), summary.get("lora_vqa:metrics", {})
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    x = np.arange(len(QTYPES))
    w = 0.26
    for j, (lab, m, key, col) in enumerate([("zero-shot (generated)", zv, "acc", C_ZS),
                                             ("zero-shot (closed-set rank)", zv, "rank_acc", C_RANK),
                                             ("LoRA (generated)", lv, "acc", C_LORA)]):
        means = [m.get(f"{key}_{q}", {}).get("mean", np.nan) for q in QTYPES]
        stds = [m.get(f"{key}_{q}", {}).get("std", 0) for q in QTYPES]
        ax.bar(x + (j - 1) * w, np.array(means) * 100, w, yerr=np.array(stds) * 100, color=col, label=lab,
               capsize=1.5, error_kw={"lw": 0.6})
    ax.set_xticks(x, ["presence", "identification", "severity", "location"], fontsize=7.5)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
    fig.savefig(FIG / "qtype_accuracy.pdf")
    plt.close(fig)


def fig_entropy(run):
    """(a) entropy of the ranked severity distribution, (b) hedging trade-off of the tau rule."""
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.75))
    ax = axes[0]
    bins = np.linspace(0, 1, 16)
    for tag, col, name in [("zeroshot", C_ZS, "ZS"), ("lora", C_LORA, "LoRA")]:
        df = load_preds(run, tag)
        if df is None:
            continue
        d = df[df.qtype == "severity"]
        P = np.stack(d.sev_probs.to_numpy())
        ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(P.shape[1])
        amb = d.ambiguous.to_numpy()
        ax.hist(ent[~amb], bins=bins, density=True, histtype="step", color=col, lw=1, label=f"{name} clear")
        ax.hist(ent[amb], bins=bins, density=True, histtype="step", color=col, lw=1, ls="--", label=f"{name} ambig.")
    ax.set_xlabel("normalised entropy", fontsize=7)
    ax.set_ylabel("density", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(frameon=False, fontsize=5, loc="upper left")
    ax = axes[1]
    curves = hedge_curves(run)
    for tag, col, name in [("zeroshot", C_ZS, "zero-shot"), ("lora", C_LORA, "LoRA"), ("lora_hard", C_HARD, "LoRA hard")]:
        if tag in curves:
            ax.plot([c["hedge_rate_clear"] for c in curves[tag]], [c["hedge_rate_ambiguous"] for c in curves[tag]],
                    "-o", ms=1.5, lw=1, color=col, label=name)
    ax.plot([0, 1], [0, 1], ":", color="k", lw=0.6)
    ax.set_xlabel("hedge rate, clear items", fontsize=7)
    ax.set_ylabel("hedge rate, ambiguous", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(frameon=False, fontsize=5, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "severity_entropy.pdf")
    plt.close(fig)


def fig_robustness(df):
    if df is None:
        return
    order = list(dict.fromkeys(df.pert))
    short = {"clean": "clean", "gauss_noise_0.05": "noise .05", "gauss_noise_0.10": "noise .10", "blur_2": "blur",
             "jpeg_10": "JPEG 10", "dark_0.6": "dark", "haze_0.4": "haze"}
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.0))
    for ax, key, lab in [(axes[0], "vqa_acc", "VQA accuracy (%)"), (axes[1], "cap_f1", "caption mention-F1 (%)")]:
        x = np.arange(len(order))
        for j, (m, col, name) in enumerate([("zeroshot", C_ZS, "zero-shot"), ("lora", C_LORA, "LoRA")]):
            v = [df[(df.pert == p) & (df.model == m)][key].mean() * 100 for p in order]
            ax.bar(x + (j - 0.5) * 0.38, v, 0.38, color=col, label=name)
        ax.set_xticks(x, [short.get(p, p) for p in order], rotation=30, ha="right")
        ax.set_ylabel(lab)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIG / "robustness.pdf")
    plt.close(fig)


def fig_training(run):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.9))
    for ax, stage, title in [(axes[0], "lora_caption", "caption LoRA"), (axes[1], "lora_vqa", "VQA LoRA")]:
        for k, d in enumerate(load_fold_json(run, stage)):
            h = d["train"]["history"]
            ep = [r["epoch"] for r in h]
            ax.plot(ep, [r["train_loss"] for r in h], "-o", ms=2.5, color=f"C{k}", label=f"fold {k} train")
            if "val_loss" in h[0]:
                ax.plot(ep, [r["val_loss"] for r in h], "--s", ms=2.5, color=f"C{k}", label=f"fold {k} val")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[1].legend(frameon=False, fontsize=6, ncol=2)
    fig.savefig(FIG / "training_curves.pdf")
    plt.close(fig)


def overlay(img, row):
    a = np.asarray(img).astype(np.float32) / 255
    out = a.copy()
    root = Path(CFG.paths.data_root) / row.orig_split / "labels"
    for c in CLASSES:
        if row[f"cov_{c}"] > 0:
            m = np.asarray(Image.open(root / c / f"{row.image_id}.png")) > 127
            col = np.array(MASK_COLORS[c])
            out[m] = 0.55 * out[m] + 0.45 * col
    return out


def fig_examples(run, cfg, n=4, fname="examples.pdf", seed=3):
    from agriblip.pipeline import load_data
    pools, qa, captions = load_data(cfg)
    zs, lo = {}, {}
    for p in sorted(run.glob("fold*/zeroshot_captions.json")):
        zs.update(json.loads(p.read_text()))
    for p in sorted(run.glob("fold*/lora_captions.json")):
        lo.update(json.loads(p.read_text()))
    ids = [i for i in lo if i in zs]
    if not ids:
        return
    rows = pools.set_index("image_id").loc[ids].reset_index()
    rng = np.random.default_rng(seed)
    pick = []
    for dom in rng.permutation(rows.dominant.unique()):
        sub = rows[rows.dominant == dom]
        pick.append(sub.iloc[rng.integers(len(sub))])
        if len(pick) == n:
            break
    height = 3.5 if n > 3 else 3.4
    fig, axes = plt.subplots(1, n, figsize=(7.0, height))
    fig.subplots_adjust(left=0.01, right=0.99, wspace=0.06, top=0.91, bottom=0.47 if n > 3 else 0.40)
    for ax, row in zip(axes, pick):
        img = load_tile(cfg.paths.data_root, row.orig_split, row.image_id)
        ax.imshow(overlay(img, row))
        ax.set_xticks([])
        ax.set_yticks([])
        gt = captions[row.image_id]["hedge"][0]
        width = 31 if n > 3 else 40
        txt = (f"GT: {gt}\n\nZS: {zs[row.image_id]}\n\nLoRA: {lo[row.image_id]}")
        ax.text(0.0, -0.04, _wrap(txt, width), transform=ax.transAxes, va="top", ha="left", fontsize=5.6,
                family="sans-serif")
    handles = [plt.Rectangle((0, 0), 1, 1, color=MASK_COLORS[c]) for c in CLASSES]
    fig.legend(handles, [CLASS_INFO[c]["name"] for c in CLASSES], loc="upper center", ncol=9, fontsize=5.6,
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)
    fig.savefig(FIG / fname)
    plt.close(fig)
    return [r.image_id for r in pick]


def vqa_example(run, cfg, seed=5):
    """One held-out tile: image with masks + a LaTeX table of its questions with GT / zero-shot / LoRA answers."""
    from agriblip.pipeline import load_data
    pools, _, captions = load_data(cfg)
    zs = pd.concat([pd.read_csv(p) for p in sorted(run.glob("fold*/zeroshot_vqa_question.csv.gz"))])
    lo = pd.concat([pd.read_csv(p) for p in sorted(run.glob("fold*/lora_vqa_question.csv.gz"))])
    per_tile = lo.groupby("image_id").size()
    cands = per_tile[per_tile >= 6].index
    # prefer a tile that has an ambiguous severity item and a mix of question types
    amb = set(lo[(lo.qtype == "severity") & lo.ambiguous].image_id)
    pool = [i for i in cands if i in amb] or list(cands)
    iid = sorted(pool)[np.random.default_rng(seed).integers(len(pool))]
    row = pools.set_index("image_id").loc[iid]
    row = row.copy()
    row["image_id"] = iid
    fig, ax = plt.subplots(figsize=(2.2, 2.2))
    ax.imshow(overlay(load_tile(cfg.paths.data_root, row.orig_split, iid), row))
    ax.axis("off")
    fig.savefig(FIG / "vqa_example_tile.pdf")
    plt.close(fig)
    z = zs[zs.image_id == iid].set_index("qid")
    lines = [r"\begin{tabular}{p{4.6cm}lll}", r"\toprule", r"Question & GT & Zero-shot & LoRA \\", r"\midrule"]
    for _, r in lo[lo.image_id == iid].iterrows():
        esc = lambda t: str(t).replace("_", " ")  # noqa: E731
        lines.append(f"{esc(r.question)} & {esc(r.answer)} & {esc(z.loc[r.qid, 'pred'])} & {esc(r.pred)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "vqa_example.tex").write_text("\n".join(lines) + "\n")
    (TAB / "vqa_example_caption.tex").write_text(captions[iid]["hedge"][0].replace("_", " ") + "\n")
    return iid


def _wrap(s, width):
    import textwrap
    return "\n".join("\n".join(textwrap.wrap(part, width)) if part else "" for part in s.split("\n"))


def write_results_md(run, macros, summary):
    """Markdown summary (results/RESULTS.md) and the README results block, from the same numbers."""
    def ms(key, metric, scale=100):
        v = summary.get(key, {}).get(metric)
        return f"{scale * v['mean']:.1f} ± {scale * v['std']:.1f}" if v else "–"
    nf = len(load_fold_json(run, "lora_vqa"))
    lines = [f"## Results ({nf}-fold dynamic field-grouped CV, {macros['NumTilesCV'].replace('{,}', ',')} tiles, "
             f"mean ± s.d. over folds; run `{run.name}`)", "",
             "| | Zero-shot BLIP | BLIP + LoRA |", "|---|---|---|"]
    for key, metric, name in [("vqa", "acc", "VQA accuracy (generated answer)"),
                              ("vqa", "acc_presence", "  presence"), ("vqa", "acc_identification", "  identification"),
                              ("vqa", "acc_severity", "  severity"), ("vqa", "acc_location", "  location"),
                              ("vqa", "rank_acc", "VQA accuracy (closed-set ranking)"),
                              ("caption", "bleu4", "Caption BLEU-4"), ("caption", "rougeL", "Caption ROUGE-L"),
                              ("caption", "cider", "Caption CIDEr (×100)"),
                              ("caption", "mention_f1", "Caption anomaly-mention F1")]:
        lines.append(f"| {name.strip() if not name.startswith('  ') else '&nbsp;&nbsp;' + name.strip()} | "
                     f"{ms(f'zeroshot_{key}:metrics', metric)} | {ms(f'lora_{key}:metrics', metric)} |")
    lines.append(f"| VQA accuracy, held-out paraphrases | {ms('zeroshot_vqa:metrics_paraphrase', 'acc')} | "
                 f"{ms('lora_vqa:metrics_paraphrase', 'acc')} |")
    lines += ["",
              f"* LoRA setting (chosen on the dev pool): r={macros['LoraRank']}, alpha={macros['LoraAlpha']}, "
              f"W_q/W_v of self- and cross-attention, LR {macros['LoraLR']} "
              f"({macros['NumTrainableVqa']} trainable parameters for VQA = {macros['NumTrainablePct']} %).",
              "* Hedging: the hedge-aware VQA model verbally hedges on "
              + "/".join(macros.get(f"LoraHedgeAmbFold{c}", "–") for c in "ABC")
              + " % of ambiguous items per fold (clear items: "
              + "/".join(macros.get(f"LoraHedgeClrFold{c}", "–") for c in "ABC")
              + f" %); severity ECE {macros['ZSECE']} (zero-shot) vs {macros['LoraECE']} (LoRA); "
              f"entropy AUROC for ambiguous vs clear {macros['LoraEntAUROC']}. "
              f"Hard-label ablation (fold 0): accuracy {macros.get('HardFzAcc', '–')} % vs {macros.get('LoraFzAcc', '–')} % (hedge-aware).",
              f"* Robustness (fold 0, 150 tiles): LoRA VQA accuracy {macros.get('RobCleanLora', '–')} % clean, "
              f"mean drop {macros.get('RobMeanDropLora', '–')} points over 6 corruptions "
              f"(worst: {macros.get('RobWorstName', '–').replace('$', '').replace('\\', '')}, -{macros.get('RobWorstDrop', '–')}).",
              "", "Full tables: `report/report.pdf`; per-fold metrics and predictions: "
              f"`results/{run.name}/`; analysis: `notebooks/02_results_analysis.ipynb`."]
    md = "\n".join(lines) + "\n"
    (ROOT / "results" / "RESULTS.md").write_text(md)
    readme = ROOT / "README.md"
    txt = readme.read_text()
    a, b = "<!-- RESULTS-START -->", "<!-- RESULTS-END -->"
    if a in txt and b in txt:
        txt = txt[:txt.index(a) + len(a)] + "\n" + md + txt[txt.index(b):]
        readme.write_text(txt)


def main():
    global CFG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    cfg = CFG = load_config(args.config)
    run = Path(args.run)
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    res = Path(cfg.paths.results_dir)

    summary = json.loads((run / "summary.json").read_text())
    table_main(summary, TAB / "main_results.tex")
    table_paraphrase(summary, TAB / "paraphrase.tex")
    table_hedging(run, TAB / "hedging.tex")
    rob = table_robustness(run, TAB / "robustness.tex")
    if (res / "lora_sweep" / "sweep.json").exists():
        meta = json.loads((run / "meta.json").read_text())
        lc = meta["config"]["lora"]
        chosen = f"r{lc['r']}_{lc['targets']}_lr{lc['lr']:g}"
        table_sweep(json.loads((res / "lora_sweep" / "sweep.json").read_text()), TAB / "sweep.tex", chosen)
    stats = json.loads((res / "qa_dataset_stats.json").read_text())
    cvs = cv_tile_stats(run, cfg)
    table_qa_stats(stats, cvs, TAB / "qa_stats.tex")
    macros = write_numbers(run, summary, stats, cvs, ROOT / "report" / "numbers.tex")
    print("numbers:", macros)
    write_results_md(run, macros, summary)

    fig_coverage(cfg)
    fig_qtype(summary)
    fig_entropy(run)
    fig_robustness(rob)
    fig_training(run)
    picked = fig_examples(run, cfg)
    fig_examples(run, cfg, n=3, fname="examples_slides.pdf", seed=11)
    print("vqa example tile:", vqa_example(run, cfg))
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
    print("example tiles:", picked)


if __name__ == "__main__":
    main()
