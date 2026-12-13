"""Caption and VQA metrics.

Captions: corpus BLEU-1..4 (NLTK, multi-reference), ROUGE-L F1 (best reference),
CIDEr-D (pycocoevalcap) and an *anomaly-mention* precision/recall/F1 that
checks whether a caption names the anomaly types present in the tile.

VQA: three per-item correctness notions
  * ``em``      exact match with the (hedge-aware) target answer
  * ``acc``     the prediction is one of the acceptable answers (ambiguous items
                accept either neighbouring label or the hedged answer); main metric
  * ``lenient`` like ``acc`` after mapping free-form answers onto the label
                vocabulary with a synonym lexicon (credits e.g. "weeds" or
                "flooding" from the zero-shot model)
"""
from __future__ import annotations

import re
import string
import warnings

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer

from ..constants import (CLASS_INFO, CLASSES, HEDGE_MARKERS, HEDGED_SEVERITIES, REGION_SYNONYMS, SEVERITIES,
                         SEVERITY_SYNONYMS, SYNONYMS)

_PUNCT = re.compile("[" + re.escape(string.punctuation) + "]")


def norm_text(s: str) -> str:
    return " ".join(_PUNCT.sub(" ", s.lower()).split())


def norm_answer(s: str) -> str:
    s = norm_text(s)
    return re.sub(r"^(a|an|the) ", "", s)


# ----------------------------------------------------------------------------- lexicon matching
def _find(text: str, lexicon: dict[str, list[str]]) -> list[str]:
    """Labels whose synonyms occur in ``text`` (longest phrases first, no overlapping matches)."""
    text = f" {norm_text(text)} "
    pairs = sorted(((syn, lab) for lab, syns in lexicon.items() for syn in syns), key=lambda p: -len(p[0]))
    found = []
    for syn, lab in pairs:
        pat = f" {syn} "
        if pat in text:
            text = text.replace(pat, " | ")
            if lab not in found:
                found.append(lab)
    return found


def mentioned_classes(text: str) -> set[str]:
    return set(_find(text, SYNONYMS))


def canonical_answer(pred: str, qtype: str) -> str:
    """Map a free-form answer onto the closed label vocabulary of its question type."""
    p = norm_answer(pred)
    if qtype == "presence":
        if p.startswith("yes"):
            return "yes"
        if p.startswith("no"):
            return "no"
        return p
    if qtype == "identification":
        if p in ("none", "nothing", "no", "no anomaly", "no anomalies", "healthy"):
            return "none"
        cls = sorted(_find(p, SYNONYMS), key=CLASSES.index)
        if len(cls) == 1:
            return CLASS_INFO[cls[0]]["name"]
        if len(cls) == 2:
            return f"{CLASS_INFO[cls[0]]['name']} or {CLASS_INFO[cls[1]]['name']}"
        return p
    if qtype == "severity":
        lev = sorted(_find(p, SEVERITY_SYNONYMS), key=SEVERITIES.index)
        if len(lev) == 1:
            return lev[0]
        if len(lev) == 2 and tuple(lev) in HEDGED_SEVERITIES:
            return HEDGED_SEVERITIES[tuple(lev)]
        return p
    if qtype == "location":
        reg = _find(p, REGION_SYNONYMS)
        return reg[0] if len(reg) == 1 else p
    return p


def is_hedged(text: str) -> bool:
    t = f" {norm_text(text)} "
    return any(m in t for m in HEDGE_MARKERS)


# ----------------------------------------------------------------------------- VQA
def score_vqa_item(pred: str, item: dict) -> dict:
    acc_set = {norm_answer(a) for a in item["acceptable"]}
    p = norm_answer(pred)
    return {
        "em": float(p == norm_answer(item["answer"])),
        "acc": float(p in acc_set),
        "lenient": float(p in acc_set or canonical_answer(pred, item["qtype"]) in acc_set),
    }


# ----------------------------------------------------------------------------- captions
def caption_metrics(preds: dict[str, str], refs: dict[str, list[str]]) -> dict:
    ids = sorted(preds)
    hyps = [norm_text(preds[i]).split() for i in ids]
    rts = [[norm_text(r).split() for r in refs[i]] for i in ids]
    sm = SmoothingFunction().method1
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in range(1, 5):
            w = tuple([1.0 / n] * n)
            out[f"bleu{n}"] = corpus_bleu(rts, hyps, weights=w, smoothing_function=sm)
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    out["rougeL"] = float(np.mean([max(sc.score(r, preds[i])["rougeL"].fmeasure for r in refs[i]) for i in ids]))
    try:
        from pycocoevalcap.cider.cider import Cider
        gts = {i: [norm_text(r) for r in refs[i]] for i in ids}
        res = {i: [norm_text(preds[i]) or "empty"] for i in ids}
        out["cider"], _ = Cider().compute_score(gts, res)
    except ImportError:  # optional dependency
        pass
    return out


def mention_metrics(preds: dict[str, str], gold: dict[str, list[str]]) -> dict:
    """Micro precision/recall/F1 of anomaly types named in the caption vs. present in the tile."""
    tp = fp = fn = exact = 0
    for i, text in preds.items():
        p, g = mentioned_classes(text), set(gold[i])
        tp += len(p & g)
        fp += len(p - g)
        fn += len(g - p)
        exact += p == g
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"mention_p": prec, "mention_r": rec, "mention_f1": f1, "mention_exact": exact / max(len(preds), 1)}
