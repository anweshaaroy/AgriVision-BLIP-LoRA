"""Hedging behaviour on genuinely ambiguous items.

Two complementary views:

1. *Verbal hedging* (generated answers): does the model say "mild or moderate"
   / "drydown or weed cluster" when - and only when - the ground truth is
   ambiguous?  Hedging is treated as a detector of ambiguity and scored with
   precision / recall / F1, plus hedge rates on ambiguous vs. clear items.
2. *Probabilistic hedging* (answer ranking): the model's distribution over
   the four hard severity levels.  A well-calibrated model should be less
   certain (higher normalised entropy) on ambiguous tiles; we report the
   AUROC of entropy for separating ambiguous from clear items, the expected
   calibration error of the arg-max level and the mean ordinal error.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..constants import SEVERITIES

CAPTION_HEDGE = re.compile(r"\b(mild|moderate|severe) to (mild|moderate|severe)\b|\b(possibly|maybe|uncertain|likely)\b")


def verbal_hedging(df: pd.DataFrame) -> dict:
    """``df`` rows: one VQA item with columns ambiguous (bool), hedged (bool), acc (float)."""
    d = df[df.qtype.isin(["severity", "identification"])]
    amb, clr = d[d.ambiguous], d[~d.ambiguous]
    tp = int((d.hedged & d.ambiguous).sum())
    prec = tp / max(int(d.hedged.sum()), 1)
    rec = tp / max(len(amb), 1)
    return {
        "n_ambiguous": len(amb), "n_clear": len(clr),
        "hedge_rate_ambiguous": float(amb.hedged.mean()) if len(amb) else float("nan"),
        "hedge_rate_clear": float(clr.hedged.mean()) if len(clr) else float("nan"),
        "hedge_precision": prec, "hedge_recall": rec,
        "hedge_f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "acc_ambiguous": float(amb.acc.mean()) if len(amb) else float("nan"),
        "acc_clear": float(clr.acc.mean()) if len(clr) else float("nan"),
        "em_ambiguous": float(amb.em.mean()) if len(amb) else float("nan"),
    }


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def probabilistic_hedging(df: pd.DataFrame) -> dict:
    """``df`` rows: severity items with columns sev_probs (4 probs), ambiguous, answer_hard, acceptable."""
    d = df[(df.qtype == "severity") & df.sev_probs.notna()]
    if d.empty:
        return {}
    P = np.stack(d.sev_probs.to_numpy())
    ent = -(P * np.log(np.clip(P, 1e-12, 1))).sum(1) / np.log(P.shape[1])
    amb = d.ambiguous.to_numpy().astype(bool)
    pred = P.argmax(1)
    hard = d.answer_hard.map(SEVERITIES.index).to_numpy()
    correct = np.array([SEVERITIES[k] in acc for k, acc in zip(pred, d.acceptable)])
    out = {
        "entropy_ambiguous": float(ent[amb].mean()) if amb.any() else float("nan"),
        "entropy_clear": float(ent[~amb].mean()) if (~amb).any() else float("nan"),
        "entropy_auroc": float(roc_auc_score(amb, ent)) if 0 < amb.sum() < len(amb) else float("nan"),
        "rank_acc": float(correct.mean()),
        "ordinal_mae": float(np.abs(pred - hard).mean()),
        "ece": expected_calibration_error(P.max(1), correct.astype(float)),
    }
    return out


def caption_hedging(preds: dict[str, str], hedged_ref: dict[str, bool]) -> dict:
    """Hedge rate of generated captions for tiles whose reference hedges vs. not."""
    h = {i: bool(CAPTION_HEDGE.search(t.lower())) for i, t in preds.items()}
    amb = [h[i] for i in preds if hedged_ref[i]]
    clr = [h[i] for i in preds if not hedged_ref[i]]
    return {"caption_hedge_rate_ambiguous": float(np.mean(amb)) if amb else float("nan"),
            "caption_hedge_rate_clear": float(np.mean(clr)) if clr else float("nan"),
            "n_caption_ambiguous": len(amb)}


def _hedge_pair(a: int, b: int) -> str | None:
    lo, hi = sorted((a, b))
    if hi - lo == 1 and lo >= 1:  # mild/moderate or moderate/severe
        return f"{SEVERITIES[lo]} or {SEVERITIES[hi]}"
    return None


def thresholded_hedging(df: pd.DataFrame, tau: float = 0.5) -> dict:
    """Decision rule that reads the model's own uncertainty: on a severity question, answer
    "A or B" when the most likely level has probability < ``tau`` and the runner-up is an
    adjacent level; otherwise answer the arg-max level.  Hedging a clear item counts as wrong.
    """
    d = df[(df.qtype == "severity") & df.sev_probs.notna()]
    if d.empty:
        return {}
    P = np.stack(d.sev_probs.to_numpy())
    order = np.argsort(-P, 1)
    preds, hedged = [], []
    for p, (a, b) in zip(P, order[:, :2]):
        h = _hedge_pair(a, b) if p[a] < tau else None
        preds.append(h or SEVERITIES[a])
        hedged.append(h is not None)
    hedged = np.array(hedged)
    amb = d.ambiguous.to_numpy().astype(bool)
    correct = np.array([pr in acc for pr, acc in zip(preds, d.acceptable)])
    tp = int((hedged & amb).sum())
    prec = tp / max(int(hedged.sum()), 1)
    rec = tp / max(int(amb.sum()), 1)
    return {"tau": tau, "hedge_rate_ambiguous": float(hedged[amb].mean()) if amb.any() else float("nan"),
            "hedge_rate_clear": float(hedged[~amb].mean()) if (~amb).any() else float("nan"),
            "hedge_precision": prec, "hedge_recall": rec, "hedge_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "acc": float(correct.mean()), "acc_ambiguous": float(correct[amb].mean()) if amb.any() else float("nan"),
            "acc_clear": float(correct[~amb].mean()) if (~amb).any() else float("nan")}
