"""Calibration of the class-1 score (notebook section 4, `calibrate`).

The score is oriented with the training labels (class-1 pixels must score higher), converted to its rank among the
valid pixels and mapped piecewise-linearly so that the training cut rank becomes 0.5. The cut rank follows the rule:
"prevalence" (1 - class-1 share of the labelled pixels), "balanced_acc" (cut that maximises balanced accuracy on the
labelled pixels) or "fixed" (0.5). The map is therefore a calibrated rank score with the decision threshold at 0.5."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from .config import THRESHOLD


def _rank_to_prob(r, cut):
    return np.where(r < cut, 0.5 * r / cut, 0.5 + 0.5 * (r - cut) / (1.0 - cut))


def calibrate(score_map, Y, valid, label_mask, rule="prevalence", orient=True):
    """Calibrated map (NaN outside `valid`) and its parameters {"flipped", "train_cut_rank", "rule"}."""
    lm = np.asarray(label_mask, dtype=bool)
    s = np.array(score_map, dtype=np.float64, copy=True)
    y_tr = Y[lm]
    if orient:
        flipped = bool(np.nanmean(s[lm][y_tr == 1]) < np.nanmean(s[lm][y_tr == 0]))
    else:
        flipped = bool((s[valid] > np.nanmedian(s[valid])).mean() > 0.5)
    if flipped:
        s = -s
    ranks = np.full(valid.shape, np.nan, dtype=np.float64)
    v = s[valid]
    ranks[valid] = np.argsort(np.argsort(v)) / max(len(v) - 1, 1)
    p_tr = ranks[lm]
    if rule == "balanced_acc":
        cut = float(max(np.linspace(0.02, 0.98, 97), key=lambda t: balanced_accuracy_score(y_tr, (p_tr >= t).astype(int))))
    elif rule == "prevalence":
        cut = float(np.clip(1.0 - y_tr.mean(), 0.02, 0.98))
    else:
        cut = float(THRESHOLD)
    prob = np.full(valid.shape, np.nan, dtype=np.float32)
    prob[valid] = _rank_to_prob(ranks[valid], cut)
    return prob, {"flipped": flipped, "train_cut_rank": cut, "rule": rule}


def apply_calibration(score_valid, valid, info, rule="source_cut", prevalence=None):
    """Map of a new site from its raw scores at the valid pixels (row-major order).

    rule "raw": the model probability itself (oriented); "source_cut": ranks at this site, cut at the training cut rank
    of the source site; "prevalence": cut at 1 - `prevalence` (expected class-1 share at this site)."""
    s_valid = np.asarray(score_valid, dtype=np.float64)
    prob = np.full(valid.shape, np.nan, dtype=np.float32)
    if rule == "raw":
        prob[valid] = 1.0 - s_valid if info["flipped"] else s_valid
        return prob
    s = -s_valid if info["flipped"] else s_valid
    r = np.argsort(np.argsort(s)) / max(len(s) - 1, 1)
    if rule == "source_cut":
        cut = info["train_cut_rank"]
    elif rule == "prevalence":
        if prevalence is None:
            raise ValueError("rule='prevalence' needs the expected class-1 share `prevalence`")
        cut = float(np.clip(1.0 - prevalence, 0.02, 0.98))
    else:
        raise ValueError(f"unknown rule {rule!r}")
    prob[valid] = _rank_to_prob(r, cut)
    return prob
