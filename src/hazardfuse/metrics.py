"""Evaluation metrics (notebook section 1): accuracy, Cohen's kappa and class-wise precision, recall and F1, with the
threshold-free ROC-AUC and PR-AUC, and a block-bootstrap interval for kappa."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import THRESHOLD

MAIN_METRICS = ["Accuracy", "Kappa", "Precision_0", "Recall_0", "F1_0", "Precision_1", "Recall_1", "F1_1"]


def metrics_from_counts(tn, fp, fn, tp):
    """Threshold metrics from confusion counts (vectorised)."""
    tn, fp, fn, tp = (np.asarray(v, dtype=float) for v in (tn, fp, fn, tp))
    n = tn + fp + fn + tp
    with np.errstate(divide="ignore", invalid="ignore"):
        rec1, rec0 = tp / (tp + fn), tn / (tn + fp)
        pre1, pre0 = tp / (tp + fp), tn / (tn + fn)
        f1_1, f1_0 = 2 * tp / (2 * tp + fp + fn), 2 * tn / (2 * tn + fn + fp)
        po = (tp + tn) / n
        pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n ** 2
        kappa = (po - pe) / (1 - pe)
        iou1, iou0 = tp / (tp + fp + fn), tn / (tn + fn + fp)
    return {"Accuracy": po, "Balanced_Acc": (rec0 + rec1) / 2,
            "Precision_0": pre0, "Recall_0": rec0, "F1_0": f1_0, "Precision_1": pre1, "Recall_1": rec1, "F1_1": f1_1,
            "Macro_Precision": (pre0 + pre1) / 2, "Macro_Recall": (rec0 + rec1) / 2, "Macro_F1": (f1_0 + f1_1) / 2,
            "Kappa": kappa, "IoU_0": iou0, "IoU_1": iou1, "mIoU": (iou0 + iou1) / 2}


def kappa_se(tn, fp, fn, tp):
    """Large-sample SE of Cohen's kappa (Fleiss, Cohen and Everitt, 1969)."""
    p = np.array([[tn, fp], [fn, tp]], dtype=float)
    n = p.sum()
    if n == 0:
        return np.nan
    p /= n
    row, col = p.sum(1), p.sum(0)
    po, pe = np.trace(p), float(row @ col)
    if np.isclose(pe, 1.0):
        return np.nan
    k = (po - pe) / (1 - pe)
    A = np.sum(np.diag(p) * (1 - (row + col) * (1 - k)) ** 2)
    B = (1 - k) ** 2 * np.sum(p * (1 - np.eye(2)) * (col[None, :] + row[:, None]) ** 2)
    var = (A + B - (k - pe * (1 - k)) ** 2) / (n * (1 - pe) ** 2)
    return float(np.sqrt(var)) if var > 0 else (0.0 if var > -1e-12 else np.nan)


def evaluate(y, prob, threshold=THRESHOLD):
    """Scores of a calibrated probability against 0/1 labels (decision: prob >= threshold)."""
    y, p = np.asarray(y).astype(int), np.asarray(prob, dtype=float)
    pred = p >= threshold
    tn, fp, fn, tp = (int(((y == a) & (pred == b)).sum()) for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)))
    m = {k: float(v) for k, v in metrics_from_counts(tn, fp, fn, tp).items()}
    two = len(np.unique(y)) == 2
    m.update(Kappa_SE=kappa_se(tn, fp, fn, tp),
             ROC_AUC=roc_auc_score(y, p) if two else np.nan,
             PR_AUC_1=average_precision_score(y, p) if two else np.nan,
             PR_AUC_0=average_precision_score(1 - y, 1 - p) if two else np.nan,
             Pred_Pos_Rate=float(pred.mean()), Ref_Pos_Rate=float(y.mean()), TN=tn, FP=fp, FN=fn, TP=tp, N=len(y))
    return m


def block_counts(y, pred, blocks):
    """TN, FP, FN, TP per block."""
    ub, inv = np.unique(blocks, return_inverse=True)
    out = np.zeros((len(ub), 4))
    for j, cond in enumerate([(y == 0) & ~pred, (y == 0) & pred, (y == 1) & ~pred, (y == 1) & pred]):
        out[:, j] = np.bincount(inv, weights=cond.astype(float), minlength=len(ub))
    return ub, out


def block_bootstrap(y, prob, blocks, n_boot=2000, seed=42, threshold=THRESHOLD, metrics=("Kappa",)):
    """95% block-bootstrap interval (2.5th, 97.5th percentile) of each metric: blocks resampled with replacement."""
    counts = block_counts(np.asarray(y).astype(int), np.asarray(prob) >= threshold, blocks)[1]
    draws = np.random.default_rng(seed).integers(0, len(counts), size=(n_boot, len(counts)))
    boot = metrics_from_counts(*counts[draws].sum(1).T)
    return {m: tuple(np.nanpercentile(boot[m], [2.5, 97.5])) for m in metrics}
