"""Unadjusted TSAD metrics, range-tolerant VUS-PR, rank aggregation, and missingness audit."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def compute_point_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Compute strictly unadjusted AUROC, PR-AUC, and best F1 score."""
    y = np.asarray(y_true).ravel().astype(np.int32)
    s = np.asarray(scores).ravel().astype(np.float64)
    s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)

    if len(np.unique(y)) < 2:
        return {"auroc": 0.0, "pr_auc": 0.0, "best_f1": 0.0}

    auroc = float(roc_auc_score(y, s))
    pr_auc = float(average_precision_score(y, s))
    precision, recall, _ = precision_recall_curve(y, s)
    f1 = (2.0 * precision * recall) / np.maximum(precision + recall, 1e-12)
    best_f1 = float(np.max(f1))
    return {"auroc": auroc, "pr_auc": pr_auc, "best_f1": best_f1}


def _sloped_labels(y_true_2d: np.ndarray, radius: int) -> np.ndarray:
    """Build sloped tolerance mask in [0, 1] around positive intervals."""
    if radius <= 0:
        return y_true_2d.astype(np.float64)

    n_p, seq_len = y_true_2d.shape
    sloped = y_true_2d.astype(np.float64).copy()
    for p in range(n_p):
        pos = np.flatnonzero(y_true_2d[p] > 0)
        if len(pos) == 0:
            continue
        # Compute distance to nearest positive timestep inside patient p
        idx = np.arange(seq_len)
        dist = np.min(np.abs(idx[:, None] - pos[None, :]), axis=1)
        weight = np.clip(1.0 - dist / float(radius + 1), 0.0, 1.0)
        sloped[p] = np.maximum(sloped[p], weight)
    return sloped


def compute_vus_pr(
    y_true_2d: np.ndarray,
    scores_2d: np.ndarray,
    max_buffer: int = 5,
    n_thresholds: int = 150,
) -> float:
    """Compute range-tolerant VUS-PR (TSB-AD style) averaged over buffer radii 0..max_buffer.

    Never applies point-adjustment inflation; rewards boundary tolerance of ±r timesteps
    linearly while requiring continuous overlap across anomaly durations.
    """
    y_bin = (np.asarray(y_true_2d) > 0).astype(np.int32)
    scores = np.nan_to_num(np.asarray(scores_2d, dtype=np.float64), nan=0.0)

    total_pos = float(y_bin.sum())
    if total_pos <= 0.0 or total_pos >= y_bin.size:
        return 0.0

    # Build tail-dense thresholds so rare 1-2% anomaly spikes integrate accurately
    n_low = max(10, n_thresholds // 3)
    n_mid = max(20, (n_thresholds * 2) // 5)
    n_high = max(15, n_thresholds - n_low - n_mid)
    q_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.0, 0.90, n_low),
                np.linspace(0.90, 0.99, n_mid),
                np.linspace(0.99, 1.0, n_high),
            ]
        )
    )
    thresholds = np.unique(np.quantile(scores.ravel(), q_grid))[::-1]
    if len(thresholds) < 2:
        return float(total_pos / y_bin.size)

    sloped_cache = [_sloped_labels(y_bin, r) for r in range(max_buffer + 1)]
    pr_aucs = []

    for r, y_sloped in enumerate(sloped_cache):
        precisions = [1.0]
        recalls = [0.0]
        for th in thresholds:
            pred = (scores >= th).astype(np.float64)
            n_pred = float(pred.sum())
            if n_pred <= 0.0:
                continue
            tp_prec = float((pred * y_sloped).sum())
            prec = tp_prec / n_pred
            if r == 0:
                rec = float((pred * y_bin).sum()) / total_pos
            else:
                pred_dilated = maximum_filter1d(pred, size=2 * r + 1, axis=1, mode="constant")
                rec = float((pred_dilated * y_bin).sum()) / total_pos
            precisions.append(min(1.0, max(0.0, prec)))
            recalls.append(min(1.0, max(0.0, rec)))

        # End point: predict all positive
        precisions.append(float(y_sloped.mean()))
        recalls.append(1.0)

        rec_arr = np.asarray(recalls, dtype=np.float64)
        prec_arr = np.asarray(precisions, dtype=np.float64)
        order = np.argsort(rec_arr, kind="mergesort")
        rec_sorted = rec_arr[order]
        prec_sorted = prec_arr[order]
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        area = float(trapz_fn(prec_sorted, rec_sorted))
        pr_aucs.append(max(0.0, min(1.0, area)))

    return float(np.mean(pr_aucs))


def compute_missingness_correlation(
    scores_2d: np.ndarray,
    mask_3d: np.ndarray,
) -> Dict[str, float]:
    """Audit whether anomaly scores spuriously correlate with row missingness rate."""
    s = np.nan_to_num(scores_2d.ravel().astype(np.float64), nan=0.0)
    miss_rate = (1.0 - mask_3d.mean(axis=-1)).ravel().astype(np.float64)
    if np.std(s) < 1e-9 or np.std(miss_rate) < 1e-9:
        return {"pearson_r": 0.0, "spearman_r": 0.0}

    pearson_r = float(np.corrcoef(s, miss_rate)[0, 1])
    sp_r = float(spearmanr(s, miss_rate).statistic)
    if np.isnan(pearson_r):
        pearson_r = 0.0
    if np.isnan(sp_r):
        sp_r = 0.0
    return {"pearson_r": pearson_r, "spearman_r": sp_r}


def rank_aggregate(
    score_dict: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
    """Compute percentile-rank consensus score and leave-one-out Model Centrality."""
    names = list(score_dict.keys())
    if not names:
        raise ValueError("score_dict must not be empty.")

    first = score_dict[names[0]]
    shape = first.shape
    ranks: Dict[str, np.ndarray] = {}
    flat_ranks: Dict[str, np.ndarray] = {}

    for name in names:
        arr = np.nan_to_num(score_dict[name].ravel().astype(np.float64), nan=0.0)
        r = rankdata(arr, method="average") / float(len(arr))
        flat_ranks[name] = r.astype(np.float32)
        ranks[name] = r.reshape(shape).astype(np.float32)

    stacked = np.stack([flat_ranks[n] for n in names], axis=0)
    consensus_flat = stacked.mean(axis=0)
    consensus_2d = consensus_flat.reshape(shape).astype(np.float32)

    centrality_loo: Dict[str, float] = {}
    corr_consensus: Dict[str, float] = {}
    for name in names:
        others = [flat_ranks[o] for o in names if o != name]
        if others:
            corrs = []
            for o_vec in others:
                val = float(np.corrcoef(flat_ranks[name], o_vec)[0, 1])
                if not np.isnan(val):
                    corrs.append(val)
            centrality_loo[name] = float(np.mean(corrs)) if corrs else 0.0
        else:
            centrality_loo[name] = 1.0
        c_val = float(np.corrcoef(flat_ranks[name], consensus_flat)[0, 1])
        corr_consensus[name] = 0.0 if np.isnan(c_val) else c_val

    return consensus_2d, ranks, centrality_loo, corr_consensus


def find_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Find the unadjusted decision threshold that maximizes F1 on precision-recall curve."""
    y = (np.asarray(y_true).ravel() > 0).astype(np.int32)
    s = np.nan_to_num(np.asarray(scores).ravel().astype(np.float64), nan=0.0)
    if len(np.unique(y)) < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y, s)
    if len(thresholds) == 0:
        return float(np.median(s))
    p = precision[:-1]
    r = recall[:-1]
    f1 = (2.0 * p * r) / np.maximum(p + r, 1e-12)
    best_idx = int(np.argmax(f1))
    return float(thresholds[min(best_idx, len(thresholds) - 1)])


def compute_confusion_summary(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> Dict[str, float]:
    """Compute binary confusion matrix counts and standard classification rates."""
    y = (np.asarray(y_true).ravel() > 0).astype(np.int32)
    s = np.nan_to_num(np.asarray(scores).ravel().astype(np.float64), nan=0.0)
    pred = (s >= float(threshold)).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tn_i, fp_i, fn_i, tp_i = int(tn), int(fp), int(fn), int(tp)
    total = max(1, tn_i + fp_i + fn_i + tp_i)

    precision = tp_i / (tp_i + fp_i) if (tp_i + fp_i) > 0 else 0.0
    recall = tp_i / (tp_i + fn_i) if (tp_i + fn_i) > 0 else 0.0
    specificity = tn_i / (tn_i + fp_i) if (tn_i + fp_i) > 0 else 0.0
    fpr = fp_i / (tn_i + fp_i) if (tn_i + fp_i) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp_i + tn_i) / total
    balanced_accuracy = 0.5 * (recall + specificity)
    alert_rate = (tp_i + fp_i) / total

    return {
        "threshold": float(threshold),
        "tn": tn_i,
        "fp": fp_i,
        "fn": fn_i,
        "tp": tp_i,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "f1": float(f1),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "alert_rate": float(alert_rate),
    }
