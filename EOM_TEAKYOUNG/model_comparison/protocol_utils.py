from pathlib import Path
from dataclasses import replace
import csv, json, hashlib
import numpy as np
from evaluation_data import coherent_view, raw_motion

def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)

def array_hash(x, mask):
    return hashlib.sha256(x.tobytes()+mask.tobytes()).hexdigest()

def original_view(d, scalers):
    x, m = coherent_view(d, raw_motion(d, scalers), scalers)
    return replace(d, X=x, feature_mask=m)

def labels(d):
    return np.array([r["injection_type"] != "reference" for r in d.metadata], dtype=int)

def choose_threshold(y, scores):
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    valid = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[valid], tpr[valid], thresholds[valid]
    order = np.lexsort((-thresholds, (fpr+1-tpr)/2, np.maximum(fpr, 1-tpr)))
    return float(thresholds[order[0]])

def metrics(y, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score, confusion_matrix, f1_score
    if not np.isfinite(scores).all(): raise ValueError("비유한 이상 점수")
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel()
    return {"n": len(y), "reference": int(tn+fp), "injected": int(tp+fn),
            "average_precision": float(average_precision_score(y, scores)), "roc_auc": float(roc_auc_score(y, scores)),
            "f1": float(f1_score(y, scores >= threshold, zero_division=0)),
            "precision": float(tp/max(tp+fp, 1)), "injected_recall": float(tp/max(tp+fn, 1)),
            "reference_alert_rate": float(fp/max(tn+fp, 1)), "injected_miss_rate": float(fn/max(tp+fn, 1)),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": threshold}

def rule_fit(x, mask):
    center, scale = [], []
    for c in range(4):
        values = x[:, :, c][mask[:, :, c]]
        center.append(float(np.median(values)))
        low, high = np.quantile(values, [.25, .75]); scale.append(float(max(high-low, .1)))
    return {"center": center, "scale": scale, "feature_indices": [0, 1, 2, 3]}

def rule_scores(d, rule):
    z = np.abs((d.X[:, :, :4]-np.asarray(rule["center"]))/np.asarray(rule["scale"]))
    return np.where(d.feature_mask[:, :, :4], z, 0).max((1, 2))
