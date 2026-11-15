import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix


def measure(y, scores, threshold):
    pred = np.asarray(scores) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(precision=float(p), recall=float(r), f1=float(f), auroc=float(roc_auc_score(y, scores)),
                average_precision=float(average_precision_score(y, scores)),
                background_alarm_rate=float(fp/(tn+fp)), miss_rate=float(fn/(tp+fn)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), threshold=float(threshold))


def conservative_threshold(scores, alpha=.05):
    x = np.sort(np.asarray(scores, float))
    allowed = int(np.floor(alpha * len(x)))
    return float(np.nextafter(x[-allowed-1], np.inf))


def thresholds(meta, y, scores, original_scores):
    primary = meta.evaluation_role.eq("primary").to_numpy()
    high = conservative_threshold(original_scores)
    for t in ["isolated_spike", "level_shift"]:
        m = primary & meta.paired_transformation_type.eq(t).to_numpy() & (y == 0)
        high = max(high, conservative_threshold(scores[m]))
    choices = np.r_[np.unique(scores[primary]), np.nextafter(scores[primary].max(), np.inf)]
    candidates = []
    for threshold in choices:
        pred = scores[primary] >= threshold
        labels = y[primary]
        fpr, fnr = float(pred[labels == 0].mean()), float((~pred[labels == 1]).mean())
        candidates.append((max(fpr, fnr), fnr, -threshold, threshold))
    return {"background_05": high, "balanced": float(min(candidates)[-1])}


def evaluate(meta, y, scores, cutoffs):
    output = []
    for policy, threshold in cutoffs.items():
        for typ in ["primary", "isolated_spike", "level_shift", "variability_increase"]:
            selected = (meta.evaluation_role.eq("primary") if typ == "primary"
                        else meta.paired_transformation_type.eq(typ)).to_numpy()
            if not selected.any():
                continue
            result = measure(y[selected], scores[selected], threshold)
            result.update(policy=policy, type=typ, n=int(selected.sum()))
            output.append(result)
    return pd.DataFrame(output)
