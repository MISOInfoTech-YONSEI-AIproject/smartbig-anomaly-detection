import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor

PREVIOUS = Path(__file__).resolve().parents[2] / "feature_comparison/src"
sys.path.append(str(PREVIOUS))
from core import (Dataset, Features, BUDGETS, TYPES, audit_data, evaluation,
                  policies, quality_gate, longest_run, subset, sha, write_json)

SMALL = ["motion_mean", "motion_std", "motion_q90", "zero_fraction",
         "delta_abs_max", "max_split_mean_change", "low_run_fraction", "local_deviation_max"]
ACUTE = ["delta_abs_mean", "delta_abs_q90", "delta_abs_max",
         "curvature_abs_mean", "turn_fraction", "local_deviation_max"]
SUSTAINED = ["motion_mean", "motion_std", "zero_fraction", "low_fraction",
             "low_run_fraction", "high_run_fraction", "half_mean_change", "max_split_mean_change"]
RELATIVE = ["mean_relative_to_past", "q90_relative_to_past",
            "max_relative_to_past", "std_relative_to_past"]


class HistoryDataset(Dataset):
    def __init__(self, repository):
        super().__init__(repository)
        ordered = self.df.sort_values(["patient_id", "device_id", "timestamp"]).copy()
        columns = ["mean30", "std30", "count30", "median60", "scale60", "count60"]
        ordered[columns] = np.nan
        for _, group in ordered.groupby(["patient_id", "device_id"], dropna=True, sort=False):
            series = pd.Series(group.motion_index.where(group.motion_index_mask.eq(1)).to_numpy(),
                               index=pd.DatetimeIndex(group.timestamp))
            r30 = series.rolling("30min", closed="left", min_periods=1)
            r60 = series.rolling("60min", closed="left", min_periods=1)
            for name, values in [("mean30", r30.mean()), ("std30", r30.std()),
                                 ("count30", r30.count()), ("median60", r60.median()),
                                 ("scale60", (r60.quantile(.75) - r60.quantile(.25)) / 1.349),
                                 ("count60", r60.count())]:
                ordered.loc[group.index, name] = values.to_numpy()
        self.additional_history = ordered.set_index("row_id")[columns]

    def augment(self, batch, row_ids):
        batch = super().augment(batch, row_ids)
        h = self.additional_history.loc[row_ids[:, 0]].to_numpy(float)
        batch["past30"] = h[:, :3]
        batch["past60_robust"] = h[:, 3:]
        return batch


def history_key(context):
    return {"none": "past", "mean60": "past", "mean30": "past30", "robust60": "past60_robust"}[context]


class SelectedFeatures(Features):
    def __init__(self, group, context):
        super().__init__("combined")
        self.group, self.context = group, context

    def fit(self, batch):
        raw = batch["motion"][batch["mask"] & np.isfinite(batch["motion"])]
        self.robust_center = float(np.median(raw))
        self.robust_scale = max(float(np.subtract(*np.quantile(raw, [.75, .25])) / 1.349), 1e-6)
        return super().fit(batch)

    def frame(self, batch):
        h = batch[history_key(self.context)]
        frame = super().frame({**batch, "past": h})
        if self.context == "robust60":
            ready = (h[:, 2] >= 24) & np.isfinite(h[:, :2]).all(1)
            center = np.where(ready, h[:, 0], self.robust_center)
            scale = np.where(ready, np.maximum(h[:, 1], self.robust_scale * .25), self.robust_scale)
            for name, values in [(RELATIVE[0], frame.motion_mean), (RELATIVE[1], frame.motion_q90),
                                 (RELATIVE[2], frame.motion_max)]:
                frame[name] = (values - center) / scale
            frame[RELATIVE[3]] = frame.motion_std / scale
        if self.group == "full":
            return frame
        names = {"small": SMALL, "acute": ACUTE, "sustained": SUSTAINED}[self.group].copy()
        if self.context != "none":
            names += {"small": RELATIVE, "acute": RELATIVE[2:], "sustained": RELATIVE[:2]}[self.group]
        return frame[names]


class Detector:
    def __init__(self, config):
        self.config = config.copy()

    def fit(self, train):
        c = self.config
        self.processor = SelectedFeatures(c["group"], c["context"]).fit(train)
        self.model = LocalOutlierFactor(n_neighbors=c["neighbors"], metric=c["metric"], novelty=True, n_jobs=1)
        self.model.fit(self.processor.transform(train))
        return self

    def score(self, batch):
        result = -self.model.score_samples(self.processor.transform(batch))
        if not np.isfinite(result).all():
            raise ValueError("non-finite score")
        return np.asarray(result, dtype=np.float64)


class Fusion:
    def __init__(self, acute, sustained, mode, weight=1.):
        self.acute, self.sustained, self.mode, self.weight = acute, sustained, mode, weight

    def fit_calibration(self, original_scores):
        x = np.log(np.maximum(np.asarray(original_scores, dtype=float), 1e-12))
        self.center = np.median(x, axis=1)
        self.scale = np.subtract(*np.quantile(x, [.75, .25], axis=1))
        self.scale = np.maximum(self.scale, 1e-6)
        return self

    def combine(self, raw_scores):
        z = (np.log(np.maximum(np.asarray(raw_scores, dtype=float), 1e-12)) - self.center[:, None]) / self.scale[:, None]
        if self.mode == "max":
            return np.maximum(self.weight * z[0], z[1])
        return (self.weight * z[0] + z[1]) / (self.weight + 1)

    def score(self, batch):
        return self.combine([self.acute.score(batch), self.sustained.score(batch)])


def configurations():
    views = [("small", "none"), ("small", "mean30"), ("small", "mean60"), ("small", "robust60"),
             ("acute", "none"), ("acute", "mean30"), ("acute", "mean60"),
             ("sustained", "none"), ("sustained", "mean30"), ("sustained", "mean60"),
             ("full", "mean30"), ("full", "mean60")]
    return [dict(id=f"{group}_{context}_k{k}_{metric}", group=group, context=context, neighbors=k, metric=metric)
            for group, context in views for k in [10, 30, 50, 75] for metric in ["euclidean", "manhattan"]]


BASELINE = "full_mean60_k50_euclidean"


def ranking_value(metrics, typ=None):
    rows = metrics[metrics.policy.str.startswith("alarm_") & metrics.type.isin([typ] if typ else TYPES)]
    return float(rows.recall.mean())


def time_index(values, expected=None):
    if expected is not None and len(values) != expected:
        raise ValueError("incorrect timestamp count")
    parsed = [pd.Timestamp(x) for x in values]
    if any(pd.isna(x) or x.tzinfo is None for x in parsed):
        raise ValueError("explicit timezone required")
    result = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True))
    if result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError("timestamps must be unique and ordered")
    return result


def observations(values, flags, count=None):
    if count is not None and (len(values) != count or len(flags) != count):
        raise ValueError("expected 30 observations")
    if any(not isinstance(v, bool) for v in flags):
        raise ValueError("mask must contain booleans")
    x, m = np.asarray(values, dtype=float), np.asarray(flags, dtype=bool)
    if x.ndim != 1 or x.shape != m.shape:
        raise ValueError("observation dimensions disagree")
    if not np.isfinite(x[m]).all() or ((x[m] < 0) | (x[m] > 1)).any():
        raise ValueError("observed motion must be finite and within 0 to 1")
    return x, m


def prepare_payload(payload):
    x, m = observations(payload["motion"], payload["mask"], 30)
    t = time_index(payload["timestamps"], 30)
    if not (np.diff(t.asi8) == 60 * 10**9).all():
        raise ValueError("one-minute intervals required")
    b = {"motion": x[None, :], "mask": m[None, :]}
    for key in ["past", "past30", "past60_robust"]:
        b[key] = np.array([[np.nan, np.nan, 0.]])
    h = payload.get("history")
    if h:
        ht = time_index(h["timestamps"])
        hx, hm = observations(h["motion"], h["mask"])
        if len(ht) != len(hx) or (ht >= t[0]).any():
            raise ValueError("history must end before current window and have matching lengths")
        if h.get("same_patient_and_device") is True:
            for minutes, key in [(30, "past30"), (60, "past")]:
                v = hx[hm & (ht >= t[0] - pd.Timedelta(minutes=minutes))]
                if len(v):
                    b[key] = np.array([[v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v)]])
                    if minutes == 60:
                        b["past60_robust"] = np.array([[np.median(v), np.subtract(*np.quantile(v, [.75, .25])) / 1.349, len(v)]])
    return b, t


def score_payload(bundle, payload, policy):
    if policy not in bundle["thresholds"]:
        raise ValueError("choose alarm_01, alarm_05, alarm_10, alarm_20, or balanced")
    b, t = prepare_payload(payload)
    observed = b["mask"] & np.isfinite(b["motion"])
    result = dict(status="insufficient_data", anomaly_score=None, review_required=None,
                  observed_count=int(observed.sum()), longest_missing_run=int(longest_run(~observed)[0]),
                  policy=policy, threshold=float(bundle["thresholds"][policy]), timestamp=t[-1].isoformat(),
                  clinical_risk="not_evaluated", operating_policy_confirmed=False,
                  history_available={k: bool(b[k][0, 2] >= 24 and np.isfinite(b[k][0, :2]).all())
                                     for k in ["past", "past30", "past60_robust"]})
    if quality_gate(b["motion"], b["mask"])[0]:
        score = float(bundle["model"].score(b)[0])
        result.update(status="scored", anomaly_score=score, review_required=bool(score >= result["threshold"]))
    return result
