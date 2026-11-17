import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core import longest_run, quality_gate, score_bundle


def timestamps(values, length=None):
    if length is not None and len(values) != length:
        raise ValueError(f"expected {length} timestamps")
    parsed = [pd.Timestamp(value) for value in values]
    if any(pd.isna(value) or value.tzinfo is None for value in parsed):
        raise ValueError("timestamps require explicit timezone")
    result = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True))
    if result.has_duplicates or not result.is_monotonic_increasing:
        raise ValueError("timestamps must be unique and ordered")
    return result


def prepare(payload):
    if len(payload["motion"]) != 30 or len(payload["mask"]) != 30:
        raise ValueError("expected 30 motion values and masks")
    if any(not isinstance(value, bool) for value in payload["mask"]):
        raise ValueError("mask entries must be true or false")
    values = np.asarray(payload["motion"], dtype=float)
    mask = np.asarray(payload["mask"], dtype=bool)
    if values.ndim != 1 or not np.isfinite(values[mask]).all():
        raise ValueError("observed motion must be finite numeric values")
    if ((values[mask] < 0) | (values[mask] > 1)).any():
        raise ValueError("observed motion must be within the supplied data range 0 to 1")
    time = timestamps(payload["timestamps"], 30)
    if not (np.diff(time.asi8) == 60 * 10**9).all():
        raise ValueError("current window must have one-minute intervals")
    past = np.array([[np.nan, np.nan, 0.]])
    history = payload.get("history")
    if history:
        ht = timestamps(history["timestamps"])
        hx = np.asarray(history["motion"], dtype=float)
        raw_mask = history["mask"]
        if any(not isinstance(value, bool) for value in raw_mask):
            raise ValueError("history masks must be true or false")
        hm = np.asarray(raw_mask, dtype=bool)
        if hx.ndim != 1 or hx.shape != hm.shape or len(hx) != len(ht):
            raise ValueError("history dimensions disagree")
        if (ht >= time[0]).any():
            raise ValueError("history must end before the current window")
        if not np.isfinite(hx[hm]).all() or ((hx[hm] < 0) | (hx[hm] > 1)).any():
            raise ValueError("invalid observed history values")
        if history.get("same_patient_and_device") is True:
            valid = hm & (ht >= time[0] - pd.Timedelta(minutes=60))
            v = hx[valid]
            if len(v):
                past = np.array([[float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else np.nan, len(v)]])
    return {"motion": values[None, :], "mask": mask[None, :], "past": past}, time


class MovementDetector:
    def __init__(self, model_path, policy):
        self.bundle = joblib.load(model_path)
        if policy not in self.bundle["thresholds"]:
            raise ValueError("unknown policy; choose alarm_01, alarm_05, alarm_10, alarm_20, or balanced")
        self.policy = policy

    def predict(self, payload):
        batch, time = prepare(payload)
        observed = batch["mask"] & np.isfinite(batch["motion"])
        ready = bool(batch["past"][0, 2] >= 24 and np.isfinite(batch["past"][0, :2]).all())
        result = dict(status="scored", observed_count=int(observed.sum()),
                      longest_missing_run=int(longest_run(~observed)[0]), personal_history_available=ready,
                      policy=self.policy, threshold=float(self.bundle["thresholds"][self.policy]),
                      timestamp=time[-1].isoformat(), risk_classification="not_evaluated",
                      operating_policy_confirmed=False, anomaly_score=None, review_required=None)
        if not quality_gate(batch["motion"], batch["mask"])[0]:
            result["status"] = "insufficient_data"
            return result
        score = float(score_bundle(self.bundle, batch)[0])
        result["anomaly_score"] = score
        result["review_required"] = bool(score >= result["threshold"])
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--policy", required=True, choices=["alarm_01", "alarm_05", "alarm_10", "alarm_20", "balanced"])
    args = parser.parse_args()
    model = MovementDetector(args.model, args.policy)
    print(json.dumps(model.predict(json.loads(args.input.read_text())), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
