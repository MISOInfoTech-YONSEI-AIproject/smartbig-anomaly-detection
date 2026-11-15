import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from features import longest_run, quality_gate


class MotionAnomalyDetector:
    def __init__(self, model_directory):
        self.directory = Path(model_directory)
        self.config = json.loads((self.directory / "inference_config.json").read_text())
        self.models = [joblib.load(self.directory / f) for f in self.config["model_files"]]

    @staticmethod
    def _times(items):
        if any(pd.Timestamp(t).tzinfo is None for t in items):
            raise ValueError("timestamps must include timezone offsets")
        return pd.to_datetime(items, utc=True)

    def predict(self, payload):
        values = np.asarray(payload["motion"], float)
        raw_mask = np.asarray(payload["mask"])
        if values.shape != (30,) or raw_mask.shape != (30,):
            raise ValueError("exactly 30 motion values and masks required")
        if not np.isin(raw_mask, [0, 1]).all():
            raise ValueError("mask values must be 0 or 1")
        mask = raw_mask.astype(bool)
        if not np.isfinite(values[mask]).all():
            raise ValueError("non-finite observed value")
        times = self._times(payload["timestamps"])
        if len(times) != 30 or not np.all(np.diff(times.asi8) == 60_000_000_000):
            raise ValueError("timestamps must be increasing at one-minute intervals")
        missing_run = int(longest_run(~mask[None])[0])
        result = dict(status="insufficient_data", anomaly_score=None, review_flag=None,
                      threshold=self.config["threshold"], valid_observations=int(mask.sum()),
                      maximum_missing_run=missing_run, clinical_risk=None,
                      risk_categories={k:"not_assessed" for k in ["excretion", "pressure_injury", "fall_exit", "respiration", "sleep"]},
                      score_time=times[-1].isoformat(), personal_baseline_available=False)
        if not quality_gate(values[None], mask[None])[0]:
            return result
        past = np.array([[np.nan, np.nan, 0.0]])
        if "history" in payload and payload["history"]:
            history = payload["history"]
            if not payload.get("patient_id") or history.get("patient_id") != payload["patient_id"]:
                raise ValueError("history must belong to the same patient")
            ht = self._times(history["timestamps"])
            hx = np.asarray(history["motion"], float)
            hm = np.asarray(history["mask"])
            if hx.ndim != 1 or hm.shape != hx.shape or len(ht) != len(hx) or not np.isin(hm, [0, 1]).all():
                raise ValueError("invalid history arrays")
            if not np.isfinite(hx[hm.astype(bool)]).all():
                raise ValueError("non-finite observed history value")
            if len(ht) and (ht.max() >= times[0] or ht.duplicated().any()):
                raise ValueError("history must precede the window without duplicate timestamps")
            if len(ht) > 1 and np.any(np.diff(ht.asi8) <= 0):
                raise ValueError("history must be ordered")
            good = hm.astype(bool) & np.isfinite(hx) & (ht >= times[0] - pd.Timedelta(minutes=60))
            if good.sum():
                past = np.array([[hx[good].mean(), hx[good].std(ddof=1) if good.sum()>1 else np.nan, good.sum()]])
            result["personal_baseline_available"] = bool(good.sum() >= 24)
        batch = dict(motion=values[None], mask=mask[None], past=past,
                     conflict=np.zeros((1,30), bool), context=np.zeros((1,30,3)),
                     context_mask=np.zeros((1,30,3),bool))
        score = float(np.mean([m.score(batch)[0] for m in self.models]))
        result.update(status="scored", anomaly_score=score, review_flag=score>=self.config["threshold"])
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    try:
        result = MotionAnomalyDetector(a.model_dir).predict(json.loads(a.input.read_text()))
    except (ValueError, KeyError, TypeError) as exc:
        result = {"status":"invalid_input", "anomaly_score":None, "review_flag":None, "reason":str(exc)}
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(text)
    else:
        print(text)
