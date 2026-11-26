"""One call advances exactly one minute of a single observation segment."""
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path

if __package__ == "inference":
    from src.stream import RealtimeMTSelfSupInferencer
else:
    from ..src.stream import RealtimeMTSelfSupInferencer

ROOT = Path(__file__).resolve().parents[1]


def stream_key(row):
    parts = []
    for name in ("patient_id", "device_id", "sequence_id"):
        value = row[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a nonempty string")
        parts.append(value)
    return tuple(parts)


class CausalMTAD:
    def __init__(self, policy=None):
        self.config = json.loads((ROOT / "configs/inference.json").read_text())
        self.policy = policy or self.config["default_policy"]
        self.threshold = self.config["thresholds"][self.policy]
        path = ROOT / "weights" / self.config["weight_file"]
        if not path.is_file():
            raise FileNotFoundError(
                "Copy the approved checkpoint from the private repository into weights/."
            )
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != self.config["weight_sha256"]
        ):
            raise ValueError("Unexpected checkpoint SHA-256")
        self._engine = RealtimeMTSelfSupInferencer(path)
        self.features = tuple(self._engine.feature_names)
        self._last = {}

    def close_segment(self, patient_id, device_id, sequence_id):
        key = (patient_id, device_id, sequence_id)
        self._engine.reset_patient(key)
        self._last.pop(key, None)

    def step(self, row):
        key = stream_key(row)
        stamp = datetime.fromisoformat(str(row["timestamp"]).replace("Z", "+00:00"))
        if stamp.utcoffset() is None or stamp.second or stamp.microsecond:
            raise ValueError(
                "timestamp must have a time zone and be aligned to a minute"
            )
        if key in self._last and stamp - self._last[key] != timedelta(minutes=1):
            raise ValueError(
                "Minutes must be consecutive. Use a new sequence_id after a gap."
            )
        clean = {"gateway_quality_raw": row.get("gateway_quality_raw", "")}
        for j, name in enumerate(self.features):
            mask = row[f"{name}_mask"]
            if mask not in (0, 1, "0", "1"):
                raise ValueError(f"Invalid binary mask for {name}")
            value = row[name]
            if mask in (0, "0"):
                clean[name] = None
                continue
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite observed value for {name}")
            if j not in self._engine.continuous_set and value not in (0, 1):
                raise ValueError(f"Invalid binary value for {name}")
            clean[name] = value
        raw = self._engine.step(key, clean, self.threshold)
        self._last[key] = stamp
        channels = raw["channel_scores"]
        observed = [k for k in self.features if channels[k] is not None]
        top = sorted(observed, key=channels.get, reverse=True)[:3]
        return {
            "model": self.config["model"],
            "model_version": self.config["version"],
            "timestamp": stamp.isoformat(),
            "status": "scored" if observed else "insufficient_data",
            "score": raw["score"] if observed else None,
            "threshold": self.threshold,
            "threshold_policy": self.policy,
            "alert": raw["is_anomaly"] if observed else None,
            "history_minutes": raw["window_len"],
            "observed_channels": len(observed),
            "missing_rate": 1 - len(observed) / len(self.features),
            "warming_up": raw["window_len"] < self._engine.window_size,
            "channel_scores": channels,
            "top_channels": [{"channel": k, "score": channels[k]} for k in top],
            "fall_status": "unverified",
        }

    def sequence(self, rows):
        for row in rows:
            yield self.step(row)
