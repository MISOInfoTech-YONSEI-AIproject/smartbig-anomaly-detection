import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from refinement_core import (BASELINE, TYPES, HistoryDataset, prepare_payload,
                             score_payload, sha, write_json)
from core import score_bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root, run = args.repository.resolve(), args.run.resolve()
    source = HistoryDataset(root)
    protocol = json.loads((run / "protocol.json").read_text())
    freeze = json.loads((run / "selection_frozen.json").read_text())
    checks = {}

    def check(name, value):
        checks[name] = bool(value)
        if not value:
            raise AssertionError(name)

    check("protocol_frozen", freeze["protocol_sha256"] == sha(run / "protocol.json"))
    check("inputs_unchanged", source.manifest() == protocol["inputs"])
    for path, digest in protocol["code"].items():
        check(f"code:{path}", sha(root / path) == digest)
    ranking = pd.read_csv(run / "validation_ranking.csv", float_precision="round_trip")
    check("selection_uses_validation", ranking.iloc[0].configuration == freeze["selected"]["configuration"] and not freeze["test_used_for_selection"])
    metric_count = 0
    for split in ["validation", "test"]:
        b = source.evaluation(split)
        frame = pd.read_csv(run / f"{split}_metrics.csv", float_precision="round_trip")
        for name, rows in frame.groupby("configuration", sort=False):
            z = np.load(run / "cache" / f"{'test_' if split == 'test' else ''}{name}.npz")
            scores = z["evaluation"]
            for _, row in rows.iterrows():
                keep = (b["meta"].evaluation_role.eq("primary") if row.type == "primary" else b["meta"].paired_transformation_type.eq(row.type)).to_numpy()
                y, s = b["y"][keep].astype(bool), scores[keep]
                p = s >= row.threshold
                tp, fp, fn, tn = int((y & p).sum()), int((~y & p).sum()), int((y & ~p).sum()), int((~y & ~p).sum())
                expected = dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp / max(tp + fp, 1),
                                recall=tp / (tp + fn), f1=2 * tp / max(2 * tp + fp + fn, 1),
                                background_alarm_rate=fp / (fp + tn), miss_rate=fn / (tp + fn),
                                auroc=roc_auc_score(y, s), average_precision=average_precision_score(y, s))
                if any(not np.isclose(row[k], value, rtol=1e-11, atol=1e-12) for k, value in expected.items()):
                    raise AssertionError(f"metric mismatch {split}/{name}/{row.policy}/{row.type}")
                metric_count += 1
                if split == "validation" and row.policy.startswith("alarm_"):
                    budget = int(row.policy[-2:]) / 100
                    if row.type in TYPES:
                        check_name = f"budget:{name}:{row.policy}:{row.type}"
                        if fp / (fp + tn) > budget + 1e-12: raise AssertionError(check_name)
                    if (z["original"] >= row.threshold).mean() > budget + 1e-12:
                        raise AssertionError("full-original validation budget exceeded")
        checks[f"{split}_metrics_recomputed"] = True
    checks["validation_combined_alert_budget"] = True
    original = source.original("test")
    previous = joblib.load(root / "KIM_YONGJOON/model/feature_comparison/models/selected_model.joblib")
    old_scores = score_bundle(previous, original)
    new_baseline = joblib.load(run / "models" / f"{BASELINE}.joblib")
    check("previous_baseline_reproduced", np.allclose(old_scores, new_baseline.score(original), rtol=1e-10, atol=1e-12))
    history_count = 0
    for split in ["train", "validation", "test"]:
        b = source.original(split)
        for i in np.linspace(0, len(b["motion"]) - 1, 40, dtype=int):
            first = source.rows(b["row_ids"][[i]]).iloc[0]
            if pd.isna(first.device_id):
                for key in ["past", "past30", "past60_robust"]:
                    check("unknown_device_history_empty", not np.isfinite(b[key][i, 0]))
                continue
            base = source.df[(source.df.patient_id == first.patient_id) & (source.df.device_id == first.device_id) &
                             (source.df.timestamp < first.timestamp) & source.df.motion_index_mask.eq(1)]
            for minutes, key in [(30, "past30"), (60, "past"), (60, "past60_robust")]:
                v = base.loc[base.timestamp >= first.timestamp - pd.Timedelta(minutes=minutes), "motion_index"].dropna().to_numpy(float)
                if not len(v):
                    check("empty_past", b[key][i, 2] == 0 or not np.isfinite(b[key][i, 2]))
                    continue
                stats = [np.median(v), (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349, len(v)] if key.endswith("robust") else [np.mean(v), np.std(v, ddof=1) if len(v) > 1 else np.nan, len(v)]
                if not np.allclose(stats, b[key][i], equal_nan=True, rtol=1e-9, atol=1e-10):
                    raise AssertionError(f"history mismatch {split}/{i}/{key}")
            history_count += 1
    bundle = joblib.load(run / "selected_model.joblib")
    expected = bundle["model"].score(original)
    for i in np.linspace(0, len(original["motion"]) - 1, 24, dtype=int):
        rows = source.rows(original["row_ids"][[i]])
        first = rows.iloc[0]
        h = source.df[(source.df.patient_id == first.patient_id) & (source.df.device_id == first.device_id) &
                      (source.df.timestamp < first.timestamp) & (source.df.timestamp >= first.timestamp - pd.Timedelta(minutes=90))].sort_values("timestamp")
        payload = dict(motion=original["motion"][i].tolist(), mask=original["mask"][i].tolist(),
                       timestamps=[x.isoformat() for x in rows.timestamp])
        if len(h):
            payload["history"] = dict(motion=h.motion_index.to_numpy(float).tolist(), mask=h.motion_index_mask.eq(1).tolist(),
                                      timestamps=[x.isoformat() for x in h.timestamp], same_patient_and_device=True)
        ready, _ = prepare_payload(payload)
        for key in ["past", "past30", "past60_robust"]:
            if original[key][i, 2] >= 24:
                if not np.allclose(ready[key][0], original[key][i], equal_nan=True, atol=1e-10):
                    raise AssertionError("inference history mismatch")
        predicted = score_payload(bundle, payload, "alarm_05")
        if not np.isclose(predicted["anomaly_score"], expected[i], atol=1e-10):
            raise AssertionError("inference differs from experiment")
    bad = {**original, "motion": original["motion"].copy()}
    bad["motion"][~original["mask"]] = 1e10
    check("invalid_placeholder_invariant", np.allclose(bundle["model"].score(bad), expected, atol=1e-10))
    checks["independent_history"] = True
    checks["real_window_inference_24"] = True
    write_json(run / "independent_verification.json", dict(checks=checks, metric_rows=metric_count,
               history_windows=history_count, actual_inference_windows=24, model_sha256=sha(run / "selected_model.joblib"),
               clinical_performance_verified=False))
    print(f"passed: {metric_count} metric rows, {history_count} histories, 24 real-window inference cases")


if __name__ == "__main__":
    main()
