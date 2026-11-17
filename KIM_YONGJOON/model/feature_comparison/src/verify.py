import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core import Dataset, Features, score_bundle, sha, write_json
from inference import MovementDetector


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--package", required=True, type=Path)
    args = parser.parse_args()
    frozen = json.loads((args.run / "selection_frozen.json").read_text())
    protocol = json.loads((args.run / "protocol.json").read_text())
    checks = {}
    checks["protocol_frozen"] = sha(args.run / "protocol.json") == frozen["protocol_sha256"]
    for name, digest in protocol["code_sha256"].items():
        checks[f"code_{name}"] = sha(args.package / "src" / name) == digest
    source = Dataset(args.repository)
    checks["source_files_unchanged"] = source.manifest() == protocol["inputs"]
    counted = 0
    for split in ["validation", "test"]:
        batch = source.evaluation(split)
        frame = pd.read_csv(args.run / f"{split}_metrics.csv", float_precision="round_trip")
        for identifier, part in frame.groupby("configuration"):
            prefix = "test_" if split == "test" else ""
            z = np.load(args.run / "cache" / f"{prefix}{identifier}.npz")
            scores = z["scores"].astype(float)
            for row in part.itertuples():
                idx = (batch["meta"].evaluation_role.eq("primary") if row.type == "primary"
                       else batch["meta"].paired_transformation_type.eq(row.type)).to_numpy()
                positive = batch["y"][idx] == 1
                alert = scores[idx] >= row.threshold
                tp, fp = int((alert & positive).sum()), int((alert & ~positive).sum())
                fn, tn = int((~alert & positive).sum()), int((~alert & ~positive).sum())
                assert (tp, fp, fn, tn) == (row.tp, row.fp, row.fn, row.tn), (split, identifier, row.policy, row.type, (tp, fp, fn, tn), (row.tp, row.fp, row.fn, row.tn))
                precision = tp / (tp + fp) if tp + fp else 0.
                recall = tp / (tp + fn)
                f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
                np.testing.assert_allclose([row.precision, row.recall, row.f1, row.background_alarm_rate],
                                           [precision, recall, f1, fp / (fp + tn)], atol=1e-12, rtol=0)
                counted += 1
        checks[f"{split}_metrics_recomputed"] = True
    validation = pd.read_csv(args.run / "validation_metrics.csv")
    scores = validation[validation.type.isin(["isolated_spike", "level_shift"]) & validation.policy.str.startswith("alarm_")].groupby("configuration").recall.mean()
    checks["selection_uses_validation_maximum"] = np.isclose(scores[frozen["selected"]["configuration"]], scores.max())
    rng = np.random.default_rng(20261120)
    chosen = source.df.iloc[rng.choice(len(source.df), 100, replace=False)]
    groups = {key: group for key, group in source.df.groupby(["patient_id", "device_id"], dropna=True)}
    for row in chosen.itertuples():
        actual = source.history.loc[row.row_id].to_numpy(float)
        if pd.isna(row.device_id):
            assert np.isnan(actual).all()
            continue
        group = groups[(row.patient_id, row.device_id)]
        valid = group.timestamp.ge(row.timestamp - pd.Timedelta(minutes=60)) & group.timestamp.lt(row.timestamp) & group.motion_index_mask.eq(1)
        values = group.loc[valid, "motion_index"].to_numpy(float)
        if len(values):
            expected = [values.mean(), values.std(ddof=1) if len(values) > 1 else np.nan, len(values)]
            np.testing.assert_allclose(actual, expected, atol=1e-10, equal_nan=True)
        else:
            assert np.isnan(actual[:2]).all() and (np.isnan(actual[2]) or actual[2] == 0)
    checks["independent_history_100_rows"] = True
    train = source.original("train")
    processor = Features("combined").fit(train)
    processor.frame(train).corr().to_csv(args.package / "results/train_feature_correlations.csv")
    forbidden = {"patient_id", "device_id", "risk_label", "split", "split_group_id"}
    checks["identifiers_and_labels_excluded"] = not bool(forbidden & set(processor.names))
    bundle = joblib.load(args.run / "selected_model.joblib")
    test = source.evaluation("test")
    scores0 = score_bundle(bundle, test)
    altered = {**test, "motion": test["motion"].copy()}
    altered["motion"][~test["mask"]] = 999999
    checks["invalid_placeholder_invariant"] = bool(np.allclose(scores0, score_bundle(bundle, altered), atol=1e-12))
    detector = MovementDetector(args.package / "models/selected_model.joblib", "alarm_05")
    sample = json.loads((args.package / "example_input.json").read_text())
    good = detector.predict(sample)
    insufficient = {**sample, "mask": [False] * 8 + [True] * 22}
    withheld = detector.predict(insufficient)
    checks["inference_valid"] = good["status"] == "scored" and np.isfinite(good["anomaly_score"])
    checks["inference_abstention"] = withheld["status"] == "insufficient_data" and withheld["anomaly_score"] is None and withheld["review_required"] is None
    bad = {**sample, "timestamps": sample["timestamps"].copy()}
    bad["timestamps"][1] = bad["timestamps"][0]
    try:
        detector.predict(bad)
        checks["inference_invalid_time"] = False
    except ValueError:
        checks["inference_invalid_time"] = True
    links = []
    for doc in args.package.rglob("*.md"):
        for match in re.finditer(r"\]\(([^)]+)\)", doc.read_text()):
            target = match.group(1)
            if not target.startswith(("https://", "http://", "#")):
                path = doc.parent / target.split("#")[0]
                links.append(path.exists())
    checks["local_document_links"] = all(links)
    checks["six_figures"] = len(list((args.package / "figures").glob("*.png"))) == 6
    assert all(checks.values()), checks
    report = dict(checks={k: bool(v) for k, v in checks.items()}, metrics_rows_independently_checked=counted,
                  history_rows_independently_checked=100, local_links_checked=len(links),
                  dependency_sha256={p.name: sha(p) for p in (args.repository / "KIM_YONGJOON/model/anomaly_detection/src").glob("*.py")},
                  package_model_sha256=sha(args.package / "models/selected_model.joblib"))
    write_json(args.package / "results/independent_verification.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
