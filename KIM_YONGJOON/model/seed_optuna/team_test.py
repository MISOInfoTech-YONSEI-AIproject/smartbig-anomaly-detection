"""Freeze thresholds on validation, then compare the saved models on the shared test."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
ROOT = MODEL.parents[1]
OUT = HERE / "results"
RELEASE = MODEL / "final_model"
FINAL = RELEASE / "final_lof.joblib"
TEAM_RESULTS = RELEASE / "evaluation"
sys.path.insert(0, str(MODEL / "lof_refinement/src"))
from refinement_core import Detector, policies, evaluation
from core import Dataset


def calibrate(previous):
    summary = json.loads((OUT / "summary.json").read_text())
    if not summary["promotion"]:
        raise ValueError("Validation did not support promoting the candidate")
    fit = joblib.load(OUT / "candidate.joblib")
    chosen = json.loads((OUT / "frozen.json").read_text())
    config = dict(
        group="full", context="mean60", neighbors=chosen["k"], metric=chosen["metric"]
    )
    model = Detector(config)
    model.processor, model.model = fit["processor"], fit["model"]
    assert (
        model.model.n_neighbors == config["neighbors"]
        and model.model.metric == config["metric"]
    )
    source = Dataset(ROOT)
    val = source.evaluation("validation")
    original = source.original("validation")
    cutoffs = {
        name: policies(
            val["meta"], val["y"], detector.score(val), detector.score(original)
        )
        for name, detector in [("previous", previous["model"]), ("candidate", model)]
    }
    for name, value in previous["thresholds"].items():
        np.testing.assert_allclose(cutoffs["previous"][name], value, atol=1e-12, rtol=0)
    (TEAM_RESULTS / "team_thresholds.json").write_text(json.dumps(cutoffs, indent=2) + "\n")
    FINAL.parent.mkdir(exist_ok=True)
    joblib.dump(
        dict(
            model=model,
            configuration=config,
            thresholds=cutoffs["candidate"],
            features=model.processor.names,
            augmentation=chosen["augmentation"],
            clinical_risk_evaluated=False,
            score_at_window_end=True,
        ),
        FINAL,
        compress=3,
    )


def shared_data():
    folder = ROOT / "shared_test_dataset"
    for name, expected in {
        "test_evaluation.npz": "6a15f9a3c5b4528d46de299c09dbca62ff6ac3d622c68ecc92da9399773856f3",
        "test_metadata.csv": "212d7aab08cf9e03aefe91f37218b6f51240282d30afb0273a88eeddd36448f7",
    }.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Shared test data changed: {name}")
    meta = pd.read_csv(folder / "test_metadata.csv", float_precision="round_trip")
    with np.load(folder / "test_evaluation.npz", allow_pickle=False) as z:
        assert np.array_equal(meta.sample_id, z["sample_ids"]) and np.array_equal(
            meta.experiment_label, z["y_experiment"]
        )
        batch = dict(
            motion=z["X_raw"][:, :, 0].astype(float),
            mask=z["feature_mask"][:, :, 0],
            past=meta[["past60_mean", "past60_std", "past60_count"]].to_numpy(),
        )
    return meta, batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Use the published weights and thresholds, without refitting",
    )
    args = parser.parse_args()
    previous = joblib.load(MODEL / "lof_refinement/models/selected_model.joblib")
    if not args.verify_only:
        calibrate(previous)
    final = joblib.load(FINAL)
    meta, batch = shared_data()
    frames = []
    for name, bundle in [("previous", previous), ("candidate", final)]:
        scores = bundle["model"].score(batch)
        frames.append(
            evaluation(
                meta, meta.experiment_label.to_numpy(), scores, bundle["thresholds"]
            ).assign(model=name)
        )
    table = pd.concat(frames, ignore_index=True)
    reference = pd.read_csv(MODEL / "lof_refinement/results/test_metrics.csv").query(
        'configuration=="full_mean60_k75_manhattan"'
    )
    old = table.query('model=="previous"').drop(columns="model").reset_index(drop=True)
    pd.testing.assert_frame_equal(
        old, reference[old.columns].reset_index(drop=True), rtol=0, atol=1e-12
    )
    if args.verify_only:
        pd.testing.assert_frame_equal(
            table,
            pd.read_csv(TEAM_RESULTS / "team_test.csv", float_precision="round_trip"),
            rtol=0,
            atol=1e-12,
        )
    else:
        table.to_csv(TEAM_RESULTS / "team_test.csv", index=False)
    print(
        table.query('type=="primary"')[
            ["model", "policy", "precision", "recall", "f1", "tp", "fp", "fn"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
