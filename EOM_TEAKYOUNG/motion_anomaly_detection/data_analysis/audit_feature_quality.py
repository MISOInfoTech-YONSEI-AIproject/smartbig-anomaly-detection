"""Audit raw feature masks and saved model arrays; preserve all source data."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import platform
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "data"
FEATURES = ["motion_index", "motion_ma3", "motion_residual_ma3", "motion_delta1",
            "immobility_raw", "presence", "exit_flag", "posture_supine",
            "posture_left_lateral", "posture_right_lateral", "posture_prone",
            "posture_sitting", "posture_standing"]
CONTINUOUS = FEATURES[:5]
SPLITS = ["train", "validation", "test"]


def profile(d, scope, split):
    rows = []
    for feature in FEATURES:
        x = pd.to_numeric(d[feature], errors="coerce")
        mask = d[feature + "_mask"]
        finite = np.isfinite(x)
        valid = mask.eq(1) & finite
        v = x[valid]
        row = {"scope": scope, "split": split, "feature": feature, "rows": len(d),
               "valid_count": int(valid.sum()), "invalid_count": int((~valid).sum()),
               "invalid_fraction": float((~valid).mean()),
               "mask_not_binary_count": int((~mask.isin([0, 1])).sum()),
               "mask_1_nonfinite_count": int((mask.eq(1) & ~finite).sum()),
               "mask_0_finite_count": int((mask.eq(0) & finite).sum()),
               "valid_zero_count": int((valid & x.eq(0)).sum()),
               "mean": float(v.mean()) if len(v) else None,
               "std_population": float(v.std(ddof=0)) if len(v) else None,
               "min": float(v.min()) if len(v) else None,
               "p25": float(v.quantile(.25)) if len(v) else None,
               "median": float(v.median()) if len(v) else None,
               "p75": float(v.quantile(.75)) if len(v) else None,
               "max": float(v.max()) if len(v) else None,
               "unique_valid_values": int(v.nunique()),
               "binary_value_violations": int((~v.isin([0, 1])).sum()) if feature not in CONTINUOUS else 0}
        if feature in ["motion_index", "motion_ma3"]:
            row["numerical_range_violations"] = int(((v < 0) | (v > 1)).sum())
        elif feature in ["motion_residual_ma3", "motion_delta1"]:
            row["numerical_range_violations"] = int(((v < -1) | (v > 1)).sum())
        elif feature == "immobility_raw":
            row["numerical_range_violations"] = int((v < 0).sum())
        else:
            row["numerical_range_violations"] = row["binary_value_violations"]
        rows.append(row)
    return rows


def conflict_source(feature):
    if feature.startswith("posture_"):
        return "motion_conflict_posture_raw"
    if feature in FEATURES[:4]:
        return "motion_conflict_motion_index"
    return "motion_conflict_" + feature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=SOURCE / "patient_model_dataset.csv")
    parser.add_argument("--source-zip", type=Path, default=SOURCE / "smartbig-anomaly-detection-main.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "feature_quality_audit")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    header = pd.read_csv(args.csv, nrows=0).columns
    cols = ["row_id", "split", "patient_id", "sequence_id", "timestamp", "posture_raw",
            *FEATURES, *(f + "_mask" for f in FEATURES),
            *(c for c in header if c.startswith("motion_conflict"))]
    d = pd.read_csv(args.csv, usecols=cols, dtype={"row_id": "string", "posture_raw": "string"})
    if d.row_id.duplicated().any():
        raise ValueError("CSV row IDs must be unique before matching saved arrays")
    indexed = d.set_index("row_id", drop=False)
    profiles, array_checks, window_rows, scaler_checks = [], [], [], []
    selected = {}
    archive_hashes = {}
    with zipfile.ZipFile(args.source_zip) as archive:
        roots = [n[:-len("array_config.json")] for n in archive.namelist()
                 if n.endswith("KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/array_config.json")]
        if len(roots) != 1:
            raise ValueError("Expected exactly one matching preprocessing array directory")
        root = roots[0]
        params = pd.read_csv(io.BytesIO(archive.read(root + "normalization_parameters.csv")))
        param_names = params.iloc[:, 0].tolist()
        if param_names != FEATURES:
            raise ValueError("Unexpected normalization feature order")
        for split in SPLITS:
            raw = archive.read(root + split + "_arrays.npz")
            archive_hashes[split] = hashlib.sha256(raw).hexdigest()
            with np.load(io.BytesIO(raw), allow_pickle=False) as a:
                if a["feature_names"].astype(str).tolist() != FEATURES:
                    raise ValueError("Unexpected saved array feature order")
                ids = a["row_ids"].astype(str).ravel()
                sub = indexed.loc[ids].copy()
                if not sub.split.eq(split).all() or len(np.unique(ids)) != len(ids):
                    raise ValueError("Saved row IDs have split mismatch or duplicates")
                selected[split] = sub
                x = a["X"].reshape(-1, len(FEATURES))
                masks = a["feature_mask"].reshape(-1, len(FEATURES))
                for j, feature in enumerate(FEATURES):
                    original = sub[feature].to_numpy(dtype=float)
                    expected_mask = sub[feature + "_mask"].eq(1).to_numpy() & np.isfinite(original)
                    mask = masks[:, j]
                    center, divisor = float(params.iloc[j, 3]), float(params.iloc[j, 4])
                    expected = (original - center) / divisor
                    error = np.abs(x[mask, j].astype(float) - expected[mask])
                    array_checks.append({"split": split, "feature": feature,
                                         "selected_rows": len(sub),
                                         "csv_array_mask_mismatches": int((mask != expected_mask).sum()),
                                         "saved_nonfinite_values": int((~np.isfinite(x[:, j])).sum()),
                                         "invalid_nonzero_fill": int((x[~mask, j] != 0).sum()),
                                         "valid_zero_count": int((x[mask, j] == 0).sum()),
                                         "value_mismatches_above_1e_5": int((error > 1e-5).sum()),
                                         "max_normalized_value_error": float(error.max()) if len(error) else None})
                    wm = a["feature_mask"][:, :, j]
                    window_rows.append({"split": split, "feature": feature, "windows": len(wm),
                                        "all_30_observed_windows": int(wm.all(axis=1).sum()),
                                        "zero_observed_windows": int((~wm.any(axis=1)).sum()),
                                        "minimum_observed_per_window": int(wm.sum(axis=1).min()),
                                        "median_observed_per_window": float(np.median(wm.sum(axis=1)))})
                    if split == "train":
                        v = original[expected_mask]
                        mean, std = float(v.mean()), float(v.std(ddof=0))
                        scaler_checks.append({"feature": feature,
                                              "recorded_train_valid_count": int(params.iloc[j, 2]),
                                              "actual_train_valid_count": int(len(v)),
                                              "train_valid_count_matches": int(params.iloc[j, 2]) == len(v),
                                              "recorded_center": center, "recorded_divisor": divisor,
                                              "expected_center": mean if feature in CONTINUOUS else 0.,
                                              "expected_divisor": (std if std else 1.) if feature in CONTINUOUS else 1.,
                                              "std_matches": bool(np.isclose(float(params.iloc[j, 5]), std, atol=1e-9))})
    for scope, frames in [("all_csv_rows", {s: d[d.split.eq(s)] for s in SPLITS}),
                          ("selected_model_rows", selected)]:
        combined = pd.concat(list(frames.values()), ignore_index=True)
        profiles.extend(profile(combined, scope, "all"))
        for split, sub in frames.items():
            profiles.extend(profile(sub, scope, split))
    profile_df = pd.DataFrame(profiles)
    conflict_rows = []
    for scope, sub in [("all_csv_rows", d), ("selected_model_rows", pd.concat(selected.values()))]:
        for feature in FEATURES:
            conflict = sub[conflict_source(feature)].eq(1)
            valid = sub[feature + "_mask"].eq(1) & np.isfinite(sub[feature])
            other_conflict = sub.motion_conflict.eq(1) & ~conflict
            conflict_rows.append({"scope": scope, "feature": feature,
                                  "related_conflict_rows": int(conflict.sum()),
                                  "related_conflict_fraction": float(conflict.mean()),
                                  "related_conflict_with_valid_mask": int((conflict & valid).sum()),
                                  "other_field_conflict_valid_rows": int((other_conflict & valid).sum())})
    conflict_df = pd.DataFrame(conflict_rows)
    posture_masks = d[[f + "_mask" for f in FEATURES[7:]]].to_numpy()
    posture_values = d[FEATURES[7:]].to_numpy(dtype=float)
    posture_valid = (posture_masks == 1).all(axis=1)
    posture_checks = {
        "rows_with_different_posture_masks": int((posture_masks != posture_masks[:, :1]).any(axis=1).sum()),
        "valid_posture_rows_not_exactly_one_category": int((posture_values[posture_valid].sum(axis=1) != 1).sum()),
        "invalid_posture_raw_missing_rows": int((~posture_valid & d.posture_raw.isna()).sum()),
        "invalid_posture_nonmissing_rows": int((~posture_valid & d.posture_raw.notna()).sum())}
    invalid_posture = d.loc[~posture_valid, "posture_raw"].fillna("[missing]")
    invalid_posture.value_counts().rename_axis("raw_posture_value").reset_index(name="rows").to_csv(
        args.output / "invalid_posture_categories.csv", index=False, encoding="utf-8-sig")

    shifts = []
    for scope in profile_df.scope.unique():
        block = profile_df[profile_df.scope.eq(scope)].set_index(["split", "feature"])
        for feature in FEATURES:
            tr = block.loc[("train", feature)]
            for split in ["validation", "test"]:
                other = block.loc[(split, feature)]
                shifts.append({"scope": scope, "feature": feature, "comparison": split + "_minus_train",
                               "invalid_fraction_difference_pp": 100*(other.invalid_fraction - tr.invalid_fraction),
                               "mean_difference": other["mean"] - tr["mean"],
                               "median_difference": other["median"] - tr["median"],
                               "mean_difference_in_train_std": (other["mean"]-tr["mean"])/tr.std_population if tr.std_population else None})
    checks = pd.DataFrame(array_checks)
    scaling = pd.DataFrame(scaler_checks)
    scaling["center_matches"] = np.isclose(scaling.recorded_center, scaling.expected_center, atol=1e-9)
    scaling["divisor_matches"] = np.isclose(scaling.recorded_divisor, scaling.expected_divisor, atol=1e-9)
    tables = {"feature_profile": profile_df, "conflict_mask_checks": conflict_df,
              "array_alignment_checks": checks, "normalization_checks": scaling,
              "window_observation_summary": pd.DataFrame(window_rows), "split_differences": pd.DataFrame(shifts)}
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    status = {"mask_not_binary": int(profile_df.mask_not_binary_count.sum()),
              "mask_1_nonfinite": int(profile_df.mask_1_nonfinite_count.sum()),
              "binary_value_violations": int(profile_df.binary_value_violations.sum()),
              "numerical_range_violations": int(profile_df.numerical_range_violations.sum()),
              "related_conflict_with_valid_mask": int(conflict_df.related_conflict_with_valid_mask.sum()),
              **{c: int(checks[c].sum()) for c in ["csv_array_mask_mismatches", "saved_nonfinite_values", "invalid_nonzero_fill", "value_mismatches_above_1e_5"]},
              "normalization_feature_failures": int((~scaling[["train_valid_count_matches", "std_matches", "center_matches", "divisor_matches"]].all(axis=1)).sum()),
              **posture_checks}
    fatal_keys = [k for k in status if k not in ["invalid_posture_raw_missing_rows", "invalid_posture_nonmissing_rows"]]
    report = {"source_csv": args.csv.name, "csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
              "source_zip": args.source_zip.name,
              "zip_sha256": hashlib.sha256(args.source_zip.read_bytes()).hexdigest(),
              "array_sha256": archive_hashes, "features": FEATURES,
              "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
              "scope": "All splits: descriptive quality audit only; no model fitting or selection based on Test",
              "all_csv_rows": len(d), "selected_rows_by_split": {s: len(g) for s, g in selected.items()},
              "checks": status, "all_structural_checks_passed": all(status[k] == 0 for k in fatal_keys),
              "count_note": "Some check counts cover overlapping scopes and splits; nonzero counts are diagnostics, not unique records.",
              "raw_posture_missingness_note": "Raw source category absence is distinct from mask invalidity; source-side category processing may remove conflict values.",
              "maximum_normalized_alignment_error": float(checks.max_normalized_value_error.max())}
    (args.output / "feature_quality_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    make_figures(args.output, profile_df, selected)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def make_figures(output, profiles, selected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = profiles[profiles.scope.eq("selected_model_rows") & profiles.split.isin(SPLITS)]
    fig, ax = plt.subplots(figsize=(11, 7))
    positions = np.arange(len(FEATURES))
    for j, split in enumerate(SPLITS):
        p = rates[rates.split.eq(split)].set_index("feature").loc[FEATURES]
        ax.barh(positions + (j-1)*.25, p.invalid_fraction*100, height=.25, label=split)
    ax.set_yticks(positions, FEATURES); ax.invert_yaxis(); ax.legend()
    ax.set_xlabel("Invalid observations (% of selected rows per split)")
    ax.set_title("Selected model rows: feature masks and finite values")
    fig.tight_layout(); fig.savefig(output / "feature_missingness.png", dpi=170); plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feature in zip(axes.ravel(), CONTINUOUS):
        values = [g.loc[g[feature+"_mask"].eq(1) & np.isfinite(g[feature]), feature].to_numpy() for g in selected.values()]
        ax.boxplot(values, tick_labels=SPLITS, showfliers=False)
        ax.set_title(feature); ax.set_ylabel("CSV value (before normalization)")
    axes.ravel()[-1].axis("off")
    axes.ravel()[-1].text(0, .8, "Valid selected rows only\nOutliers hidden in this plot\nFull observed ranges in feature_profile.csv\nBox: Q1-Q3, line: median\nWhiskers: within 1.5 x IQR", va="top")
    fig.suptitle("Descriptive split comparison; no Test-based model selection")
    fig.tight_layout(); fig.savefig(output / "continuous_distributions.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 6))
    binary = FEATURES[5:]
    positions = np.arange(len(binary))
    for j, split in enumerate(SPLITS):
        p = rates[rates.split.eq(split)].set_index("feature").loc[binary]
        ax.barh(positions + (j-1)*.25, p["mean"]*100, height=.25, label=split)
    ax.set_yticks(positions, binary); ax.invert_yaxis(); ax.legend()
    ax.set_xlabel("Value 1 among valid observations (%)")
    ax.set_title("Selected rows: binary value distributions, excluding invalid observations")
    fig.tight_layout(); fig.savefig(output / "binary_distributions.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
