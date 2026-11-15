import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import Sources
from features import FeatureProcessor, longest_run, quality_gate


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 10 or np.std(x[ok]) < 1e-10 or np.std(y[ok]) < 1e-10:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def run(repository, output):
    source = Sources(repository)
    d = source.df.sort_values(["patient_id", "timestamp"])
    checks = []
    def check(name, condition, detail):
        checks.append(dict(check=name, passed=bool(condition), detail=detail))
        if not condition:
            raise AssertionError(f"{name}: {detail}")
    check("unique_patient_timestamp", not d.duplicated(["patient_id", "timestamp"]).any(), len(d))
    diffs = d.groupby("patient_id").timestamp.diff().dt.total_seconds().dropna()
    check("one_minute_spacing", diffs.eq(60).all(), diffs.value_counts().to_dict())
    sizes = d.groupby("patient_id").size()
    check("180_observations_each", sizes.eq(180).all(), sizes.value_counts().to_dict())
    for key in ["patient_id", "device_id", "split_group_id"]:
        n = d.dropna(subset=[key]).groupby(key).split.nunique()
        check(f"split_disjoint_{key}", n.le(1).all(), int((n > 1).sum()))
    counts, arrays, colsummary = [], {}, []
    motion_parameter = next(p for p in source.params["parameters"] if p["feature"] == "motion_index")
    for split in ["train", "validation", "test"]:
        b = source.original(split)
        arrays[split] = b
        check(f"{split}_quality_gate", quality_gate(b["motion"], b["mask"]).all(), len(b["motion"]))
        check(f"{split}_no_row_repeat", np.unique(b["row_ids"]).size == b["row_ids"].size, b["row_ids"].size)
        rows = source.rows(b["row_ids"])
        t = rows.timestamp.astype("int64").to_numpy().reshape(-1, 30)
        check(f"{split}_window_spacing", np.all(np.diff(t, axis=1) == 60_000_000_000), t.shape[0])
        check(f"{split}_raw_array_consistency", np.allclose(
            b["legacy"][:, :, 0][b["mask"]],
            ((b["motion"]-motion_parameter["center"])/motion_parameter["scale"])[b["mask"]], atol=2e-6), "motion only")
        counts.append(dict(split=split, patients=int(d[d.split == split].patient_id.nunique()),
                           groups=int(d[d.split == split].split_group_id.nunique()),
                           rows=int((d.split == split).sum()), windows=len(b["motion"])))
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        overlap = np.intersect1d(arrays[a]["row_ids"], arrays[b]["row_ids"])
        check(f"{a}_{b}_rows_disjoint", len(overlap) == 0, len(overlap))
    for col in ["motion_index", "motion_ma3", "motion_residual_ma3", "motion_delta1", "immobility_raw",
                "presence", "exit_flag", "posture_supine", "gateway_c05", "gateway_c06", "gateway_c08"]:
        mask = d[f"{col}_mask"].eq(1) & np.isfinite(d[col])
        val = d.loc[mask, col]
        row = dict(feature=col, valid_count=int(mask.sum()), invalid_fraction=float(1-mask.mean()),
                   minimum=float(val.min()), maximum=float(val.max()), unique=int(val.nunique()))
        row.update({f"q{q}":float(val.quantile(q/100)) for q in [10, 50, 90]})
        colsummary.append(row)
    train = arrays["train"]
    processor = FeatureProcessor("quality").fit(train)
    frame = processor.frame(train)
    frame.corr(method="spearman").to_csv(output / "feature_correlations.csv", index=True)
    frame.describe().T.to_csv(output / "feature_distribution.csv", index=True)
    frame.to_csv(output / "train_feature_values_private.csv", index=False)
    temporal, rng = [], np.random.default_rng(717)
    for patient, g in d[d.split == "train"].groupby("patient_id", sort=True):
        x = g.motion_index.to_numpy(float)
        x[g.motion_index_mask.to_numpy() != 1] = np.nan
        sh = x.copy()
        sh[np.isfinite(sh)] = rng.permutation(sh[np.isfinite(sh)])
        temporal.append(dict(patient_id=patient, lag1=corr(x[:-1], x[1:]), lag5=corr(x[:-5], x[5:]),
                             lag10=corr(x[:-10], x[10:]), shuffled_lag1=corr(sh[:-1], sh[1:])))
    time_frame = pd.DataFrame(temporal)
    time_frame.to_csv(output / "temporal_dependence_private.csv", index=False)
    time_frame.drop(columns="patient_id").describe().T.to_csv(output / "temporal_dependence_summary.csv")
    pd.DataFrame(counts).to_csv(output / "split_summary.csv", index=False)
    pd.DataFrame(colsummary).to_csv(output / "channel_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "data_checks.csv", index=False)
    jsondata = dict(rows=len(d), columns=len(d.columns), patients=int(d.patient_id.nunique()),
                    groups=int(d.split_group_id.nunique()), selected_windows=sum(c["windows"] for c in counts),
                    total_candidate_windows=6000, all_rows_risk_unknown=bool(d.risk_label.eq(-1).all()),
                    motion_value_range=[float(d.motion_index.min()),float(d.motion_index.max())],
                    train_lag1_median=float(time_frame.lag1.median()),
                    train_shuffled_lag1_median=float(time_frame.shuffled_lag1.median()),
                    measurement_elapsed_minutes_per_patient=179,
                    source_manifest=source.manifest(), assertions_passed=len(checks))
    (output / "data_audit.json").write_text(json.dumps(jsondata, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in jsondata.items() if k != "source_manifest"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.repository, args.output)
