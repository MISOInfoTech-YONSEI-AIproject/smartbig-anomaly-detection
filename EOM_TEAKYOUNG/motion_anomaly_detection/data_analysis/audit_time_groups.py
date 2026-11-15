"""Summarize observation structure without exporting patient/device identifiers."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_CSV = ROOT.parent / "data" / "patient_model_dataset.csv"


def distribution(values):
    s = pd.Series(values).dropna()
    if s.empty:
        return {"count": 0}
    return {"count": int(len(s)), "min": float(s.min()),
            "median": float(s.median()), "max": float(s.max()),
            "mean": float(s.mean())}


def interval_counts(delta):
    return {str(float(k)): int(v) for k, v in delta.dropna().value_counts().sort_index().items()}


def summarize(d, columns):
    valid = d.dropna(subset=[*columns, "_time"])
    ordered = valid.sort_values([*columns, "_time", "_source_order"])
    grouped = ordered.groupby(columns, sort=False, observed=True)
    sizes = grouped.size()
    times = grouped["_time"]
    spans = (times.max() - times.min()).dt.total_seconds() / 60
    delta = times.diff().dt.total_seconds()
    raw_delta = valid.groupby(columns, sort=False, observed=True)["_time"].diff().dt.total_seconds()
    summary = {
        "group_columns": columns, "included_rows": int(len(valid)),
        "excluded_rows": int(len(d) - len(valid)), "groups": int(len(sizes)),
        "observations_per_group": distribution(sizes), "span_minutes": distribution(spans),
        "sorted_adjacent_pairs": int(delta.notna().sum()),
        "sorted_interval_seconds_counts": interval_counts(delta),
        "source_order_negative_steps": int(raw_delta.lt(0).sum()),
        "duplicate_key_timestamp_extra_rows": int(valid.duplicated([*columns, "_time"]).sum()),
        "non_60_second_adjacent_pairs": int((delta.notna() & delta.ne(60)).sum()),
    }
    return summary, sizes, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output", type=Path, default=ROOT / "time_group_audit")
    args = parser.parse_args()
    columns = ["row_id", "patient_id", "device_id", "timestamp", "split",
               "split_group_id", "sequence_id", "sequence_start_reason"]
    d = pd.read_csv(args.csv, usecols=columns, dtype="string")
    for c in ["patient_id", "device_id", "sequence_id", "split_group_id"]:
        d[c] = d[c].str.strip().replace("", pd.NA)
    d["_source_order"] = np.arange(len(d))
    d["_time"] = pd.to_datetime(d.timestamp, errors="coerce", utc=True)
    args.output.mkdir(parents=True, exist_ok=True)
    specs = {"patient": ["patient_id"], "device": ["device_id"],
             "patient_device": ["patient_id", "device_id"],
             "source_sequence": ["patient_id", "split", "sequence_id"]}
    groups, sizes, spans = {}, {}, {}
    for name, keys in specs.items():
        groups[name], sizes[name], spans[name] = summarize(d, keys)
    known = d[d.device_id.notna()]
    device_patient_counts = known.groupby("device_id").patient_id.nunique()
    patient_device_counts = known.groupby("patient_id").device_id.nunique()
    missing_by_patient = d.groupby("patient_id").device_id.apply(lambda x: x.isna().sum())

    ordered = d.sort_values(["patient_id", "_time", "_source_order"])
    by_patient = ordered.groupby("patient_id", sort=False)
    previous_device = by_patient.device_id.shift()
    both_known = ordered.device_id.notna() & previous_device.notna()
    known_device_changes = both_known & ordered.device_id.ne(previous_device).fillna(False)
    delta = by_patient["_time"].diff().dt.total_seconds()
    boundary = (by_patient.cumcount().eq(0) | delta.ne(60)
                | ordered.split.ne(by_patient.split.shift()).fillna(True)
                | ordered.sequence_id.ne(by_patient.sequence_id.shift()).fillna(True))
    ordered["_audited_run"] = boundary.cumsum()
    run_sizes = ordered.groupby("_audited_run").size()
    seq_known_devices = known.groupby(["patient_id", "split", "sequence_id"]).device_id.nunique()
    seq_split_count = d.groupby("sequence_id").split.nunique()
    seq_patient_count = d.groupby("sequence_id").patient_id.nunique()
    simultaneous = known.groupby(["device_id", "_time"]).patient_id.nunique()
    device_order = known.sort_values(["device_id", "_time", "_source_order"])
    device_groups = device_order.groupby("device_id", sort=False)
    device_delta = device_groups["_time"].diff().dt.total_seconds()
    device_prior_patient = device_groups.patient_id.shift()
    device_gap = device_delta.notna() & device_delta.ne(60)
    same_patient = device_order.patient_id.eq(device_prior_patient).fillna(False)
    missing = ordered.device_id.isna()
    missing_start = missing & (~missing.shift(fill_value=False) | by_patient.cumcount().eq(0))
    missing_run_sizes = ordered.loc[missing].groupby(missing_start.cumsum()[missing]).size()
    leakage = {}
    for c in ["patient_id", "device_id", "split_group_id", "sequence_id"]:
        leakage[c] = int(d.dropna(subset=[c]).groupby(c).split.nunique().gt(1).sum())
    split_rows = []
    for split, g in d.groupby("split", sort=True):
        split_rows.append({"split": str(split), "rows": len(g),
                           "patients": g.patient_id.nunique(),
                           "known_devices": g.device_id.nunique(),
                           "sequences": g.sequence_id.nunique(),
                           "split_groups": g.split_group_id.nunique(),
                           "missing_device_rows": int(g.device_id.isna().sum()),
                           "missing_device_fraction": float(g.device_id.isna().mean())})

    result = {
        "source": {"csv_file": args.csv.name,
                   "sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest()},
        "environment": {"python": platform.python_version(), "pandas": pd.__version__},
        "scope": "Structural audit on all splits; no feature fitting, model training, or Test scoring",
        "rows": len(d), "unparseable_timestamps": int(d._time.isna().sum()),
        "missing_patient_rows": int(d.patient_id.isna().sum()),
        "missing_sequence_rows": int(d.sequence_id.isna().sum()),
        "duplicate_row_ids": int(d.row_id.duplicated().sum()),
        "time_range_kst": {"start": str(d._time.min().tz_convert("Asia/Seoul")),
                           "end": str(d._time.max().tz_convert("Asia/Seoul"))},
        "groups": groups,
        "device_missingness": {"rows": int(d.device_id.isna().sum()),
                               "fraction": float(d.device_id.isna().mean()),
                               "patients_with_any": int(missing_by_patient.gt(0).sum()),
                               "patients_with_all": int((missing_by_patient == d.groupby("patient_id").size()).sum()),
                               "consecutive_run_length_counts": {str(k): int(v) for k, v in missing_run_sizes.value_counts().sort_index().items()}},
        "device_relationships": {
            "known_devices_with_multiple_patients": int(device_patient_counts.gt(1).sum()),
            "max_patients_per_known_device": int(device_patient_counts.max()),
            "patients_with_multiple_known_devices": int(patient_device_counts.gt(1).sum()),
            "adjacent_known_device_changes_within_patient": int(known_device_changes.sum()),
            "sequences_with_multiple_known_devices": int(seq_known_devices.gt(1).sum()),
            "device_timestamp_groups_with_multiple_patients": int(simultaneous.gt(1).sum()),
            "global_device_non_60_pairs_same_patient": int((device_gap & same_patient).sum()),
            "global_device_non_60_pairs_different_patient": int((device_gap & ~same_patient).sum())},
        "source_sequence_consistency": {
            "sequence_ids_spanning_multiple_patients": int(seq_patient_count.gt(1).sum()),
            "sequence_ids_spanning_multiple_splits": int(seq_split_count.gt(1).sum()),
            "audited_continuous_runs": int(len(run_sizes)),
            "run_observation_counts": distribution(run_sizes),
            "boundary_rule": "patient/split/source sequence changes or adjacent interval != 60 seconds; missing device alone does not split",
            "start_reason_counts": {str(k): int(v) for k, v in d.sequence_start_reason.value_counts(dropna=False).items()}},
        "ids_spanning_multiple_splits": leakage, "split_summary": split_rows,
        "limitations": ["Missing device IDs cannot support device identity or overlap checks.",
                        "Global device intervals may bridge different patients and sessions; they are not per-patient sampling gaps.",
                        "Regular timestamps do not prove that sensor values are observed or temporally informative.",
                        "No patient/device identifiers or individual record timestamps are exported."]}
    (args.output / "time_group_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(split_rows).to_csv(args.output / "split_structure.csv", index=False, encoding="utf-8-sig")
    flat = []
    for name, summary in groups.items():
        flat.append({"grouping": name, "groups": summary["groups"],
                     "included_rows": summary["included_rows"],
                     "excluded_rows": summary["excluded_rows"],
                     "min_observations": summary["observations_per_group"]["min"],
                     "median_observations": summary["observations_per_group"]["median"],
                     "max_observations": summary["observations_per_group"]["max"],
                     "non_60_second_pairs": summary["non_60_second_adjacent_pairs"],
                     "duplicate_key_timestamp_extra_rows": summary["duplicate_key_timestamp_extra_rows"]})
        for kind, values in [("observation_count", sizes[name]), ("span_minutes", spans[name])]:
            counts = values.value_counts().sort_index().rename_axis(kind).reset_index(name="groups")
            counts.to_csv(args.output / f"{name}_{kind}_distribution.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(flat).to_csv(args.output / "group_structure.csv", index=False, encoding="utf-8-sig")
    interval_rows = [{"grouping": name, "interval_seconds": interval, "pairs": count}
                     for name, summary in groups.items()
                     for interval, count in summary["sorted_interval_seconds_counts"].items()]
    pd.DataFrame(interval_rows).to_csv(args.output / "interval_distribution.csv", index=False, encoding="utf-8-sig")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, name, title in [(axes[0, 0], "patient", "Observations per patient"),
                            (axes[0, 1], "device", "Observations per known device"),
                            (axes[1, 0], "source_sequence", "Observations per source segment")]:
        counts = sizes[name].value_counts().sort_index()
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_title(f"{title} (n={len(sizes[name]):,})")
        ax.set_xlabel("Observation count"); ax.set_ylabel("Groups")
        if len(counts) > 8:
            ax.tick_params(axis="x", rotation=90, labelsize=7)
    axes[1, 1].bar([r["split"] for r in split_rows], [100*r["missing_device_fraction"] for r in split_rows])
    axes[1, 1].set_title("Missing device ID by split")
    axes[1, 1].set_ylabel("Rows with missing device ID (%)")
    fig.suptitle("All splits | structural audit | missing device IDs excluded from device groups")
    fig.tight_layout()
    fig.savefig(args.output / "time_group_structure.png", dpi=170)
    plt.close(fig)
    print(json.dumps({k: result[k] for k in ["rows", "device_missingness", "device_relationships", "ids_spanning_multiple_splits", "split_summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
