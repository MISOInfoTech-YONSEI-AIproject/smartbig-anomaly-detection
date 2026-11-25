"""Step 1: Verify CSV v3 invariants, check loader shapes, and generate EDA report & chart."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import DEFAULT_CSV_PATH, TRACK_FEATURES
from src.data.model_input import (
    fit_scaler,
    load_patient_sequences,
    load_sequences,
    load_table,
)
from src.eval.diagnostics import plot_eda_overview
from src.utils import ensure_dir, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify dataset invariants and run EDA.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs")
    args = parser.parse_args()

    out_dir = ensure_dir(args.output_dir)
    fig_dir = ensure_dir(out_dir / "figures")

    print(f"[1/3] Loading & verifying Track A (core13): {args.csv_path}")
    table_a = load_table(args.csv_path, track="track_a_core13", mask_poor_negative_gateway=True)
    scaler_a = fit_scaler(
        table_a["values"],
        table_a["masks"],
        table_a["splits"],
        table_a["feature_names"],
        table_a["continuous_idx"],
    )
    split_shapes = {}
    for sp in ("train", "validation", "test"):
        pb = load_patient_sequences(table_a, scaler_a, split=sp, norm_mode="global")
        wb = load_sequences(pb, window_size=30, stride=30)
        split_shapes[sp] = {
            "patients": int(pb.X.shape[0]),
            "patient_seq_shape": list(pb.X.shape),
            "nonoverlap_window_shape": list(wb.X.shape),
        }
    print("  Track A shapes verified:", split_shapes)

    print("[2/3] Loading & auditing Track B (gw16 + reference metadata)...")
    table_b = load_table(args.csv_path, track="track_b_gw16", mask_poor_negative_gateway=True)
    meta_df: pd.DataFrame = table_b["meta_df"]
    masks_b: np.ndarray = table_b["masks"]
    values_b: np.ndarray = table_b["values"]
    feature_names_b = table_b["feature_names"]

    feature_missing_pct = {
        fname: round(float((1.0 - masks_b[:, j].mean()) * 100.0), 3)
        for j, fname in enumerate(feature_names_b)
    }

    posture_series = meta_df["posture_raw"].fillna("<MISSING>").astype(str)
    posture_counts = {str(k): int(v) for k, v in posture_series.value_counts().items()}

    # Patient-level baseline spread (for hybrid_instance justification)
    patient_ids = table_b["patient_ids"]
    p_df = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "motion_index": values_b[:, feature_names_b.index("motion_index")],
            "gateway_c05": values_b[:, feature_names_b.index("gateway_c05")],
            "gateway_c06": values_b[:, feature_names_b.index("gateway_c06")],
            "gateway_c08": values_b[:, feature_names_b.index("gateway_c08")],
        }
    )
    p_means = p_df.groupby("patient_id", sort=False).mean()
    patient_means_sample = {
        col: [round(float(v), 4) for v in p_means[col].dropna().tolist()]
        for col in ("motion_index", "gateway_c05", "gateway_c06", "gateway_c08")
    }
    patient_baseline_spread = {
        col: {
            "min": round(float(p_means[col].min()), 4),
            "p05": round(float(p_means[col].quantile(0.05)), 4),
            "median": round(float(p_means[col].median()), 4),
            "p95": round(float(p_means[col].quantile(0.95)), 4),
            "max": round(float(p_means[col].max()), 4),
        }
        for col in ("motion_index", "gateway_c05", "gateway_c06", "gateway_c08")
    }

    # Verify immobility_raw step changes within sequences
    immob_2d = meta_df["immobility_raw"].to_numpy(dtype=np.float64).reshape(-1, 180)
    diffs = np.diff(immob_2d, axis=1).ravel()
    immobility_step_summary = {
        "total_transitions": int(len(diffs)),
        "step_plus_60_pct": round(float((diffs == 60.0).mean() * 100.0), 3),
        "step_reset_or_zero_pct": round(float((diffs <= 0.0).mean() * 100.0), 3),
        "step_other_pct": round(float(((diffs > 0.0) & (diffs != 60.0)).mean() * 100.0), 3),
    }

    label_summary = {
        "risk_label_counts": {
            str(k): int(v) for k, v in meta_df["risk_label"].value_counts(dropna=False).items()
        },
        "label_mask_counts": {
            str(k): int(v) for k, v in meta_df["label_mask"].value_counts(dropna=False).items()
        },
        "candidate_exit_label_counts": {
            str(k): int(v)
            for k, v in meta_df["candidate_exit_label"].value_counts(dropna=False).items()
        },
    }

    eda_summary = {
        "csv_path": str(args.csv_path),
        "n_rows": table_b["n_rows"],
        "n_patients": table_b["n_patients"],
        "poor_negative_gateway_masked_cells": int(table_b["poor_negative_masked_count"]),
        "split_shapes_core13": split_shapes,
        "feature_missing_pct": feature_missing_pct,
        "posture_raw_counts": posture_counts,
        "patient_baseline_spread": patient_baseline_spread,
        "patient_means_sample": patient_means_sample,
        "immobility_step_summary": immobility_step_summary,
        "label_summary": label_summary,
        "track_features": TRACK_FEATURES,
    }

    json_path = save_json(
        {k: v for k, v in eda_summary.items() if k != "patient_means_sample"},
        out_dir / "eda_summary.json",
    )
    fig_path = plot_eda_overview(eda_summary, fig_dir / "01_eda_missingness_and_distributions.png")

    print("[3/3] EDA verification complete!")
    print(f"  - Poor negative gateway masked cells: {eda_summary['poor_negative_gateway_masked_cells']}")
    print(f"  - Immobility +60s rate: {immobility_step_summary['step_plus_60_pct']}%")
    print(f"  - Saved JSON: {json_path}")
    print(f"  - Saved Figure: {fig_path}")


if __name__ == "__main__":
    main()
