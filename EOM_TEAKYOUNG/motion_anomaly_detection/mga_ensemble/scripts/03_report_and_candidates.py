"""Step 3: Compare results, audit reference-signal enrichment, plot charts, and export review sheet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import DEFAULT_CSV_PATH, TRACK_FEATURES
from src.data.model_input import load_table
from src.eval.diagnostics import (
    compute_reference_enrichment,
    extract_clinical_review_candidates,
    plot_model_comparison,
    plot_reference_enrichment,
    plot_top_anomaly_timelines,
)
from src.eval.metrics import rank_aggregate
from src.utils import ensure_dir


def _load_config_scores(
    score_dir: Path, track: str, norm_mode: str, models: list[str]
):
    scores_dict: Dict[str, np.ndarray] = {}
    channel_z_dict: Dict[str, Optional[np.ndarray]] = {}

    for m in models:
        npz_path = score_dir / f"{track}__{norm_mode}__{m}.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path, allow_pickle=False)
        scores_dict[m] = data["scores"]
        has_attr = bool(data["has_channel_attribution"][0])
        channel_z_dict[m] = data["channel_z"] if has_attr and data["channel_z"].size > 0 else None

    return scores_dict, channel_z_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison plots and clinical review sheet.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--top_k", type=int, default=50)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    score_dir = out_dir / "scores"
    fig_dir = ensure_dir(out_dir / "figures")

    summary_df = pd.read_csv(out_dir / "experiment_summary.csv")
    ens_df = pd.read_csv(out_dir / "ensemble_summary.csv")

    print("[1/4] Generating model comparison plot...")
    plot_model_comparison(summary_df, fig_dir / "02_model_comparison.png")

    # Select best norm_mode per track using ensemble combined_vus_pr (or summary mean)
    best_cfg_by_track: Dict[str, str] = {}
    for tr in summary_df["track"].unique():
        sub_e = ens_df[ens_df["track"] == tr]
        if len(sub_e) > 0:
            best_row = sub_e.sort_values("combined_vus_pr", ascending=False).iloc[0]
            best_cfg_by_track[tr] = str(best_row["norm_mode"])

    # Load validation metadata once (using track_b_gw16 so gateway columns are also available)
    print("[2/4] Loading validation metadata for reference enrichment & candidate extraction...")
    table_ref = load_table(
        args.csv_path, track="track_b_gw16", mask_poor_negative_gateway=True, verify_invariants=False
    )
    val_idx = np.flatnonzero(table_ref["splits"] == "validation")
    val_meta_df = table_ref["meta_df"].iloc[val_idx].reset_index(drop=True)
    n_val_p = len(val_idx) // 180
    val_timestamps = table_ref["timestamps"][val_idx].reshape(n_val_p, 180)
    val_patient_ids = table_ref["patient_ids"][val_idx].reshape(n_val_p, 180)[:, 0].astype(str)
    val_mask_b = table_ref["masks"][val_idx].reshape(n_val_p, 180, -1)

    models = list(summary_df["model"].unique())
    enrichment_frames = []
    best_track_outputs = {}

    for tr, nm in best_cfg_by_track.items():
        scores_dict, channel_z_dict = _load_config_scores(
            score_dir, tr, nm, models
        )
        patient_ids = val_patient_ids
        feature_names = list(TRACK_FEATURES[tr])
        consensus, ranks_dict, _, _ = rank_aggregate(scores_dict)
        mask_for_tr = val_mask_b[:, :, :13] if tr == "track_a_core13" else val_mask_b

        enr = compute_reference_enrichment(
            val_meta_df=val_meta_df,
            scores_flat=consensus.ravel(),
            mask_3d=mask_for_tr,
            top_pct=0.05,
            label_prefix=f"{tr} ({nm})",
        )
        enrichment_frames.append(enr)

        short_tag = "track_a" if tr == "track_a_core13" else "track_b"
        plot_top_anomaly_timelines(
            val_meta_df=val_meta_df,
            consensus_scores=consensus,
            per_model_ranks=ranks_dict,
            mask_3d=mask_for_tr,
            patient_ids=patient_ids,
            out_path=fig_dir / f"03_top_anomaly_timelines_{short_tag}.png",
            title_suffix=f"[{tr} | {nm}]",
            n_patients=4,
        )

        best_track_outputs[tr] = {
            "norm_mode": nm,
            "consensus": consensus,
            "ranks_dict": ranks_dict,
            "channel_z_dict": channel_z_dict,
            "patient_ids": patient_ids,
            "feature_names": feature_names,
        }

    print("[3/4] Saving reference enrichment audit & plot...")
    enrichment_df = pd.concat(enrichment_frames, ignore_index=True)
    enrichment_df.to_csv(out_dir / "reference_enrichment.csv", index=False, encoding="utf-8-sig")
    plot_reference_enrichment(enrichment_df, fig_dir / "04_reference_enrichment.png")

    print("[4/4] Extracting clinical review candidate episodes...")
    # Pick overall best track by ensemble combined_vus_pr as primary candidate sheet
    best_overall = ens_df.sort_values("combined_vus_pr", ascending=False).iloc[0]
    primary_track = str(best_overall["track"])
    for tr, bundle in best_track_outputs.items():
        cand_df = extract_clinical_review_candidates(
            val_meta_df=val_meta_df,
            consensus_scores=bundle["consensus"],
            per_model_ranks=bundle["ranks_dict"],
            channel_z_dict=bundle["channel_z_dict"],
            feature_names=bundle["feature_names"],
            patient_ids=bundle["patient_ids"],
            timestamps=val_timestamps,
            top_k=args.top_k,
            nms_radius=5,
            max_per_patient=2,
        )
        if tr == primary_track:
            cand_df.to_csv(
                out_dir / "clinical_review_candidates.csv", index=False, encoding="utf-8-sig"
            )
        cand_df.to_csv(
            out_dir / f"clinical_review_candidates_{tr}.csv", index=False, encoding="utf-8-sig"
        )

    print("Reporting complete!")
    print(f"  Primary candidate track: {primary_track} ({best_cfg_by_track[primary_track]})")
    print(f"  Outputs written under: {out_dir}")


if __name__ == "__main__":
    main()
