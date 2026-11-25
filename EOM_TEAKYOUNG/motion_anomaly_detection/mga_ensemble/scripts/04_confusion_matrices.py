"""Step 4: Compute confusion matrices from saved checkpoints (no retraining required).

Evaluates all 4 (track, norm_mode) configs across all 4 models plus the consensus rank
ensemble on the Validation Synthetic Anomaly Benchmark (`combined`, 150 patients = 27,000
timesteps), keeping the `test` split strictly untouched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import DEFAULT_CSV_PATH, ExperimentConfig
from src.data.model_input import PatientBatch, fit_scaler, load_patient_sequences, load_table
from src.data.synthetic_anomalies import inject_validation_benchmark
from src.eval.diagnostics import plot_confusion_matrices
from src.eval.metrics import (
    compute_confusion_summary,
    compute_point_metrics,
    find_best_f1_threshold,
    rank_aggregate,
)
from src.models import (
    GRUDHybridAD,
    MaskedPCADetector,
    SAITSMaskedAD,
    SelfSupAnomalyDetector,
)
from src.utils import ensure_dir, get_device, set_seed


def _load_detector_from_checkpoint(
    model_name: str,
    train_batch: PatientBatch,
    cfg: ExperimentConfig,
    ckpt_path: Path,
    device: torch.device,
) -> Any:
    """Reconstruct a trained detector from saved checkpoint and fit its train scorer."""
    n_features = len(train_batch.feature_names)
    if model_name == "masked_pca":
        det = MaskedPCADetector(
            continuous_idx=train_batch.continuous_idx,
            binary_idx=train_batch.binary_idx,
            config=cfg.masked_pca,
        )
        det.fit(train_batch, val_batch=None, seed=cfg.seed)
        return det

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    state = torch.load(ckpt_path, map_location=device, weights_only=True)

    if model_name == "saits_ad":
        det = SAITSMaskedAD(
            n_features=n_features,
            continuous_idx=train_batch.continuous_idx,
            binary_idx=train_batch.binary_idx,
            device=device,
            config=cfg.saits,
            window_size=cfg.data.window_size,
            train_stride=cfg.data.train_stride,
            eval_stride=cfg.data.eval_stride,
        )
        det.model.load_state_dict(state)
        det.model.to(device)
        train_err = det._interleaved_errors(
            train_batch.X, train_batch.mask, stride=cfg.data.eval_stride
        )
        det.scorer.fit(train_err, train_batch.mask)
        return det

    if model_name == "grud_hybrid":
        from dataclasses import replace
        grud_cfg = replace(cfg.grud_hybrid)
        if not any(k.startswith("forecast5_head.") for k in state):
            grud_cfg.forecast5_weight = 0.0
            grud_cfg.forecast_weight = 0.6
            grud_cfg.recon_weight = 0.4
        det = GRUDHybridAD(
            n_features=n_features,
            continuous_idx=train_batch.continuous_idx,
            binary_idx=train_batch.binary_idx,
            device=device,
            config=grud_cfg,
        )
        emp_mean = np.zeros(n_features, dtype=np.float32)
        for j in range(n_features):
            obs_vals = train_batch.X[:, :, j][train_batch.mask[:, :, j] > 0.5]
            if len(obs_vals) > 0:
                emp_mean[j] = float(np.mean(obs_vals))
        det.model = det._build_net(emp_mean)
        det.model.load_state_dict(state)
        det.model.to(device)
        train_err, _ = det._compute_errors(
            train_batch.X, train_batch.mask, train_batch.deltas
        )
        det.scorer.fit(train_err, train_batch.mask)
        return det

    if model_name == "selfsup_ad":
        det = SelfSupAnomalyDetector(
            n_features=n_features,
            continuous_idx=train_batch.continuous_idx,
            binary_idx=train_batch.binary_idx,
            device=device,
            config=cfg.selfsup,
            window_size=cfg.data.window_size,
            train_stride=cfg.data.train_stride,
            eval_stride=cfg.data.eval_stride,
        )
        det.model.load_state_dict(state)
        det.model.to(device)
        return det

    raise ValueError(f"Unknown model_name: {model_name}")


def _score(det: Any, model_name: str, X: np.ndarray, mask: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    if model_name in {"masked_pca", "saits_ad"}:
        scores, _ = det.score_sequences(X, mask)
        return scores
    if model_name == "grud_hybrid":
        scores, _ = det.score_sequences(X, mask, deltas)
        return scores
    if model_name == "selfsup_ad":
        return det.score_sequences(X, mask)
    raise ValueError(f"Unknown model_name: {model_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and visualize confusion matrices from saved checkpoints.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig(seed=args.seed, output_dir=args.output_dir)
    set_seed(cfg.seed)
    device = get_device(cfg.prefer_cuda)

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    fig_dir = ensure_dir(out_dir / "figures")
    summary_df = pd.read_csv(out_dir / "experiment_summary.csv")

    models = ["masked_pca", "saits_ad", "grud_hybrid", "selfsup_ad"]
    cm_rows: List[Dict[str, Any]] = []

    for track in summary_df["track"].unique():
        print(f"\n=== Loading Track: {track} ===")
        table = load_table(
            args.csv_path,
            track=str(track),
            mask_poor_negative_gateway=True,
            verify_invariants=False,
        )
        scaler = fit_scaler(
            table["values"],
            table["masks"],
            table["splits"],
            table["feature_names"],
            table["continuous_idx"],
        )

        norm_modes = summary_df[summary_df["track"] == track]["norm_mode"].unique()
        for norm_mode in norm_modes:
            print(f"--- Confusion Matrices: {track} | {norm_mode} ---")
            train_batch = load_patient_sequences(
                table,
                scaler,
                split="train",
                norm_mode=str(norm_mode),
                min_patient_obs=cfg.data.min_patient_obs_for_center,
            )
            val_batch = load_patient_sequences(
                table,
                scaler,
                split="validation",
                norm_mode=str(norm_mode),
                min_patient_obs=cfg.data.min_patient_obs_for_center,
            )
            bench = inject_validation_benchmark(
                X_val=val_batch.X,
                mask_val=val_batch.mask,
                deltas_val=val_batch.deltas,
                feature_names=val_batch.feature_names,
                continuous_idx=val_batch.continuous_idx,
                binary_idx=val_batch.binary_idx,
                seed=cfg.benchmark_seed,
            )
            comb = bench.scenarios["combined"]
            y_comb = comb["y_true"]

            clean_scores: Dict[str, np.ndarray] = {}
            comb_scores: Dict[str, np.ndarray] = {}

            for m_name in models:
                ckpt_path = ckpt_dir / f"{track}__{norm_mode}__{m_name}.pt"
                det = _load_detector_from_checkpoint(
                    m_name, train_batch, cfg, ckpt_path, device
                )
                s_clean = _score(det, m_name, val_batch.X, val_batch.mask, val_batch.deltas)
                s_comb = _score(det, m_name, comb["X"], comb["mask"], comb["deltas"])

                pt = compute_point_metrics(y_comb, s_comb)
                expected = summary_df[
                    (summary_df["track"] == track)
                    & (summary_df["norm_mode"] == norm_mode)
                    & (summary_df["model"] == m_name)
                ]
                if len(expected) > 0:
                    exp_auroc = float(expected["combined_auroc"].iloc[0])
                    diff = abs(pt["auroc"] - exp_auroc)
                    if diff > 0.005:
                        raise RuntimeError(
                            f"Checkpoint AUROC mismatch for {track}/{norm_mode}/{m_name}: "
                            f"reproduced={pt['auroc']:.4f} vs summary={exp_auroc:.4f} (diff={diff:.4f})"
                        )
                    if diff > 1e-3:
                        print(f"  [WARN] minor AUROC diff for {m_name}: {diff:.4f}")

                clean_scores[m_name] = s_clean
                comb_scores[m_name] = s_comb

            # Add consensus rank ensemble
            cons_clean, _, _, _ = rank_aggregate(clean_scores)
            cons_comb, _, _, _ = rank_aggregate(comb_scores)
            clean_scores["consensus_rank_ensemble"] = cons_clean
            comb_scores["consensus_rank_ensemble"] = cons_comb

            for m_name in (*models, "consensus_rank_ensemble"):
                s_clean = clean_scores[m_name]
                s_comb = comb_scores[m_name]

                th_best = find_best_f1_threshold(y_comb, s_comb)
                th_p95 = float(np.quantile(s_clean, 0.95))

                for pol_name, th_val in (
                    ("best_f1_unadjusted", th_best),
                    ("unsupervised_clean_p95", th_p95),
                ):
                    stats = compute_confusion_summary(y_comb, s_comb, th_val)
                    row = {
                        "track": str(track),
                        "norm_mode": str(norm_mode),
                        "model": m_name,
                        "threshold_policy": pol_name,
                        "threshold": round(stats["threshold"], 5),
                        "tn": stats["tn"],
                        "fp": stats["fp"],
                        "fn": stats["fn"],
                        "tp": stats["tp"],
                        "precision": round(stats["precision"], 4),
                        "recall": round(stats["recall"], 4),
                        "specificity": round(stats["specificity"], 4),
                        "fpr": round(stats["fpr"], 4),
                        "f1": round(stats["f1"], 4),
                        "accuracy": round(stats["accuracy"], 4),
                        "balanced_accuracy": round(stats["balanced_accuracy"], 4),
                        "alert_rate": round(stats["alert_rate"], 4),
                    }
                    cm_rows.append(row)
                    print(
                        f"  [{m_name:23s} | {pol_name:22s}] "
                        f"TP={stats['tp']:4d} FP={stats['fp']:4d} FN={stats['fn']:4d} TN={stats['tn']:5d} | "
                        f"P={stats['precision']:.3f} R={stats['recall']:.3f} F1={stats['f1']:.3f} FPR={stats['fpr']:.3f}"
                    )

    cm_df = pd.DataFrame(cm_rows)
    cm_csv = out_dir / "confusion_matrices.csv"
    cm_df.to_csv(cm_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved confusion matrix table ({len(cm_df)} rows): {cm_csv}")

    fig_a = plot_confusion_matrices(
        cm_df, "track_a_core13", "hybrid_instance", fig_dir / "05_confusion_matrices_track_a.png"
    )
    fig_b = plot_confusion_matrices(
        cm_df, "track_b_gw16", "hybrid_instance", fig_dir / "05_confusion_matrices_track_b.png"
    )
    print(f"Saved Track A figure: {fig_a}")
    print(f"Saved Track B figure: {fig_b}")


if __name__ == "__main__":
    main()
