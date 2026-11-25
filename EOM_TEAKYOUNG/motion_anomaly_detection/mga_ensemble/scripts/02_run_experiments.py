"""Step 2: Train and evaluate 4 diverse AD models across tracks and normalization modes.

Strictly fits scalers and models on ``train`` (700 patients) and evaluates on
``validation`` (150 patients). Keeps ``test`` (150 patients) locked for post-tuning eval.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import DEFAULT_CSV_PATH, ExperimentConfig
from src.data.model_input import fit_scaler, load_patient_sequences, load_table
from src.data.synthetic_anomalies import SCENARIO_NAMES, inject_validation_benchmark
from src.eval.metrics import (
    compute_missingness_correlation,
    compute_point_metrics,
    compute_vus_pr,
    rank_aggregate,
)
from src.models import (
    GRUDHybridAD,
    MaskedPCADetector,
    SAITSMaskedAD,
    SelfSupAnomalyDetector,
)
from src.utils import ensure_dir, get_device, save_json, set_seed


def _score_on_benchmark(
    model_name: str,
    detector: Any,
    X: np.ndarray,
    mask: np.ndarray,
    deltas: np.ndarray,
) -> np.ndarray:
    if model_name == "masked_pca":
        scores, _ = detector.score_sequences(X, mask)
    elif model_name == "saits_ad":
        scores, _ = detector.score_sequences(X, mask)
    elif model_name == "grud_hybrid":
        scores, _ = detector.score_sequences(X, mask, deltas)
    elif model_name == "selfsup_ad":
        scores = detector.score_sequences(X, mask)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline mask-aware TSAD experiments.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument(
        "--tracks", nargs="+", default=["track_a_core13", "track_b_gw16"]
    )
    parser.add_argument(
        "--norm_modes", nargs="+", default=["global", "hybrid_instance"]
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["masked_pca", "saits_ad", "grud_hybrid", "selfsup_ad"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig(seed=args.seed, output_dir=args.output_dir)
    if args.epochs is not None:
        cfg.saits.epochs = args.epochs
        cfg.grud_hybrid.epochs = args.epochs
        cfg.selfsup.epochs = args.epochs

    set_seed(cfg.seed)
    device = get_device(cfg.prefer_cuda)
    out_dir = ensure_dir(cfg.output_dir)
    score_dir = ensure_dir(out_dir / "scores")
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    print(f"Device: {device} | Tracks: {args.tracks} | Norm modes: {args.norm_modes} | Models: {args.models}")

    all_rows: List[Dict[str, Any]] = []
    ensemble_rows: List[Dict[str, Any]] = []

    for track in args.tracks:
        print(f"\n=== Loading Track: {track} ===")
        table = load_table(args.csv_path, track=track, mask_poor_negative_gateway=True)
        scaler = fit_scaler(
            table["values"],
            table["masks"],
            table["splits"],
            table["feature_names"],
            table["continuous_idx"],
        )

        for norm_mode in args.norm_modes:
            print(f"\n--- Config: {track} | norm={norm_mode} ---")
            train_batch = load_patient_sequences(
                table, scaler, split="train", norm_mode=norm_mode, min_patient_obs=cfg.data.min_patient_obs_for_center
            )
            val_batch = load_patient_sequences(
                table, scaler, split="validation", norm_mode=norm_mode, min_patient_obs=cfg.data.min_patient_obs_for_center
            )

            benchmark = inject_validation_benchmark(
                X_val=val_batch.X,
                mask_val=val_batch.mask,
                deltas_val=val_batch.deltas,
                feature_names=val_batch.feature_names,
                continuous_idx=val_batch.continuous_idx,
                binary_idx=val_batch.binary_idx,
                seed=cfg.benchmark_seed,
            )

            clean_scores_dict: Dict[str, np.ndarray] = {}
            scenario_scores_dict: Dict[str, Dict[str, np.ndarray]] = {
                sc: {} for sc in (*SCENARIO_NAMES, "combined")
            }
            config_run_records: List[Dict[str, Any]] = []

            n_features = len(train_batch.feature_names)
            for model_name in args.models:
                set_seed(cfg.seed)
                t0 = time.perf_counter()

                if model_name == "masked_pca":
                    detector: Any = MaskedPCADetector(
                        continuous_idx=train_batch.continuous_idx,
                        binary_idx=train_batch.binary_idx,
                        config=cfg.masked_pca,
                    )
                elif model_name == "saits_ad":
                    detector = SAITSMaskedAD(
                        n_features=n_features,
                        continuous_idx=train_batch.continuous_idx,
                        binary_idx=train_batch.binary_idx,
                        device=device,
                        config=cfg.saits,
                        window_size=cfg.data.window_size,
                        train_stride=cfg.data.train_stride,
                        eval_stride=cfg.data.eval_stride,
                    )
                elif model_name == "grud_hybrid":
                    detector = GRUDHybridAD(
                        n_features=n_features,
                        continuous_idx=train_batch.continuous_idx,
                        binary_idx=train_batch.binary_idx,
                        device=device,
                        config=cfg.grud_hybrid,
                    )
                elif model_name == "selfsup_ad":
                    detector = SelfSupAnomalyDetector(
                        n_features=n_features,
                        continuous_idx=train_batch.continuous_idx,
                        binary_idx=train_batch.binary_idx,
                        device=device,
                        config=cfg.selfsup,
                        window_size=cfg.data.window_size,
                        train_stride=cfg.data.train_stride,
                        eval_stride=cfg.data.eval_stride,
                    )
                else:
                    raise ValueError(f"Unknown model: {model_name}")

                fit_info = detector.fit(train_batch, val_batch=val_batch, seed=cfg.seed)
                val_out = detector.score_patients(val_batch)
                val_scores = val_out["scores"]
                channel_z = val_out["channel_z"]
                train_sec = round(time.perf_counter() - t0, 2)

                if not np.isfinite(val_scores).all():
                    raise RuntimeError(f"Non-finite scores from {model_name} on {track}/{norm_mode}")
                score_std = float(np.std(val_scores))
                if score_std < 1e-6:
                    raise RuntimeError(f"Collapsed constant scores (std={score_std}) from {model_name}")

                miss_corr = compute_missingness_correlation(val_scores, val_batch.mask)

                if hasattr(detector, "model") and detector.model is not None:
                    torch.save(
                        detector.model.state_dict(),
                        ckpt_dir / f"{track}__{norm_mode}__{model_name}.pt",
                    )

                surrogate_key = next(
                    (
                        k
                        for k in (
                            "val_mit_loss",
                            "val_hybrid_loss",
                            "val_selfsup_bce",
                            "val_mean_loss",
                        )
                        if fit_info.get(k) is not None or val_out.get(k) is not None
                    ),
                    None,
                )
                surrogate_val = (
                    val_out.get(surrogate_key)
                    if surrogate_key and val_out.get(surrogate_key) is not None
                    else fit_info.get(surrogate_key)
                )

                rec: Dict[str, Any] = {
                    "track": track,
                    "norm_mode": norm_mode,
                    "model": model_name,
                    "n_features": n_features,
                    "train_time_sec": train_sec,
                    "surrogate_metric_name": surrogate_key or "none",
                    "surrogate_val_loss": round(float(surrogate_val), 5) if surrogate_val is not None else None,
                    "val_score_mean": round(float(np.mean(val_scores)), 4),
                    "val_score_std": round(score_std, 4),
                    "val_score_p95": round(float(np.quantile(val_scores, 0.95)), 4),
                    "missing_rate_pearson_r": round(miss_corr["pearson_r"], 4),
                    "missing_rate_spearman_r": round(miss_corr["spearman_r"], 4),
                }

                # Evaluate on synthetic anomaly scenarios + combined
                for sc_name in (*SCENARIO_NAMES, "combined"):
                    sc_data = benchmark.scenarios[sc_name]
                    sc_scores = _score_on_benchmark(
                        model_name, detector, sc_data["X"], sc_data["mask"], sc_data["deltas"]
                    )
                    scenario_scores_dict[sc_name][model_name] = sc_scores
                    vus_pr = compute_vus_pr(sc_data["y_true"], sc_scores, max_buffer=5)
                    pt = compute_point_metrics(sc_data["y_true"], sc_scores)
                    rec[f"{sc_name}_vus_pr"] = round(vus_pr, 4)
                    rec[f"{sc_name}_pr_auc"] = round(pt["pr_auc"], 4)
                    rec[f"{sc_name}_auroc"] = round(pt["auroc"], 4)
                    if sc_name == "combined":
                        rec["combined_best_f1"] = round(pt["best_f1"], 4)

                # Save validation & combined benchmark scores for reporting/confusion matrices
                np.savez_compressed(
                    score_dir / f"{track}__{norm_mode}__{model_name}.npz",
                    scores=val_scores.astype(np.float32),
                    combined_scores=scenario_scores_dict["combined"][model_name].astype(np.float32),
                    combined_y_true=benchmark.scenarios["combined"]["y_true"].astype(np.int8),
                    channel_z=(
                        channel_z.astype(np.float32)
                        if channel_z is not None
                        else np.array([], dtype=np.float32)
                    ),
                    has_channel_attribution=np.array([channel_z is not None]),
                    patient_ids=np.asarray(val_batch.patient_ids, dtype="<U32"),
                    feature_names=np.asarray(val_batch.feature_names, dtype="<U64"),
                )

                clean_scores_dict[model_name] = val_scores
                config_run_records.append(rec)
                print(
                    f"  [{model_name:11s}] {train_sec:5.1f}s | "
                    f"comb VUS-PR={rec['combined_vus_pr']:.4f} | "
                    f"PR-AUC={rec['combined_pr_auc']:.4f} | "
                    f"AUROC={rec['combined_auroc']:.4f} | "
                    f"miss_r={rec['missing_rate_pearson_r']:+.3f}"
                )

            # Cross-model rank aggregation & Model Centrality
            consensus_clean, _, centrality_loo, corr_cons = rank_aggregate(clean_scores_dict)
            miss_cons = compute_missingness_correlation(consensus_clean, val_batch.mask)

            for rec in config_run_records:
                m = rec["model"]
                rec["centrality_loo"] = round(centrality_loo[m], 4)
                rec["corr_consensus"] = round(corr_cons[m], 4)
                all_rows.append(rec)

            ens_rec: Dict[str, Any] = {
                "track": track,
                "norm_mode": norm_mode,
                "model": "consensus_rank_ensemble",
                "missing_rate_pearson_r": round(miss_cons["pearson_r"], 4),
                "missing_rate_spearman_r": round(miss_cons["spearman_r"], 4),
            }
            for sc_name in (*SCENARIO_NAMES, "combined"):
                cons_sc, _, _, _ = rank_aggregate(scenario_scores_dict[sc_name])
                y_sc = benchmark.scenarios[sc_name]["y_true"]
                vus_pr = compute_vus_pr(y_sc, cons_sc, max_buffer=5)
                pt = compute_point_metrics(y_sc, cons_sc)
                ens_rec[f"{sc_name}_vus_pr"] = round(vus_pr, 4)
                ens_rec[f"{sc_name}_pr_auc"] = round(pt["pr_auc"], 4)
                ens_rec[f"{sc_name}_auroc"] = round(pt["auroc"], 4)
            ensemble_rows.append(ens_rec)
            print(
                f"  [CONSENSUS  ] comb VUS-PR={ens_rec['combined_vus_pr']:.4f} | "
                f"PR-AUC={ens_rec['combined_pr_auc']:.4f} | "
                f"AUROC={ens_rec['combined_auroc']:.4f} | "
                f"miss_r={ens_rec['missing_rate_pearson_r']:+.3f}"
            )

    summary_df = pd.DataFrame(all_rows)
    ens_df = pd.DataFrame(ensemble_rows)
    summary_csv = out_dir / "experiment_summary.csv"
    ens_csv = out_dir / "ensemble_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    ens_df.to_csv(ens_csv, index=False, encoding="utf-8-sig")
    save_json(
        {"runs": all_rows, "ensembles": ensemble_rows},
        out_dir / "experiment_summary.json",
    )

    print(f"\nSaved experiment summary: {summary_csv}")
    print(f"Saved ensemble summary:   {ens_csv}")


if __name__ == "__main__":
    main()
