"""Step 5: Autonomous 3-stage hyperparameter tuning & 6-step ablation (train->val only).

Strictly fits all scalers, models, and ECDF calibrators on ``train`` (700 patients)
and evaluates on ``validation`` (150 patients). Keeps ``test`` (150 patients) locked.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import (
    DEFAULT_CSV_PATH,
    ExperimentConfig,
    GRUDHybridConfig,
    MaskedPCAConfig,
)
from src.data.model_input import PatientBatch, fit_scaler, load_patient_sequences, load_table
from src.data.synthetic_anomalies import SCENARIO_NAMES, ValidationBenchmark, inject_validation_benchmark
from src.eval.metrics import (
    compute_confusion_summary,
    compute_missingness_correlation,
    compute_point_metrics,
    compute_vus_pr,
)
from src.models import (
    GRUDHybridAD,
    MaskedPCADetector,
    PerChannelRobustScorer,
    ProposedEnsembleConfig,
    ProposedMGAEnsemble,
    VanillaPCABaseline,
    build_semantic_feature_groups,
)
from src.utils import ensure_dir, get_device, save_json, set_seed


def _evaluate_bundle(
    s_clean: np.ndarray,
    cz_clean: np.ndarray | None,
    scenario_scores: Dict[str, np.ndarray],
    bench: ValidationBenchmark,
    mask_val: np.ndarray,
    feature_names: List[str],
    binary_idx: List[int],
) -> Dict[str, Any]:
    """Compute multi-criteria validation objective & diagnostic stats."""
    th_p95 = float(np.quantile(s_clean, 0.95))
    miss_r = compute_missingness_correlation(s_clean, mask_val)["pearson_r"]

    max_bin_share = 0.0
    top_driver_name = "none"
    top_driver_share = 0.0
    if cz_clean is not None and cz_clean.size > 0:
        top_mask = s_clean >= th_p95
        if top_mask.any():
            dom = np.argmax(cz_clean[top_mask], axis=-1)
            counts = np.bincount(dom, minlength=len(feature_names))
            shares = counts / float(len(dom))
            top_idx = int(np.argmax(shares))
            top_driver_name = feature_names[top_idx]
            top_driver_share = float(shares[top_idx])
            if binary_idx:
                max_bin_share = float(np.max(shares[binary_idx]))

    sc_vus: Dict[str, float] = {}
    for sc in SCENARIO_NAMES:
        sc_vus[sc] = compute_vus_pr(bench.scenarios[sc]["y_true"], scenario_scores[sc], max_buffer=5)
    min_sc_vus = float(min(sc_vus.values()))

    y_comb = bench.scenarios["combined"]["y_true"]
    s_comb = scenario_scores["combined"]
    comb_vus = compute_vus_pr(y_comb, s_comb, max_buffer=5)
    pt = compute_point_metrics(y_comb, s_comb)
    cm_p95 = compute_confusion_summary(y_comb, s_comb, th_p95)

    obj = (
        0.30 * comb_vus
        + 0.20 * pt["pr_auc"]
        + 0.15 * pt["auroc"]
        + 0.20 * min_sc_vus
        + 0.15 * cm_p95["f1"]
        - 0.50 * max(0.0, abs(miss_r) - 0.25)
        - 0.50 * max(0.0, max_bin_share - 0.30)
    )

    return {
        "objective": round(float(obj), 5),
        "combined_vus_pr": round(float(comb_vus), 4),
        "min_scenario_vus_pr": round(min_sc_vus, 4),
        "combined_pr_auc": round(pt["pr_auc"], 4),
        "combined_auroc": round(pt["auroc"], 4),
        "combined_best_f1": round(pt["best_f1"], 4),
        "clean_p95_f1": round(cm_p95["f1"], 4),
        "clean_p95_recall": round(cm_p95["recall"], 4),
        "clean_p95_fpr": round(cm_p95["fpr"], 4),
        "missing_rate_pearson_r": round(float(miss_r), 4),
        "max_binary_driver_share": round(max_bin_share, 4),
        "top_driver": f"{top_driver_name}({top_driver_share*100:.1f}%)",
        **{f"{sc}_vus_pr": round(v, 4) for sc, v in sc_vus.items()},
    }


def _load_split_data(
    csv_path: Path,
    track: str,
    norm_mode: str,
    mask_all_poor_gateway: bool = False,
    benchmark_seed: int = 2026,
) -> Tuple[PatientBatch, PatientBatch, ValidationBenchmark]:
    table = load_table(
        csv_path, track=track, mask_poor_negative_gateway=True, verify_invariants=False
    )
    if mask_all_poor_gateway and "gateway_quality_raw" in table["meta_df"].columns:
        is_poor = (table["meta_df"]["gateway_quality_raw"] == "POOR").to_numpy()
        for j, col in enumerate(table["feature_names"]):
            if col.startswith("gateway_"):
                table["values"][is_poor, j] = np.nan
                table["masks"][is_poor, j] = 0.0

    scaler = fit_scaler(
        table["values"],
        table["masks"],
        table["splits"],
        table["feature_names"],
        table["continuous_idx"],
    )
    tr = load_patient_sequences(table, scaler, split="train", norm_mode=norm_mode)
    va = load_patient_sequences(table, scaler, split="validation", norm_mode=norm_mode)
    bench = inject_validation_benchmark(
        va.X, va.mask, va.deltas, va.feature_names, va.continuous_idx, va.binary_idx, seed=benchmark_seed
    )
    return tr, va, bench


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Proposed MGA-Ensemble & run ablation.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "outputs" / "paper")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ExperimentConfig(seed=args.seed)
    set_seed(cfg.seed)
    device = get_device(cfg.prefer_cuda)
    paper_dir = ensure_dir(args.output_dir)

    print(f"Device: {device} | Loading track_b_gw16 (hybrid_instance) for tuning...")
    tr_b, va_b, bench_b = _load_split_data(
        args.csv_path, track="track_b_gw16", norm_mode="hybrid_instance", benchmark_seed=cfg.benchmark_seed
    )
    groups_b = build_semantic_feature_groups(tr_b.feature_names)

    # =========================================================================
    # STAGE 1: Scorer & MaskedPCA Sweep
    # =========================================================================
    print("\n=== Stage 1: Scorer Calibration + MaskedPCA Sweep ===")
    base_pca = MaskedPCADetector(
        tr_b.continuous_idx, tr_b.binary_idx, MaskedPCAConfig(patch_len=5, n_components=0.85, binary_scale_weight=0.5)
    )
    base_pca.fit(tr_b, seed=cfg.seed)
    tr_err_base = base_pca._center_errors(tr_b.X, tr_b.mask, base_pca._build_patches(tr_b.X, tr_b.mask))
    va_err_base = base_pca._center_errors(va_b.X, va_b.mask, base_pca._build_patches(va_b.X, va_b.mask))
    sc_errs_base = {
        sc: base_pca._center_errors(
            bench_b.scenarios[sc]["X"],
            bench_b.scenarios[sc]["mask"],
            base_pca._build_patches(bench_b.scenarios[sc]["X"], bench_b.scenarios[sc]["mask"]),
        )
        for sc in (*SCENARIO_NAMES, "combined")
    }

    stage1_rows: List[Dict[str, Any]] = []
    # Include Phase-1 old scorer baseline for direct before->after comparison
    old_scorer = PerChannelRobustScorer(
        max_z=10.0, max_weight=0.30, scale_quantile=0.95, min_binary_scale=1e-4, binary_idx=None, feature_groups=None
    ).fit(tr_err_base, tr_b.mask)
    s_clean_old, cz_clean_old = old_scorer.score(va_err_base, va_b.mask)
    sc_scores_old = {
        sc: old_scorer.score(sc_errs_base[sc], bench_b.scenarios[sc]["mask"])[0]
        for sc in (*SCENARIO_NAMES, "combined")
    }
    res_old = _evaluate_bundle(
        s_clean_old, cz_clean_old, sc_scores_old, bench_b, va_b.mask, tr_b.feature_names, tr_b.binary_idx
    )
    stage1_rows.append(
        {
            "phase": "phase1_old_scorer",
            "patch_len": 5,
            "n_components": 0.85,
            "binary_scale_weight": 0.5,
            "scale_quantile": 0.95,
            "min_binary_scale": 0.0001,
            "use_groups": False,
            "max_weight": 0.30,
            **res_old,
        }
    )

    # 1A: Sweep scorer configs on base PCA errors
    scorer_candidates = []
    for sq in (0.97, 0.99):
        for mbs in (0.4, 0.8):
            for ug in (False, True):
                for mw in (0.0, 0.15):
                    scorer_candidates.append((sq, mbs, ug, mw))

    best_scorer_obj = -1e9
    best_scorer_params: Tuple[float, float, bool, float] = (0.99, 0.4, True, 0.15)
    for sq, mbs, ug, mw in scorer_candidates:
        sc_obj = PerChannelRobustScorer(
            max_z=8.0,
            max_weight=mw,
            scale_quantile=sq,
            min_binary_scale=mbs,
            binary_idx=tr_b.binary_idx,
            feature_groups=groups_b if ug else None,
        ).fit(tr_err_base, tr_b.mask)
        s_c, cz_c = sc_obj.score(va_err_base, va_b.mask)
        sc_s = {
            sc: sc_obj.score(sc_errs_base[sc], bench_b.scenarios[sc]["mask"])[0]
            for sc in (*SCENARIO_NAMES, "combined")
        }
        ev = _evaluate_bundle(s_c, cz_c, sc_s, bench_b, va_b.mask, tr_b.feature_names, tr_b.binary_idx)
        stage1_rows.append(
            {
                "phase": "scorer_sweep",
                "patch_len": 5,
                "n_components": 0.85,
                "binary_scale_weight": 0.5,
                "scale_quantile": sq,
                "min_binary_scale": mbs,
                "use_groups": ug,
                "max_weight": mw,
                **ev,
            }
        )
        if ev["objective"] > best_scorer_obj:
            best_scorer_obj = ev["objective"]
            best_scorer_params = (sq, mbs, ug, mw)

    best_sq, best_mbs, best_ug, best_mw = best_scorer_params
    print(
        f"  Best scorer: q={best_sq}, min_bin={best_mbs}, groups={best_ug}, max_w={best_mw} "
        f"(obj={best_scorer_obj:.4f} vs old={res_old['objective']:.4f})"
    )

    best_scorer_kwargs: Dict[str, Any] = {
        "max_z": 8.0,
        "max_weight": best_mw,
        "scale_quantile": best_sq,
        "min_binary_scale": best_mbs,
        "binary_idx": tr_b.binary_idx,
        "feature_groups": groups_b if best_ug else None,
        "smooth_window": 1,
    }

    # 1B: Sweep MaskedPCA params with winning scorer
    best_pca_obj = -1e9
    best_pca_cfg = MaskedPCAConfig()
    for plen in (5, 7, 11):
        for ncomp in (0.80, 0.85, 0.90):
            for bsw in (0.3, 0.5, 1.0):
                pcfg = MaskedPCAConfig(patch_len=plen, n_components=ncomp, binary_scale_weight=bsw)
                det = MaskedPCADetector(
                    tr_b.continuous_idx, tr_b.binary_idx, pcfg, scorer_kwargs=best_scorer_kwargs
                )
                det.fit(tr_b, seed=cfg.seed)
                s_c, cz_c = det.score_sequences(va_b.X, va_b.mask)
                sc_s = {
                    sc: det.score_sequences(bench_b.scenarios[sc]["X"], bench_b.scenarios[sc]["mask"])[0]
                    for sc in (*SCENARIO_NAMES, "combined")
                }
                ev = _evaluate_bundle(s_c, cz_c, sc_s, bench_b, va_b.mask, tr_b.feature_names, tr_b.binary_idx)
                stage1_rows.append(
                    {
                        "phase": "pca_sweep",
                        "patch_len": plen,
                        "n_components": ncomp,
                        "binary_scale_weight": bsw,
                        "scale_quantile": best_sq,
                        "min_binary_scale": best_mbs,
                        "use_groups": best_ug,
                        "max_weight": best_mw,
                        **ev,
                    }
                )
                if ev["objective"] > best_pca_obj:
                    best_pca_obj = ev["objective"]
                    best_pca_cfg = pcfg

    stage1_df = pd.DataFrame(stage1_rows).sort_values("objective", ascending=False)
    stage1_df.to_csv(paper_dir / "tuning_stage1_pca_scorer.csv", index=False, encoding="utf-8-sig")
    print(
        f"  Best MaskedPCA: patch={best_pca_cfg.patch_len}, n_comp={best_pca_cfg.n_components}, "
        f"bin_w={best_pca_cfg.binary_scale_weight} | obj={best_pca_obj:.4f} | "
        f"comb_vus={stage1_df.iloc[0]['combined_vus_pr']:.4f} | top_driver={stage1_df.iloc[0]['top_driver']}"
    )

    # =========================================================================
    # STAGE 2: Multi-Horizon GRU-D Hybrid Sweep (8 structured configs)
    # =========================================================================
    print("\n=== Stage 2: Multi-Horizon GRU-D Hybrid Sweep (8 configs) ===")
    grud_grid = [
        {"name": "g1_1step_base", "fw": 0.60, "fw5": 0.00, "rw": 0.40, "bw": 0.4, "hs": 64, "do": 0.20, "lr": 1e-3},
        {"name": "g2_multi_bal", "fw": 0.35, "fw5": 0.35, "rw": 0.30, "bw": 0.4, "hs": 64, "do": 0.20, "lr": 1e-3},
        {"name": "g3_multi_h5", "fw": 0.25, "fw5": 0.45, "rw": 0.30, "bw": 0.4, "hs": 64, "do": 0.20, "lr": 1e-3},
        {"name": "g4_multi_recon", "fw": 0.20, "fw5": 0.30, "rw": 0.50, "bw": 0.4, "hs": 64, "do": 0.20, "lr": 1e-3},
        {"name": "g5_low_bin", "fw": 0.35, "fw5": 0.35, "rw": 0.30, "bw": 0.2, "hs": 64, "do": 0.20, "lr": 1e-3},
        {"name": "g6_wide96", "fw": 0.35, "fw5": 0.35, "rw": 0.30, "bw": 0.2, "hs": 96, "do": 0.25, "lr": 1e-3},
        {"name": "g7_wide96_h5", "fw": 0.25, "fw5": 0.45, "rw": 0.30, "bw": 0.2, "hs": 96, "do": 0.15, "lr": 1.5e-3},
        {"name": "g8_wide96_rec", "fw": 0.20, "fw5": 0.30, "rw": 0.50, "bw": 0.2, "hs": 96, "do": 0.25, "lr": 1.5e-3},
    ]

    stage2_rows: List[Dict[str, Any]] = []
    best_grud_obj = -1e9
    best_grud_cfg = GRUDHybridConfig()
    best_grud_name = ""

    for gspec in grud_grid:
        set_seed(cfg.seed)
        gcfg = GRUDHybridConfig(
            hidden_size=gspec["hs"],
            cnn_channels=32 if gspec["hs"] == 64 else 48,
            dropout=gspec["do"],
            forecast_weight=gspec["fw"],
            forecast5_weight=gspec["fw5"],
            recon_weight=gspec["rw"],
            epochs=18,
            batch_size=128,
            eval_every=3,
            lr=gspec["lr"],
            binary_weight=gspec["bw"],
        )
        t0 = time.perf_counter()
        gdet = GRUDHybridAD(
            n_features=len(tr_b.feature_names),
            continuous_idx=tr_b.continuous_idx,
            binary_idx=tr_b.binary_idx,
            device=device,
            config=gcfg,
            scorer_kwargs=best_scorer_kwargs,
        )
        fit_info = gdet.fit(tr_b, val_batch=va_b, seed=cfg.seed)
        train_sec = round(time.perf_counter() - t0, 2)

        s_c, cz_c = gdet.score_sequences(va_b.X, va_b.mask, va_b.deltas)
        sc_s = {
            sc: gdet.score_sequences(
                bench_b.scenarios[sc]["X"], bench_b.scenarios[sc]["mask"], bench_b.scenarios[sc]["deltas"]
            )[0]
            for sc in (*SCENARIO_NAMES, "combined")
        }
        ev = _evaluate_bundle(s_c, cz_c, sc_s, bench_b, va_b.mask, tr_b.feature_names, tr_b.binary_idx)
        tr_l = float(fit_info["final_train_loss"])
        va_l = float(fit_info["best_val_hybrid_loss"])
        gap_pct = (va_l - tr_l) / max(tr_l, 1e-6) * 100.0
        row = {
            "config_name": gspec["name"],
            "train_sec": train_sec,
            "final_train_loss": round(tr_l, 5),
            "best_val_loss": round(va_l, 5),
            "val_train_gap_pct": round(gap_pct, 2),
            "fw": gspec["fw"],
            "fw5": gspec["fw5"],
            "rw": gspec["rw"],
            "binary_weight": gspec["bw"],
            "hidden_size": gspec["hs"],
            "dropout": gspec["do"],
            "lr": gspec["lr"],
            **ev,
        }
        stage2_rows.append(row)
        print(
            f"  [{gspec['name']:14s}] {train_sec:4.1f}s | gap={gap_pct:+5.2f}% | "
            f"comb={ev['combined_vus_pr']:.4f} min_sc={ev['min_scenario_vus_pr']:.4f} "
            f"p95_F1={ev['clean_p95_f1']:.4f} | obj={ev['objective']:.4f} | {ev['top_driver']}"
        )
        if ev["objective"] > best_grud_obj:
            best_grud_obj = ev["objective"]
            best_grud_cfg = gcfg
            best_grud_name = gspec["name"]

    stage2_df = pd.DataFrame(stage2_rows).sort_values("objective", ascending=False)
    stage2_df.to_csv(paper_dir / "tuning_stage2_grud.csv", index=False, encoding="utf-8-sig")
    print(f"  Best GRU-D: {best_grud_name} (obj={best_grud_obj:.4f})")

    # =========================================================================
    # STAGE 3: Ensemble Fusion, Smoothing, POOR Policy & 6-Step Ablation
    # =========================================================================
    print("\n=== Stage 3: Ensemble Weight, Causal EMA & Component Ablation ===")
    set_seed(cfg.seed)
    ens_base_cfg = ProposedEnsembleConfig(
        w_pca=0.70,
        ema_alpha=1.0,
        scale_quantile=best_sq,
        min_binary_scale=best_mbs,
        max_weight=best_mw,
        max_z=8.0,
        use_semantic_groups=best_ug,
    )
    ens = ProposedMGAEnsemble(
        feature_names=tr_b.feature_names,
        continuous_idx=tr_b.continuous_idx,
        binary_idx=tr_b.binary_idx,
        device=device,
        pca_config=best_pca_cfg,
        grud_config=best_grud_cfg,
        ens_config=ens_base_cfg,
    )
    ens.fit(tr_b, val_batch=va_b, seed=cfg.seed)

    # Precompute component outputs once for fast fusion/EMA grid
    s_pca_c, cz_pca_c = ens.pca_det.score_sequences(va_b.X, va_b.mask)
    s_grud_c, cz_grud_c = ens.grud_det.score_sequences(va_b.X, va_b.mask, va_b.deltas)
    comp_sc: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for sc in (*SCENARIO_NAMES, "combined"):
        sc_d = bench_b.scenarios[sc]
        sp, czp = ens.pca_det.score_sequences(sc_d["X"], sc_d["mask"])
        sg, czg = ens.grud_det.score_sequences(sc_d["X"], sc_d["mask"], sc_d["deltas"])
        comp_sc[sc] = (sp, czp, sg, czg)

    stage3_rows: List[Dict[str, Any]] = []
    best_ens_obj = -1e9
    best_w_pca = 0.70
    best_alpha = 0.70

    for w_pca in (0.50, 0.60, 0.70, 0.80, 0.90):
        for alpha in (1.0, 0.80, 0.70, 0.55):
            s_c, cz_c = ens.fuse_component_scores(
                s_pca_c, cz_pca_c, s_grud_c, cz_grud_c, w_pca=w_pca, ema_alpha=alpha
            )
            sc_s = {
                sc: ens.fuse_component_scores(*comp_sc[sc], w_pca=w_pca, ema_alpha=alpha)[0]
                for sc in (*SCENARIO_NAMES, "combined")
            }
            ev = _evaluate_bundle(s_c, cz_c, sc_s, bench_b, va_b.mask, tr_b.feature_names, tr_b.binary_idx)
            stage3_rows.append({"w_pca": w_pca, "ema_alpha": alpha, **ev})
            if ev["objective"] > best_ens_obj:
                best_ens_obj = ev["objective"]
                best_w_pca = w_pca
                best_alpha = alpha

    stage3_df = pd.DataFrame(stage3_rows).sort_values("objective", ascending=False)
    stage3_df.to_csv(paper_dir / "tuning_stage3_ensemble.csv", index=False, encoding="utf-8-sig")
    print(
        f"  Best Ensemble: w_pca={best_w_pca}, ema_alpha={best_alpha} | "
        f"obj={best_ens_obj:.4f} | comb_vus={stage3_df.iloc[0]['combined_vus_pr']:.4f} | "
        f"PR={stage3_df.iloc[0]['combined_pr_auc']:.4f} | AUC={stage3_df.iloc[0]['combined_auroc']:.4f} | "
        f"p95_F1={stage3_df.iloc[0]['clean_p95_f1']:.4f} | p95_FPR={stage3_df.iloc[0]['clean_p95_fpr']:.4f}"
    )

    final_ens_cfg = ProposedEnsembleConfig(
        w_pca=best_w_pca,
        ema_alpha=best_alpha,
        scale_quantile=best_sq,
        min_binary_scale=best_mbs,
        max_weight=best_mw,
        max_z=8.0,
        use_semantic_groups=best_ug,
    )

    # Check POOR-quality gateway masking A/B on Track B
    print("\n--- Testing Track B POOR Gateway Policy (Mask Negative-Only vs Mask All POOR) ---")
    tr_poor, va_poor, bench_poor = _load_split_data(
        args.csv_path,
        track="track_b_gw16",
        norm_mode="hybrid_instance",
        mask_all_poor_gateway=True,
        benchmark_seed=cfg.benchmark_seed,
    )
    set_seed(cfg.seed)
    ens_poor = ProposedMGAEnsemble(
        feature_names=tr_poor.feature_names,
        continuous_idx=tr_poor.continuous_idx,
        binary_idx=tr_poor.binary_idx,
        device=device,
        pca_config=best_pca_cfg,
        grud_config=best_grud_cfg,
        ens_config=final_ens_cfg,
    )
    ens_poor.fit(tr_poor, val_batch=va_poor, seed=cfg.seed)
    out_poor = ens_poor.score_patients(va_poor)
    sc_poor = {
        sc: ens_poor.score_sequences(
            bench_poor.scenarios[sc]["X"], bench_poor.scenarios[sc]["mask"], bench_poor.scenarios[sc]["deltas"]
        )[0]
        for sc in (*SCENARIO_NAMES, "combined")
    }
    ev_poor = _evaluate_bundle(
        out_poor["scores"], out_poor["channel_z"], sc_poor, bench_poor, va_poor.mask, tr_poor.feature_names, tr_poor.binary_idx
    )
    print(f"  Mask ALL POOR gateway: obj={ev_poor['objective']:.4f} | comb={ev_poor['combined_vus_pr']:.4f} | p95_F1={ev_poor['clean_p95_f1']:.4f}")

    # Verify winning config on Track A (core13 | hybrid_instance)
    tr_a, va_a, bench_a = _load_split_data(
        args.csv_path, track="track_a_core13", norm_mode="hybrid_instance", benchmark_seed=cfg.benchmark_seed
    )
    set_seed(cfg.seed)
    ens_a = ProposedMGAEnsemble(
        feature_names=tr_a.feature_names,
        continuous_idx=tr_a.continuous_idx,
        binary_idx=tr_a.binary_idx,
        device=device,
        pca_config=best_pca_cfg,
        grud_config=best_grud_cfg,
        ens_config=final_ens_cfg,
    )
    ens_a.fit(tr_a, val_batch=va_a, seed=cfg.seed)
    out_a = ens_a.score_patients(va_a)
    sc_a = {
        sc: ens_a.score_sequences(
            bench_a.scenarios[sc]["X"], bench_a.scenarios[sc]["mask"], bench_a.scenarios[sc]["deltas"]
        )[0]
        for sc in (*SCENARIO_NAMES, "combined")
    }
    ev_a = _evaluate_bundle(
        out_a["scores"], out_a["channel_z"], sc_a, bench_a, va_a.mask, tr_a.feature_names, tr_a.binary_idx
    )
    print(
        f"  Track A verification: obj={ev_a['objective']:.4f} | comb={ev_a['combined_vus_pr']:.4f} | "
        f"p95_F1={ev_a['clean_p95_f1']:.4f} | p95_FPR={ev_a['clean_p95_fpr']:.4f}"
    )

    # =========================================================================
    # 6-Step Component Ablation Study (Track B Validation)
    # =========================================================================
    print("\n=== Running 6-Step Component Ablation Study (Track B Validation) ===")
    ablation_rows: List[Dict[str, Any]] = []

    # Step 1: Vanilla PCA (global norm, 1-step naive PCA)
    tr_bg, va_bg, bench_bg = _load_split_data(
        args.csv_path, track="track_b_gw16", norm_mode="global", benchmark_seed=cfg.benchmark_seed
    )
    vpca_g = VanillaPCABaseline()
    vpca_g.fit(tr_bg, seed=cfg.seed)
    ev1 = _evaluate_bundle(
        vpca_g.score_sequences(va_bg.X),
        None,
        {sc: vpca_g.score_sequences(bench_bg.scenarios[sc]["X"]) for sc in (*SCENARIO_NAMES, "combined")},
        bench_bg,
        va_bg.mask,
        tr_bg.feature_names,
        tr_bg.binary_idx,
    )
    ablation_rows.append({"step": 1, "variant": "1. Vanilla PCA (Global)", **ev1})

    # Step 2: + Hybrid Patient Norm (1-step PCA on hybrid_instance)
    vpca_h = VanillaPCABaseline()
    vpca_h.fit(tr_b, seed=cfg.seed)
    ev2 = _evaluate_bundle(
        vpca_h.score_sequences(va_b.X),
        None,
        {sc: vpca_h.score_sequences(bench_b.scenarios[sc]["X"]) for sc in (*SCENARIO_NAMES, "combined")},
        bench_b,
        va_b.mask,
        tr_b.feature_names,
        tr_b.binary_idx,
    )
    ablation_rows.append({"step": 2, "variant": "2. + Hybrid Patient Norm", **ev2})

    # Step 3: + Masked Context Patch (tuned PCA with Phase-1 ungrouped q95 scorer)
    pca_old_sc = MaskedPCADetector(
        tr_b.continuous_idx,
        tr_b.binary_idx,
        best_pca_cfg,
        scorer_kwargs={"max_z": 10.0, "max_weight": 0.3, "scale_quantile": 0.95, "min_binary_scale": 1e-4},
    )
    pca_old_sc.fit(tr_b, seed=cfg.seed)
    s3, cz3 = pca_old_sc.score_sequences(va_b.X, va_b.mask)
    ev3 = _evaluate_bundle(
        s3,
        cz3,
        {sc: pca_old_sc.score_sequences(bench_b.scenarios[sc]["X"], bench_b.scenarios[sc]["mask"])[0] for sc in (*SCENARIO_NAMES, "combined")},
        bench_b,
        va_b.mask,
        tr_b.feature_names,
        tr_b.binary_idx,
    )
    ablation_rows.append({"step": 3, "variant": "3. + Masked Context Patch", **ev3})

    # Step 4: + Group-Calibrated Scorer (tuned PCA + winning Stage 1 scorer)
    s4, cz4 = ens.pca_det.score_sequences(va_b.X, va_b.mask)
    ev4 = _evaluate_bundle(
        s4,
        cz4,
        {sc: comp_sc[sc][0] for sc in (*SCENARIO_NAMES, "combined")},
        bench_b,
        va_b.mask,
        tr_b.feature_names,
        tr_b.binary_idx,
    )
    ablation_rows.append({"step": 4, "variant": "4. + Group-Calibrated Scorer", **ev4})

    # Step 5: + Multi-Horizon GRU-D (Tail-Z Fusion, alpha=1.0)
    s5, cz5 = ens.fuse_component_scores(
        s_pca_c, cz_pca_c, s_grud_c, cz_grud_c, w_pca=best_w_pca, ema_alpha=1.0
    )
    ev5 = _evaluate_bundle(
        s5,
        cz5,
        {sc: ens.fuse_component_scores(*comp_sc[sc], w_pca=best_w_pca, ema_alpha=1.0)[0] for sc in (*SCENARIO_NAMES, "combined")},
        bench_b,
        va_b.mask,
        tr_b.feature_names,
        tr_b.binary_idx,
    )
    ablation_rows.append({"step": 5, "variant": "5. + Multi-Horizon GRU-D", **ev5})

    # Step 6: + Causal Persistence EMA (ema_alpha=best_alpha)
    s6, cz6 = ens.fuse_component_scores(
        s_pca_c, cz_pca_c, s_grud_c, cz_grud_c, w_pca=best_w_pca, ema_alpha=best_alpha
    )
    ev6 = _evaluate_bundle(
        s6,
        cz6,
        {sc: ens.fuse_component_scores(*comp_sc[sc], w_pca=best_w_pca, ema_alpha=best_alpha)[0] for sc in (*SCENARIO_NAMES, "combined")},
        bench_b,
        va_b.mask,
        tr_b.feature_names,
        tr_b.binary_idx,
    )
    ablation_rows.append({"step": 6, "variant": f"6. + Causal EMA (alpha={best_alpha})", **ev6})

    abl_df = pd.DataFrame(ablation_rows)
    abl_df.to_csv(paper_dir / "ablation_study.csv", index=False, encoding="utf-8-sig")
    for _, r in abl_df.iterrows():
        print(
            f"  {r['variant']:36s} | comb_VUS={r['combined_vus_pr']:.4f} | "
            f"BestF1={r['combined_best_f1']:.4f} | p95_F1={r['clean_p95_f1']:.4f} | {r['top_driver']}"
        )

    best_bundle = {
        "best_pca_config": asdict(best_pca_cfg),
        "best_grud_config": asdict(best_grud_cfg),
        "best_grud_name": best_grud_name,
        "best_ensemble_config": asdict(final_ens_cfg),
        "track_b_validation_metrics": ev6,
        "track_b_mask_all_poor_metrics": ev_poor,
        "track_a_validation_metrics": ev_a,
    }
    save_json(best_bundle, paper_dir / "best_proposed_config.json")
    print(f"\nSaved best config & tuning artifacts under: {paper_dir}")


if __name__ == "__main__":
    main()
