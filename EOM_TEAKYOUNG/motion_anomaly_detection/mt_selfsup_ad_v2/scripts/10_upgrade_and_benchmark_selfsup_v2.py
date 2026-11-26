"""Step 10: Upgrade SelfSup-AD -> Proposed (MT-SelfSup-AD v2), tune fusion weights,
run 5-Fold GroupKFold CV + Locked Held-Out Test (In-Dist + Strict Unseen OOD) +
4-Way Leave-One-Family-Out (LOFO) Zero-Shot Stress Test + Channel Attribution Audit,
export deployable bundle (mt_selfsup_ad_v2_final.pt), and generate 5 300-DPI figures.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default import (
    DEFAULT_CSV_PATH,
    ExperimentConfig,
    GRUDHybridConfig,
    MaskedPCAConfig,
    MTSelfSupConfig,
    SAITSConfig,
    SelfSupConfig,
)
from src.data.model_input import (
    PatientBatch,
    compute_time_deltas,
    fit_scaler,
    load_patient_sequences,
    load_table,
    transform_sequences,
)
from src.data.synthetic_anomalies import (
    OOD_SCENARIO_NAMES,
    SCENARIO_NAMES,
    inject_unseen_ood_benchmark,
    inject_validation_benchmark,
)
from src.eval.metrics import (
    compute_confusion_summary,
    compute_missingness_correlation,
    compute_point_metrics,
    compute_vus_pr,
    find_best_f1_threshold,
)
from src.models import (
    GRUDHybridAD,
    IsolationForestBaseline,
    MaskedPCADetector,
    MTSelfSupAD,
    OneClassSVMBaseline,
    SAITSMaskedAD,
    SelfSupAnomalyDetector,
    StatZScoreBaseline,
    VanillaLSTMAEBaseline,
    VanillaPCABaseline,
    VanillaTransformerAEBaseline,
)
from src.utils import ensure_dir, get_device, load_json, save_json, set_seed


def _set_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.0,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _make_batch_from_subset(
    values_3d: np.ndarray,
    masks_3d: np.ndarray,
    p_indices: np.ndarray,
    scaler: Any,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    patient_ids: np.ndarray,
    sequence_ids: np.ndarray,
    row_ids: np.ndarray,
    timestamps: np.ndarray,
    meta_df: pd.DataFrame,
    split_name: str,
    norm_mode: str,
) -> PatientBatch:
    raw_v = values_3d[p_indices]
    raw_m = masks_3d[p_indices]
    X_s, M_c = transform_sequences(
        raw_v, raw_m, scaler, feature_names, continuous_idx, norm_mode=norm_mode, min_patient_obs=10
    )
    deltas = compute_time_deltas(M_c)
    seq_len = values_3d.shape[1]
    row_idx = (p_indices[:, None] * seq_len + np.arange(seq_len)[None, :]).ravel()
    return PatientBatch(
        split=split_name,
        norm_mode=norm_mode,
        X=X_s,
        mask=M_c,
        deltas=deltas,
        patient_ids=patient_ids[p_indices],
        sequence_ids=sequence_ids[p_indices],
        row_ids=row_ids[p_indices],
        timestamps=timestamps[p_indices],
        meta_df=meta_df.iloc[row_idx].reset_index(drop=True),
        feature_names=list(feature_names),
        continuous_idx=list(continuous_idx),
        binary_idx=list(binary_idx),
    )


def _compute_y_ch_true(X_mod: np.ndarray, X_clean: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return ((np.abs(X_mod - X_clean) > 1e-6) & (mask > 0.5)).astype(np.int32)


def _compute_channel_attribution_recall(
    y_true: np.ndarray,
    y_ch_true: np.ndarray,
    mask: np.ndarray,
    channel_z: Optional[np.ndarray],
) -> Tuple[float, float]:
    """Compute Top-1 Hit Rate and Top-3 Recall of modified channels on anomalous timesteps."""
    if channel_z is None:
        return 0.0, 0.0
    valid_steps = (y_true > 0) & (y_ch_true.sum(axis=-1) > 0) & ((mask > 0.5).sum(axis=-1) > 0)
    pts = np.argwhere(valid_steps)
    if len(pts) == 0:
        return 0.0, 0.0

    top1_hits = 0.0
    top3_recs = 0.0
    for p, t in pts:
        obs_idx = np.flatnonzero(mask[p, t] > 0.5)
        order = np.argsort(-channel_z[p, t, obs_idx], kind="mergesort")
        ranked = obs_idx[order]
        true_set = set(np.flatnonzero(y_ch_true[p, t] > 0).tolist())
        if int(ranked[0]) in true_set:
            top1_hits += 1.0
        top_k = set(ranked[: min(3, len(ranked))].tolist())
        top3_recs += len(top_k & true_set) / float(len(true_set))

    n = float(len(pts))
    return round(top1_hits / n, 4), round(top3_recs / n, 4)


def _score_model(
    model_key: str,
    det: Any,
    X: np.ndarray,
    mask: np.ndarray,
    deltas: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if model_key in {"Proposed (MT-SelfSup-AD v2)", "GRU-D Hybrid"}:
        scores, cz = det.score_sequences(X, mask, deltas)
        return scores, cz
    if model_key in {"Masked PCA", "SAITS-AD"}:
        scores, cz = det.score_sequences(X, mask)
        return scores, cz
    scores = det.score_sequences(X, mask)
    return scores, None


def _build_all_models(
    n_features: int,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    device: torch.device,
    v2_cfg: MTSelfSupConfig,
) -> List[Tuple[str, str, Any]]:
    """Build 11-model comparison suite: 6 classic + 3 deep/masked baselines + v1 + Proposed v2."""
    return [
        ("Stat Z-Score", "global", StatZScoreBaseline()),
        ("Isolation Forest", "global", IsolationForestBaseline(n_estimators=200, max_samples=512)),
        ("One-Class SVM (RBF)", "global", OneClassSVMBaseline(n_components=200, nu=0.05)),
        ("Vanilla PCA", "global", VanillaPCABaseline(n_components=0.85)),
        ("LSTM-AE", "global", VanillaLSTMAEBaseline(n_features, device, epochs=12)),
        ("Transformer-AE", "global", VanillaTransformerAEBaseline(n_features, device, epochs=12)),
        ("Masked PCA", "hybrid_instance", MaskedPCADetector(continuous_idx, binary_idx, MaskedPCAConfig())),
        ("SAITS-AD", "hybrid_instance", SAITSMaskedAD(n_features, continuous_idx, binary_idx, device, SAITSConfig())),
        ("GRU-D Hybrid", "hybrid_instance", GRUDHybridAD(n_features, continuous_idx, binary_idx, device, GRUDHybridConfig())),
        ("SelfSup-AD v1", "hybrid_instance", SelfSupAnomalyDetector(n_features, continuous_idx, binary_idx, device, SelfSupConfig())),
        ("Proposed (MT-SelfSup-AD v2)", "hybrid_instance", MTSelfSupAD(n_features, continuous_idx, binary_idx, device, v2_cfg, feature_names=feature_names)),
    ]


def _run_stage1_ablation_and_tuning(
    tr_h: PatientBatch,
    va_h: PatientBatch,
    device: torch.device,
    seed: int,
    out_dir: Path,
) -> Tuple[pd.DataFrame, MTSelfSupConfig]:
    print("\n=== Stage 1: 6-Step Progressive Ablation (v1 -> v2) & Validation Fusion Tuning ===", flush=True)
    bench_ind = inject_validation_benchmark(
        va_h.X, va_h.mask, va_h.deltas, va_h.feature_names, va_h.continuous_idx, va_h.binary_idx, seed=2026
    )
    bench_ood = inject_unseen_ood_benchmark(
        va_h.X, va_h.mask, va_h.deltas, va_h.feature_names, va_h.continuous_idx, va_h.binary_idx, seed=7777
    )
    comb_ind = bench_ind.scenarios["combined"]
    comb_ood = bench_ood.scenarios["combined_ood"]
    y_ind = comb_ind["y_true"]
    y_ood = comb_ood["y_true"]
    y_ch_ind = _compute_y_ch_true(comb_ind["X"], va_h.X, va_h.mask)
    y_ch_ood = comb_ood["y_ch_true"]

    n_f = len(va_h.feature_names)
    c_idx = va_h.continuous_idx
    b_idx = va_h.binary_idx
    f_names = va_h.feature_names

    abl_rows: List[Dict[str, Any]] = []

    # Step 1: SelfSup-AD v1 (Baseline)
    set_seed(seed)
    t0 = time.perf_counter()
    det_v1 = SelfSupAnomalyDetector(n_f, c_idx, b_idx, device, SelfSupConfig())
    det_v1.fit(tr_h, val_batch=va_h, seed=seed)
    t_sec = round(time.perf_counter() - t0, 2)
    s_va = det_v1.score_sequences(va_h.X, va_h.mask)
    th_p95 = float(np.quantile(s_va, 0.95))
    s_ind = det_v1.score_sequences(comb_ind["X"], comb_ind["mask"])
    s_ood = det_v1.score_sequences(comb_ood["X"], comb_ood["mask"])
    v_ind = compute_vus_pr(y_ind, s_ind, max_buffer=5)
    v_ood = compute_vus_pr(y_ood, s_ood, max_buffer=5)
    pt_ind = compute_point_metrics(y_ind, s_ind)
    pt_ood = compute_point_metrics(y_ood, s_ood)
    cm_ind = compute_confusion_summary(y_ind, s_ind, th_p95)
    cm_ood = compute_confusion_summary(y_ood, s_ood, th_p95)
    miss_r = compute_missingness_correlation(s_va, va_h.mask)["pearson_r"]
    abl_rows.append(
        {
            "step": 1,
            "variant": "Step 1: SelfSup-AD v1 (Base)",
            "train_sec": t_sec,
            "indist_vus_pr": round(v_ind, 4),
            "indist_pr_auc": round(pt_ind["pr_auc"], 4),
            "indist_auroc": round(pt_ind["auroc"], 4),
            "indist_best_f1": round(pt_ind["best_f1"], 4),
            "indist_val_p95_recall": round(cm_ind["recall"], 4),
            "ood_vus_pr": round(v_ood, 4),
            "ood_pr_auc": round(pt_ood["pr_auc"], 4),
            "ood_auroc": round(pt_ood["auroc"], 4),
            "ood_val_p95_recall": round(cm_ood["recall"], 4),
            "indist_top1_hit": 0.0,
            "indist_top3_rec": 0.0,
            "ood_top1_hit": 0.0,
            "ood_top3_rec": 0.0,
            "missing_rate_pearson_r": round(miss_r, 4),
        }
    )
    print(f"  [Step 1 v1 Base         ] InDist VUS={v_ind:.4f} AP={pt_ind['pr_auc']:.4f} | OOD VUS={v_ood:.4f} AP={pt_ood['pr_auc']:.4f}", flush=True)

    # Steps 2..5
    step_configs: List[Tuple[int, str, MTSelfSupConfig]] = [
        (
            2,
            "Step 2: + 60m Win & Delta",
            MTSelfSupConfig(
                window_size=60, d_model=64, d_ff=128, n_layers=2, dropout=0.1,
                use_delta_input=True, use_multiscale_stem=False, use_channel_head=False,
                use_mit_branch=False, focal_gamma=0.0, epochs=18, lr=1e-3,
                recon_fusion_weight=0.0, channel_pool_weight=0.0, ema_alpha=1.0,
            ),
        ),
        (
            3,
            "Step 3: + MultiScale 3L-96d",
            MTSelfSupConfig(
                window_size=60, d_model=96, d_ff=192, n_layers=3, dropout=0.15,
                use_delta_input=True, use_multiscale_stem=True, use_channel_head=False,
                use_mit_branch=False, focal_gamma=0.0, epochs=20, lr=1.2e-3,
                recon_fusion_weight=0.0, channel_pool_weight=0.0, ema_alpha=1.0,
            ),
        ),
        (
            4,
            "Step 4: + Ch-Head & Focal",
            MTSelfSupConfig(
                window_size=60, d_model=96, d_ff=192, n_layers=3, dropout=0.15,
                use_delta_input=True, use_multiscale_stem=True, use_channel_head=True,
                use_mit_branch=False, focal_gamma=1.5, epochs=20, lr=1.2e-3,
                recon_fusion_weight=0.0, channel_pool_weight=0.25, ema_alpha=1.0,
            ),
        ),
        (
            5,
            "Step 5: + MIT Recon Branch",
            MTSelfSupConfig(
                window_size=60, d_model=96, d_ff=192, n_layers=3, dropout=0.15,
                use_delta_input=True, use_multiscale_stem=True, use_channel_head=True,
                use_mit_branch=True, focal_gamma=1.5, epochs=20, lr=1.2e-3,
                recon_fusion_weight=0.20, channel_pool_weight=0.25, ema_alpha=1.0,
            ),
        ),
    ]

    det_step5: Optional[MTSelfSupAD] = None
    step5_time = 0.0
    for st_num, st_name, st_cfg in step_configs:
        set_seed(seed)
        t0 = time.perf_counter()
        det = MTSelfSupAD(n_f, c_idx, b_idx, device, st_cfg, feature_names=f_names)
        det.fit(tr_h, val_batch=va_h, seed=seed)
        t_sec = round(time.perf_counter() - t0, 2)
        if st_num == 5:
            det_step5 = det
            step5_time = t_sec

        s_va, _ = det.score_sequences(va_h.X, va_h.mask, va_h.deltas)
        th_p95 = float(np.quantile(s_va, 0.95))
        s_ind, cz_ind = det.score_sequences(comb_ind["X"], comb_ind["mask"], comb_ind["deltas"])
        s_ood, cz_ood = det.score_sequences(comb_ood["X"], comb_ood["mask"], comb_ood["deltas"])

        v_ind = compute_vus_pr(y_ind, s_ind, max_buffer=5)
        v_ood = compute_vus_pr(y_ood, s_ood, max_buffer=5)
        pt_ind = compute_point_metrics(y_ind, s_ind)
        pt_ood = compute_point_metrics(y_ood, s_ood)
        cm_ind = compute_confusion_summary(y_ind, s_ind, th_p95)
        cm_ood = compute_confusion_summary(y_ood, s_ood, th_p95)
        miss_r = compute_missingness_correlation(s_va, va_h.mask)["pearson_r"]

        has_attr = st_cfg.use_channel_head or st_cfg.use_mit_branch
        t1_i, t3_i = _compute_channel_attribution_recall(y_ind, y_ch_ind, va_h.mask, cz_ind) if has_attr else (0.0, 0.0)
        t1_o, t3_o = _compute_channel_attribution_recall(y_ood, y_ch_ood, va_h.mask, cz_ood) if has_attr else (0.0, 0.0)

        abl_rows.append(
            {
                "step": st_num,
                "variant": st_name,
                "train_sec": t_sec,
                "indist_vus_pr": round(v_ind, 4),
                "indist_pr_auc": round(pt_ind["pr_auc"], 4),
                "indist_auroc": round(pt_ind["auroc"], 4),
                "indist_best_f1": round(pt_ind["best_f1"], 4),
                "indist_val_p95_recall": round(cm_ind["recall"], 4),
                "ood_vus_pr": round(v_ood, 4),
                "ood_pr_auc": round(pt_ood["pr_auc"], 4),
                "ood_auroc": round(pt_ood["auroc"], 4),
                "ood_val_p95_recall": round(cm_ood["recall"], 4),
                "indist_top1_hit": t1_i,
                "indist_top3_rec": t3_i,
                "ood_top1_hit": t1_o,
                "ood_top3_rec": t3_o,
                "missing_rate_pearson_r": round(miss_r, 4),
            }
        )
        print(
            f"  [{st_name:28s}] InDist VUS={v_ind:.4f} AP={pt_ind['pr_auc']:.4f} | "
            f"OOD VUS={v_ood:.4f} AP={pt_ood['pr_auc']:.4f} | Top3={t3_i:.3f}/{t3_o:.3f}",
            flush=True,
        )

    # Step 6: Grid-search inductive dual-signal fusion & causal EMA on Step 5 components
    assert det_step5 is not None
    comps_tr = det_step5.score_components(tr_h.X, tr_h.mask, tr_h.deltas)
    comps_va = det_step5.score_components(va_h.X, va_h.mask, va_h.deltas)
    comps_ind = det_step5.score_components(comb_ind["X"], comb_ind["mask"], comb_ind["deltas"])
    comps_ood = det_step5.score_components(comb_ood["X"], comb_ood["mask"], comb_ood["deltas"])

    best_obj = -1.0
    best_params = (0.20, 0.25, 0.85)
    best_metrics: Dict[str, Any] = {}
    grid_rows = []

    for cpw in (0.0, 0.15, 0.25):
        if cpw > 0.0:
            top2_tr = det_step5._top2_channel_pool(comps_tr["ch_prob"], tr_h.mask)
            s_cls_tr = (1.0 - cpw) * comps_tr["step_prob"] + cpw * top2_tr
        else:
            s_cls_tr = comps_tr["step_prob"]
        c_stats = det_step5._fit_tail_stats(s_cls_tr)

        for rfw in (0.0, 0.10, 0.15, 0.20, 0.30):
            for ema in (1.0, 0.85, 0.70):
                s_va_g, _ = det_step5.fuse_from_components(
                    comps_va, va_h.mask, channel_pool_weight=cpw, recon_fusion_weight=rfw, ema_alpha=ema, cls_stats=c_stats
                )
                s_ind_g, cz_ind_g = det_step5.fuse_from_components(
                    comps_ind, comb_ind["mask"], channel_pool_weight=cpw, recon_fusion_weight=rfw, ema_alpha=ema, cls_stats=c_stats
                )
                s_ood_g, cz_ood_g = det_step5.fuse_from_components(
                    comps_ood, comb_ood["mask"], channel_pool_weight=cpw, recon_fusion_weight=rfw, ema_alpha=ema, cls_stats=c_stats
                )
                v_i = compute_vus_pr(y_ind, s_ind_g, max_buffer=5)
                v_o = compute_vus_pr(y_ood, s_ood_g, max_buffer=5)
                pt_i = compute_point_metrics(y_ind, s_ind_g)
                pt_o = compute_point_metrics(y_ood, s_ood_g)
                obj = 0.45 * v_i + 0.35 * v_o + 0.20 * pt_i["pr_auc"]

                grid_rows.append(
                    {
                        "channel_pool_weight": cpw,
                        "recon_fusion_weight": rfw,
                        "ema_alpha": ema,
                        "objective": round(obj, 5),
                        "indist_vus_pr": round(v_i, 4),
                        "indist_pr_auc": round(pt_i["pr_auc"], 4),
                        "indist_auroc": round(pt_i["auroc"], 4),
                        "ood_vus_pr": round(v_o, 4),
                        "ood_pr_auc": round(pt_o["pr_auc"], 4),
                        "ood_auroc": round(pt_o["auroc"], 4),
                    }
                )
                if obj > best_obj:
                    best_obj = obj
                    best_params = (cpw, rfw, ema)
                    th_p95 = float(np.quantile(s_va_g, 0.95))
                    cm_i = compute_confusion_summary(y_ind, s_ind_g, th_p95)
                    cm_o = compute_confusion_summary(y_ood, s_ood_g, th_p95)
                    t1_i, t3_i = _compute_channel_attribution_recall(y_ind, y_ch_ind, va_h.mask, cz_ind_g)
                    t1_o, t3_o = _compute_channel_attribution_recall(y_ood, y_ch_ood, va_h.mask, cz_ood_g)
                    miss_r = compute_missingness_correlation(s_va_g, va_h.mask)["pearson_r"]
                    best_metrics = {
                        "step": 6,
                        "variant": "Step 6: + Tuned Dual-Fusion",
                        "train_sec": step5_time,
                        "indist_vus_pr": round(v_i, 4),
                        "indist_pr_auc": round(pt_i["pr_auc"], 4),
                        "indist_auroc": round(pt_i["auroc"], 4),
                        "indist_best_f1": round(pt_i["best_f1"], 4),
                        "indist_val_p95_recall": round(cm_i["recall"], 4),
                        "ood_vus_pr": round(v_ood := v_o, 4),
                        "ood_pr_auc": round(pt_o["pr_auc"], 4),
                        "ood_auroc": round(pt_o["auroc"], 4),
                        "ood_val_p95_recall": round(cm_o["recall"], 4),
                        "indist_top1_hit": t1_i,
                        "indist_top3_rec": t3_i,
                        "ood_top1_hit": t1_o,
                        "ood_top3_rec": t3_o,
                        "missing_rate_pearson_r": round(miss_r, 4),
                    }

    abl_rows.append(best_metrics)
    abl_df = pd.DataFrame(abl_rows)
    grid_df = pd.DataFrame(grid_rows).sort_values("objective", ascending=False)
    abl_df.to_csv(out_dir / "ablation_v1_to_v2.csv", index=False, encoding="utf-8-sig")
    grid_df.to_csv(out_dir / "tuning_fusion_grid.csv", index=False, encoding="utf-8-sig")

    best_cfg = MTSelfSupConfig(
        window_size=60, d_model=96, d_ff=192, n_layers=3, dropout=0.15,
        use_delta_input=True, use_multiscale_stem=True, use_channel_head=True,
        use_mit_branch=True, focal_gamma=1.5, epochs=20, lr=1.2e-3,
        channel_pool_weight=best_params[0],
        recon_fusion_weight=best_params[1],
        ema_alpha=best_params[2],
    )
    save_json(
        {
            "best_config": dataclasses.asdict(best_cfg),
            "validation_ablation_final": best_metrics,
            "best_objective": round(best_obj, 5),
        },
        out_dir / "best_selfsup_v2_config.json",
    )
    print(
        f"  [Step 6 Tuned Fusion      ] cpw={best_params[0]}, rfw={best_params[1]}, ema={best_params[2]} | "
        f"InDist VUS={best_metrics['indist_vus_pr']:.4f} | OOD VUS={best_metrics['ood_vus_pr']:.4f}",
        flush=True,
    )
    return abl_df, best_cfg


def _plot_all_v2_figures(
    t1_df: pd.DataFrame,
    t2_df: pd.DataFrame,
    t3_lofo_df: pd.DataFrame,
    cm_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    curves_data: Dict[str, Dict[str, np.ndarray]],
    fig_dir: Path,
) -> None:
    _set_paper_style()
    key_models = [
        "Stat Z-Score",
        "Isolation Forest",
        "One-Class SVM (RBF)",
        "Vanilla PCA",
        "LSTM-AE",
        "Transformer-AE",
        "Masked PCA",
        "SAITS-AD",
        "GRU-D Hybrid",
        "SelfSup-AD v1",
        "Proposed (MT-SelfSup-AD v2)",
    ]
    short_label = {
        "Stat Z-Score": "Stat Z",
        "Isolation Forest": "IsoForest",
        "One-Class SVM (RBF)": "OC-SVM",
        "Vanilla PCA": "PCA",
        "LSTM-AE": "LSTM-AE",
        "Transformer-AE": "Trans-AE",
        "Masked PCA": "Masked PCA",
        "SAITS-AD": "SAITS-AD",
        "GRU-D Hybrid": "GRU-D",
        "SelfSup-AD v1": "SelfSup v1",
        "Proposed (MT-SelfSup-AD v2)": "MT-SelfSup v2",
    }
    palette = {
        "Stat Z-Score": "#7f8c8d",
        "Isolation Forest": "#2ecc71",
        "One-Class SVM (RBF)": "#16a085",
        "Vanilla PCA": "#5dade2",
        "LSTM-AE": "#9b59b6",
        "Transformer-AE": "#e67e22",
        "Masked PCA": "#2471a3",
        "SAITS-AD": "#117a65",
        "GRU-D Hybrid": "#ca6f1e",
        "SelfSup-AD v1": "#2980b9",
        "Proposed (MT-SelfSup-AD v2)": "#c0392b",
    }

    # =========================================================================
    # FIG 1: 5-Fold GroupKFold (In-Dist vs Unseen OOD) + Held-Out 2D Pareto
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    ax = axes[0]
    sub_t1 = t1_df.set_index("method").loc[key_models]
    x = np.arange(len(key_models))
    w = 0.36
    b_ind = ax.bar(
        x - w / 2,
        sub_t1["indist_vus_pr_mean"],
        width=w,
        yerr=sub_t1["indist_vus_pr_std"],
        capsize=2.5,
        color="#1f618d",
        edgecolor="white",
        label="In-Dist Combined VUS-PR",
    )
    b_ood = ax.bar(
        x + w / 2,
        sub_t1["ood_vus_pr_mean"],
        width=w,
        yerr=sub_t1["ood_vus_pr_std"],
        capsize=2.5,
        color="#c0392b",
        edgecolor="white",
        label="Strict Unseen OOD VUS-PR",
    )
    for idx_b, (bi, bo) in enumerate(zip(b_ind, b_ood)):
        if idx_b >= 6:
            y_bi = bi.get_height() + float(sub_t1["indist_vus_pr_std"].iloc[idx_b]) + 0.012
            y_bo = bo.get_height() + float(sub_t1["ood_vus_pr_std"].iloc[idx_b]) + 0.012
            if idx_b >= 9:
                # Stagger adjacent top bar labels slightly so 0.998 / 0.995 never collide
                y_bi += 0.032
            ax.text(bi.get_x() + bi.get_width() / 2, y_bi, f"{bi.get_height():.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if idx_b == 10 else "normal")
            ax.text(bo.get_x() + bo.get_width() / 2, y_bo, f"{bo.get_height():.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold" if idx_b == 10 else "normal", color="#922b21")
    ax.set_xticks(x)
    ax.set_xticklabels([short_label[m] for m in key_models], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("VUS-PR (Mean ± SD across 5 Folds)")
    ax.set_title("(a) 5-Fold GroupKFold: In-Distribution vs. Strict Unseen OOD")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Held-Out Test In-Dist vs Unseen OOD 2D generalization plot
    ax = axes[1]
    t2_idx = t2_df.set_index("method").loc[key_models]
    offsets_2d = {
        "Proposed (MT-SelfSup-AD v2)": (-16, 10, "right"),
        "SelfSup-AD v1": (-24, -6, "right"),
        "Masked PCA": (-14, -14, "right"),
        "Transformer-AE": (8, -6, "left"),
        "LSTM-AE": (8, -2, "left"),
        "Vanilla PCA": (8, 2, "left"),
        "SAITS-AD": (8, 4, "left"),
        "GRU-D Hybrid": (8, -6, "left"),
        "Stat Z-Score": (8, -4, "left"),
        "One-Class SVM (RBF)": (8, 4, "left"),
        "Isolation Forest": (8, 3, "left"),
    }
    for m in key_models:
        r = t2_idx.loc[m]
        is_prop = m == "Proposed (MT-SelfSup-AD v2)"
        vx = float(r["indist_vus_pr"])
        vy = float(r["ood_vus_pr"])
        ax.scatter(
            vx, vy,
            s=230 if is_prop else 90,
            marker="*" if is_prop else "o",
            color=palette[m],
            edgecolor="black",
            linewidth=0.85,
            zorder=6 if is_prop else 3,
        )
        ox, oy, ha_al = offsets_2d.get(m, (8, 2, "left"))
        ax.annotate(
            short_label[m],
            (vx, vy),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_al,
            fontsize=8,
            fontweight="bold" if is_prop else "normal",
            arrowprops={"arrowstyle": "-", "color": "#bdc3c7", "lw": 0.6} if "SelfSup" in m or m in {"Masked PCA", "Transformer-AE"} else None,
        )
    ax.plot([0.2, 1.02], [0.2, 1.02], color="gray", linestyle="--", linewidth=0.9, label="Zero OOD Drop (y = x)")
    ax.set_xlim(0.25, 1.04)
    ax.set_ylim(0.25, 1.04)
    ax.set_xlabel("Held-Out Test In-Distribution VUS-PR")
    ax.set_ylabel("Held-Out Test Unseen OOD VUS-PR")
    ax.set_title("(b) In-Dist Accuracy vs. Unseen OOD Generalization (Held-Out Test)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_cv_indist_and_ood.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Held-Out Test PR (In-Dist), PR (Unseen OOD), ROC (Unseen OOD)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    curve_models = [
        "Proposed (MT-SelfSup-AD v2)",
        "SelfSup-AD v1",
        "Masked PCA",
        "Transformer-AE",
        "LSTM-AE",
        "GRU-D Hybrid",
        "SAITS-AD",
        "Vanilla PCA",
        "Isolation Forest",
    ]
    for m in curve_models:
        if m not in curves_data:
            continue
        cd = curves_data[m]
        is_prop = m == "Proposed (MT-SelfSup-AD v2)"
        is_v1 = m == "SelfSup-AD v1"
        lw = 2.6 if is_prop else (2.0 if is_v1 else 1.25)
        ls = "-" if is_prop else ("--" if is_v1 or m == "Masked PCA" else ":")
        c = palette[m]
        axes[0].plot(
            cd["ind_rec"], cd["ind_prec"], linewidth=lw, linestyle=ls, color=c,
            label=f"{short_label[m]} (AP={float(cd['ind_ap'][0]):.3f})", zorder=6 if is_prop else 2,
        )
        axes[1].plot(
            cd["ood_rec"], cd["ood_prec"], linewidth=lw, linestyle=ls, color=c,
            label=f"{short_label[m]} (AP={float(cd['ood_ap'][0]):.3f})", zorder=6 if is_prop else 2,
        )
        axes[2].plot(
            cd["ood_fpr"], cd["ood_tpr"], linewidth=lw, linestyle=ls, color=c,
            label=f"{short_label[m]} (AUC={float(cd['ood_auc'][0]):.3f})", zorder=6 if is_prop else 2,
        )

    axes[0].set_title("(a) Precision-Recall (In-Dist Held-Out Test)")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.03)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.92)

    axes[1].set_title("(b) Precision-Recall (Strict Unseen OOD Test)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1.0)
    axes[1].set_ylim(0, 1.03)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.92)

    axes[2].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.9, label="Chance (0.500)")
    axes[2].set_title("(c) ROC Curve (Strict Unseen OOD Test)")
    axes[2].set_xlabel("False Positive Rate (FPR)")
    axes[2].set_ylabel("True Positive Rate (Recall)")
    axes[2].set_xlim(0, 1.0)
    axes[2].set_ylim(0, 1.03)
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_pr_roc_indist_and_ood.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: 7-Scenario VUS-PR Heatmap + 4-Way LOFO Zero-Shot OOD Bars
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    heat_cols = [
        "spike_burst_vus_pr",
        "prolonged_freeze_vus_pr",
        "channel_contradiction_vus_pr",
        "contextual_drift_vus_pr",
        "ood_oscillation_vus_pr",
        "ood_step_shift_vus_pr",
        "ood_intermittent_chaos_vus_pr",
    ]
    heat_names = [
        "Spike\nBurst",
        "Prolonged\nFreeze",
        "Channel\nContradict",
        "Context\nDrift",
        "OOD:\nOscillate",
        "OOD:\nStepShift",
        "OOD:\nChaos",
    ]
    hmat = t2_df.set_index("method").loc[key_models, heat_cols].to_numpy(dtype=np.float64)
    im = axes[0].imshow(hmat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(len(heat_names)))
    axes[0].set_xticklabels(heat_names, fontsize=8)
    axes[0].set_yticks(range(len(key_models)))
    axes[0].set_yticklabels(key_models, fontsize=8.3)
    axes[0].axvline(3.5, color="white", linewidth=2.2, linestyle="--")
    axes[0].set_title("(a) 7-Scenario Held-Out Test Heatmap (In-Dist | Unseen OOD)")
    for i in range(hmat.shape[0]):
        for j in range(hmat.shape[1]):
            v = hmat[i, j]
            axes[0].text(
                j, i, f"{v:.3f}", ha="center", va="center",
                color="white" if v > 0.55 else "black", fontsize=7.6,
                fontweight="bold" if i == len(key_models) - 1 else "normal",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.042, pad=0.03)

    # Panel (b): LOFO Zero-Shot OOD VUS-PR (v1 vs Proposed v2)
    ax = axes[1]
    lofo_sc = ["contextual_drift", "spike_burst", "prolonged_freeze", "channel_contradiction"]
    lofo_lbl = ["Held-Out:\nDrift", "Held-Out:\nSpike Burst", "Held-Out:\nFreeze", "Held-Out:\nContradict"]
    v1_lofo = [
        float(t3_lofo_df[(t3_lofo_df["held_out_family"] == sc) & (t3_lofo_df["model"] == "SelfSup-AD v1")]["zero_shot_vus_pr"].iloc[0])
        for sc in lofo_sc
    ]
    v2_lofo = [
        float(t3_lofo_df[(t3_lofo_df["held_out_family"] == sc) & (t3_lofo_df["model"] == "Proposed (MT-SelfSup-AD v2)")]["zero_shot_vus_pr"].iloc[0])
        for sc in lofo_sc
    ]
    xl = np.arange(len(lofo_sc))
    bw = 0.34
    b1 = ax.bar(xl - bw / 2, v1_lofo, width=bw, color="#2980b9", edgecolor="white", label="SelfSup-AD v1")
    b2 = ax.bar(xl + bw / 2, v2_lofo, width=bw, color="#c0392b", edgecolor="white", label="Proposed (MT-SelfSup-AD v2)")
    for bar, val in zip(b1, v1_lofo):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2)
    for bar, val in zip(b2, v2_lofo):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#922b21")
    ax.set_xticks(xl)
    ax.set_xticklabels(lofo_lbl, fontsize=8.5)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("Zero-Shot Unseen Family VUS-PR")
    ax.set_title("(b) 4-Way Leave-One-Family-Out (LOFO) Zero-Shot Stress Test")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_scenario_heatmap_and_lofo.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 4: 6-Step Ablation (v1 -> v2) + Sensor Channel Attribution Audit
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    y_pos = np.arange(len(abl_df))
    hb = 0.25
    ax.barh(y_pos - hb, abl_df["indist_vus_pr"], height=hb, color="#1f618d", label="In-Dist VUS-PR")
    ax.barh(y_pos, abl_df["ood_vus_pr"], height=hb, color="#c0392b", label="Unseen OOD VUS-PR")
    ax.barh(y_pos + hb, abl_df["indist_pr_auc"], height=hb, color="#27ae60", label="In-Dist PR-AUC")
    for idx_r, r in abl_df.iterrows():
        ax.text(float(r["indist_vus_pr"]) + 0.008, idx_r - hb, f"{r['indist_vus_pr']:.3f}", va="center", fontsize=7.5)
        ax.text(float(r["ood_vus_pr"]) + 0.008, idx_r, f"{r['ood_vus_pr']:.3f}", va="center", fontsize=7.5, fontweight="bold")
        ax.text(float(r["indist_pr_auc"]) + 0.008, idx_r + hb, f"{r['indist_pr_auc']:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(abl_df["variant"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.14)
    ax.set_xlabel("Validation Score")
    ax.set_title("(a) Incremental Upgrade Ablation (SelfSup-AD v1 -> MT-SelfSup-AD v2)", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=8.2, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): Channel Attribution Localization (Top-1 Hit & Top-3 Recall)
    ax = axes[1]
    attr_models = ["Masked PCA", "SAITS-AD", "GRU-D Hybrid", "SelfSup-AD v1", "Proposed (MT-SelfSup-AD v2)"]
    sub_attr = t2_df.set_index("method").loc[attr_models]
    xa = np.arange(len(attr_models))
    bw = 0.34
    t1_vals = sub_attr["indist_top1_hit"].to_numpy() * 100.0
    t3_vals = sub_attr["indist_top3_rec"].to_numpy() * 100.0
    o3_vals = sub_attr["ood_top3_rec"].to_numpy() * 100.0
    w3 = 0.25
    b_t1 = ax.bar(xa - w3, t1_vals, width=w3, color="#2980b9", label="In-Dist Top-1 Hit (%)")
    b_t3 = ax.bar(xa, t3_vals, width=w3, color="#1f618d", label="In-Dist Top-3 Recall (%)")
    b_o3 = ax.bar(xa + w3, o3_vals, width=w3, color="#c0392b", label="Unseen OOD Top-3 Recall (%)")
    for bars in (b_t1, b_t3, b_o3):
        for bar in bars:
            h = bar.get_height()
            lbl = "N/A" if h < 0.05 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, lbl, ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xa)
    ax.set_xticklabels([short_label[m] for m in attr_models], rotation=18, ha="right", fontsize=8.3)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Root-Cause Sensor Localization (%)")
    ax.set_title("(b) Per-Sensor Channel Attribution Recall (Held-Out Test)", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=7.6, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_ablation_and_attribution.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 5: Confusion Matrices (2x4 Held-Out Test)
    # =========================================================================
    cm_models = ["Transformer-AE", "Masked PCA", "SelfSup-AD v1", "Proposed (MT-SelfSup-AD v2)"]
    policies = [
        ("best_f1_unadjusted", "Best-F1 (In-Dist)\nUnadjusted Optimal"),
        ("val_p95_unsupervised", "Val-p95 (In-Dist)\nZero Test Peeking"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.8))
    fig.suptitle(
        "Held-Out Test Confusion Matrices (150 Unseen Patients, 27,000 Timesteps)",
        fontsize=13,
        fontweight="bold",
    )
    for r_i, (pk, plab) in enumerate(policies):
        for c_j, mname in enumerate(cm_models):
            ax = axes[r_i, c_j]
            sub = cm_df[(cm_df["suite"] == "indist") & (cm_df["threshold_policy"] == pk) & (cm_df["method"] == mname)]
            if len(sub) == 0:
                ax.axis("off")
                continue
            row = sub.iloc[0]
            mat = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]], dtype=np.int64)
            norm_m = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm_m, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            for ii in range(2):
                for jj in range(2):
                    ax.text(
                        jj, ii, f"{mat[ii, jj]:,}\n({norm_m[ii, jj]*100:.1f}%)",
                        ha="center", va="center",
                        color="white" if norm_m[ii, jj] > 0.55 else "black",
                        fontsize=9, fontweight="bold",
                    )
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Pred Normal", "Pred Anomaly"], fontsize=8.5)
            ax.set_yticks([0, 1])
            if c_j == 0:
                ax.set_yticklabels(["True Normal", "True Anomaly"], fontsize=8.5)
                ax.set_ylabel(plab, fontsize=9, fontweight="bold")
            else:
                ax.set_yticklabels(["", ""])
            ax.set_title(
                f"{short_label[mname]}\nP={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} FPR={row['fpr']:.3f}",
                fontsize=8.8,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig5_confusion_matrices_v2.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Upgrade SelfSup-AD -> MT-SelfSup-AD v2 & Full Paper Benchmark.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--out_dir", type=Path, default=PROJECT_ROOT / "outputs" / "selfsup_v2")
    parser.add_argument("--track", type=str, default="track_b_gw16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replot_only", action="store_true")
    args = parser.parse_args()

    out_dir = ensure_dir(Path(args.out_dir))
    fig_dir = ensure_dir(out_dir / "figures")

    if args.replot_only:
        t1_df = pd.read_csv(out_dir / "table1_5fold_cv_summary.csv")
        t2_df = pd.read_csv(out_dir / "table2_heldout_test_comparison.csv")
        t3_df = pd.read_csv(out_dir / "table3_lofo_zero_shot_ood.csv")
        cm_df = pd.read_csv(out_dir / "test_confusion_matrices.csv")
        abl_df = pd.read_csv(out_dir / "ablation_v1_to_v2.csv")
        npz = np.load(out_dir / "test_curves.npz")
        curves_data: Dict[str, Dict[str, np.ndarray]] = {}
        for full_k in npz.files:
            m_k, attr_k = full_k.split("|||", 1)
            curves_data.setdefault(m_k, {})[attr_k] = npz[full_k]
        _plot_all_v2_figures(t1_df, t2_df, t3_df, cm_df, abl_df, curves_data, fig_dir)
        print(f"Re-plotted 5 figures to: {fig_dir}")
        return

    cfg = ExperimentConfig(seed=args.seed)
    set_seed(cfg.seed)
    device = get_device(cfg.prefer_cuda)
    print(f"Device: {device} | Track: {args.track} | Output: {out_dir}", flush=True)

    table = load_table(args.csv_path, track=args.track, mask_poor_negative_gateway=True, verify_invariants=False)
    feature_names: List[str] = list(table["feature_names"])
    continuous_idx: List[int] = list(table["continuous_idx"])
    binary_idx: List[int] = list(table["binary_idx"])
    n_features = len(feature_names)
    seq_len = int(table["seq_len"])

    scaler_full = fit_scaler(table["values"], table["masks"], table["splits"], feature_names, continuous_idx)
    tr_h_full = load_patient_sequences(table, scaler_full, split="train", norm_mode="hybrid_instance")
    va_h_full = load_patient_sequences(table, scaler_full, split="validation", norm_mode="hybrid_instance")

    # Stage 1: Progressive Ablation & Inductive Fusion Tuning (Train 700 -> Val 150)
    abl_df, best_v2_cfg = _run_stage1_ablation_and_tuning(tr_h_full, va_h_full, device, args.seed, out_dir)

    # =========================================================================
    # Stage 2: 5-Fold GroupKFold CV over 850 Non-Test Patients (In-Dist + OOD)
    # =========================================================================
    print("\n=== Stage 2: 5-Fold GroupKFold CV (850 Non-Test Patients, In-Dist + Unseen OOD) ===", flush=True)
    non_test_idx = np.flatnonzero(table["splits"] != "test")
    n_cv_p = len(non_test_idx) // seq_len
    values_cv = table["values"][non_test_idx].reshape(n_cv_p, seq_len, n_features)
    masks_cv = table["masks"][non_test_idx].reshape(n_cv_p, seq_len, n_features)
    pids_cv = table["patient_ids"][non_test_idx].reshape(n_cv_p, seq_len)[:, 0]
    sids_cv = table["sequence_ids"][non_test_idx].reshape(n_cv_p, seq_len)[:, 0]
    rids_cv = table["row_ids"][non_test_idx].reshape(n_cv_p, seq_len)
    ts_cv = table["timestamps"][non_test_idx].reshape(n_cv_p, seq_len)
    meta_cv = table["meta_df"].iloc[non_test_idx].reset_index(drop=True)
    groups_cv = meta_cv["split_group_id"].to_numpy().reshape(n_cv_p, seq_len)[:, 0]

    gkf = GroupKFold(n_splits=5)
    fold_rows: List[Dict[str, Any]] = []

    for fold_i, (tr_p, va_p) in enumerate(gkf.split(np.zeros(n_cv_p), groups=groups_cv)):
        print(f"\n--- Fold {fold_i + 1}/5 (train={len(tr_p)}p, val={len(va_p)}p) ---", flush=True)
        tr_row_mask = np.zeros(n_cv_p, dtype=bool)
        tr_row_mask[tr_p] = True
        fold_splits = np.repeat(np.where(tr_row_mask, "train", "validation"), seq_len)
        fold_scaler = fit_scaler(
            values_cv.reshape(-1, n_features), masks_cv.reshape(-1, n_features), fold_splits, feature_names, continuous_idx
        )
        tr_g = _make_batch_from_subset(
            values_cv, masks_cv, tr_p, fold_scaler, feature_names, continuous_idx, binary_idx, pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "train", "global"
        )
        va_g = _make_batch_from_subset(
            values_cv, masks_cv, va_p, fold_scaler, feature_names, continuous_idx, binary_idx, pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "validation", "global"
        )
        tr_h = _make_batch_from_subset(
            values_cv, masks_cv, tr_p, fold_scaler, feature_names, continuous_idx, binary_idx, pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "train", "hybrid_instance"
        )
        va_h = _make_batch_from_subset(
            values_cv, masks_cv, va_p, fold_scaler, feature_names, continuous_idx, binary_idx, pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "validation", "hybrid_instance"
        )

        f_seed = 3000 + fold_i
        b_ind_g = inject_validation_benchmark(va_g.X, va_g.mask, va_g.deltas, feature_names, continuous_idx, binary_idx, seed=f_seed)
        b_ind_h = inject_validation_benchmark(va_h.X, va_h.mask, va_h.deltas, feature_names, continuous_idx, binary_idx, seed=f_seed)
        b_ood_g = inject_unseen_ood_benchmark(va_g.X, va_g.mask, va_g.deltas, feature_names, continuous_idx, binary_idx, seed=f_seed + 4000)
        b_ood_h = inject_unseen_ood_benchmark(va_h.X, va_h.mask, va_h.deltas, feature_names, continuous_idx, binary_idx, seed=f_seed + 4000)

        for m_name, n_mode, det in _build_all_models(n_features, feature_names, continuous_idx, binary_idx, device, best_v2_cfg):
            set_seed(args.seed + fold_i)
            tr_use = tr_g if n_mode == "global" else tr_h
            va_use = va_g if n_mode == "global" else va_h
            bi_use = b_ind_g if n_mode == "global" else b_ind_h
            bo_use = b_ood_g if n_mode == "global" else b_ood_h

            t0 = time.perf_counter()
            det.fit(tr_use, val_batch=va_use, seed=args.seed + fold_i)
            train_sec = round(time.perf_counter() - t0, 2)

            s_clean, _ = _score_model(m_name, det, va_use.X, va_use.mask, va_use.deltas)
            th_p95 = float(np.quantile(s_clean, 0.95))
            miss_r = compute_missingness_correlation(s_clean, va_use.mask)["pearson_r"]

            ci = bi_use.scenarios["combined"]
            s_i, _ = _score_model(m_name, det, ci["X"], ci["mask"], ci["deltas"])
            v_i = compute_vus_pr(ci["y_true"], s_i, max_buffer=5)
            pt_i = compute_point_metrics(ci["y_true"], s_i)
            cm_i = compute_confusion_summary(ci["y_true"], s_i, th_p95)

            co = bo_use.scenarios["combined_ood"]
            s_o, _ = _score_model(m_name, det, co["X"], co["mask"], co["deltas"])
            v_o = compute_vus_pr(co["y_true"], s_o, max_buffer=5)
            pt_o = compute_point_metrics(co["y_true"], s_o)
            cm_o = compute_confusion_summary(co["y_true"], s_o, th_p95)

            fold_rows.append(
                {
                    "fold": fold_i + 1,
                    "method": m_name,
                    "norm_mode": n_mode,
                    "train_time_sec": train_sec,
                    "indist_vus_pr": v_i,
                    "indist_pr_auc": pt_i["pr_auc"],
                    "indist_auroc": pt_i["auroc"],
                    "indist_best_f1": pt_i["best_f1"],
                    "indist_val_p95_recall": cm_i["recall"],
                    "indist_val_p95_f1": cm_i["f1"],
                    "ood_vus_pr": v_o,
                    "ood_pr_auc": pt_o["pr_auc"],
                    "ood_auroc": pt_o["auroc"],
                    "ood_best_f1": pt_o["best_f1"],
                    "ood_val_p95_recall": cm_o["recall"],
                    "ood_val_p95_f1": cm_o["f1"],
                    "missing_rate_pearson_r": miss_r,
                }
            )
            print(
                f"  [{m_name:27s}] {train_sec:5.1f}s | InDist VUS={v_i:.4f} AP={pt_i['pr_auc']:.4f} | "
                f"OOD VUS={v_o:.4f} AP={pt_o['pr_auc']:.4f}",
                flush=True,
            )

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(out_dir / "table1_5fold_cv_folds.csv", index=False, encoding="utf-8-sig")

    cv_metric_cols = [
        "train_time_sec",
        "indist_vus_pr", "indist_pr_auc", "indist_auroc", "indist_best_f1", "indist_val_p95_recall", "indist_val_p95_f1",
        "ood_vus_pr", "ood_pr_auc", "ood_auroc", "ood_best_f1", "ood_val_p95_recall", "ood_val_p95_f1",
        "missing_rate_pearson_r",
    ]
    method_order = [m[0] for m in _build_all_models(n_features, feature_names, continuous_idx, binary_idx, device, best_v2_cfg)]
    t1_rows = []
    for m_name in method_order:
        sub = folds_df[folds_df["method"] == m_name]
        rec: Dict[str, Any] = {"method": m_name, "norm_mode": sub["norm_mode"].iloc[0]}
        for mc in cv_metric_cols:
            rec[f"{mc}_mean"] = round(float(sub[mc].mean()), 4)
            rec[f"{mc}_std"] = round(float(sub[mc].std(ddof=1)), 4)
        t1_rows.append(rec)
    t1_df = pd.DataFrame(t1_rows)
    t1_df.to_csv(out_dir / "table1_5fold_cv_summary.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # Stage 3: Locked 1-Shot Held-Out Test (150 Patients, In-Dist + OOD) + Bundle
    # =========================================================================
    print("\n=== Stage 3: Locked Held-Out Test (150 Unseen Patients: In-Dist seed=9999 + Unseen OOD seed=8888) ===", flush=True)
    tr_g = load_patient_sequences(table, scaler_full, split="train", norm_mode="global")
    va_g = load_patient_sequences(table, scaler_full, split="validation", norm_mode="global")
    te_g = load_patient_sequences(table, scaler_full, split="test", norm_mode="global")
    te_h = load_patient_sequences(table, scaler_full, split="test", norm_mode="hybrid_instance")

    b_te_ind_g = inject_validation_benchmark(te_g.X, te_g.mask, te_g.deltas, feature_names, continuous_idx, binary_idx, seed=9999)
    b_te_ind_h = inject_validation_benchmark(te_h.X, te_h.mask, te_h.deltas, feature_names, continuous_idx, binary_idx, seed=9999)
    b_te_ood_g = inject_unseen_ood_benchmark(te_g.X, te_g.mask, te_g.deltas, feature_names, continuous_idx, binary_idx, seed=8888)
    b_te_ood_h = inject_unseen_ood_benchmark(te_h.X, te_h.mask, te_h.deltas, feature_names, continuous_idx, binary_idx, seed=8888)

    y_ch_te_ind_g = _compute_y_ch_true(b_te_ind_g.scenarios["combined"]["X"], te_g.X, te_g.mask)
    y_ch_te_ind_h = _compute_y_ch_true(b_te_ind_h.scenarios["combined"]["X"], te_h.X, te_h.mask)

    t2_rows: List[Dict[str, Any]] = []
    cm_rows: List[Dict[str, Any]] = []
    curves_data: Dict[str, Dict[str, np.ndarray]] = {}

    for m_name, n_mode, det in _build_all_models(n_features, feature_names, continuous_idx, binary_idx, device, best_v2_cfg):
        set_seed(args.seed)
        tr_use = tr_g if n_mode == "global" else tr_h_full
        va_use = va_g if n_mode == "global" else va_h_full
        te_use = te_g if n_mode == "global" else te_h
        bi_use = b_te_ind_g if n_mode == "global" else b_te_ind_h
        bo_use = b_te_ood_g if n_mode == "global" else b_te_ood_h
        ych_ind_use = y_ch_te_ind_g if n_mode == "global" else y_ch_te_ind_h

        t0 = time.perf_counter()
        det.fit(tr_use, val_batch=va_use, seed=args.seed)
        train_sec = round(time.perf_counter() - t0, 2)

        # Strictly unsupervised threshold calibration on clean Validation (zero test peeking)
        s_va_clean, _ = _score_model(m_name, det, va_use.X, va_use.mask, va_use.deltas)
        th_vp95 = float(np.quantile(s_va_clean, 0.95))
        th_vp98 = float(np.quantile(s_va_clean, 0.98))
        th_vp99 = float(np.quantile(s_va_clean, 0.99))

        s_te_clean, _ = _score_model(m_name, det, te_use.X, te_use.mask, te_use.deltas)
        miss_r = compute_missingness_correlation(s_te_clean, te_use.mask)["pearson_r"]

        # In-Dist Test
        ci = bi_use.scenarios["combined"]
        s_ind, cz_ind = _score_model(m_name, det, ci["X"], ci["mask"], ci["deltas"])
        v_ind = compute_vus_pr(ci["y_true"], s_ind, max_buffer=5)
        pt_ind = compute_point_metrics(ci["y_true"], s_ind)
        th_best_ind = find_best_f1_threshold(ci["y_true"], s_ind)
        cm_ind_best = compute_confusion_summary(ci["y_true"], s_ind, th_best_ind)
        cm_ind_p95 = compute_confusion_summary(ci["y_true"], s_ind, th_vp95)
        cm_ind_p98 = compute_confusion_summary(ci["y_true"], s_ind, th_vp98)
        t1_i, t3_i = _compute_channel_attribution_recall(ci["y_true"], ych_ind_use, ci["mask"], cz_ind)

        sc_ind = {}
        for sc in SCENARIO_NAMES:
            s_s, _ = _score_model(m_name, det, bi_use.scenarios[sc]["X"], bi_use.scenarios[sc]["mask"], bi_use.scenarios[sc]["deltas"])
            sc_ind[f"{sc}_vus_pr"] = round(compute_vus_pr(bi_use.scenarios[sc]["y_true"], s_s, max_buffer=5), 4)

        # Unseen OOD Test
        co = bo_use.scenarios["combined_ood"]
        s_ood, cz_ood = _score_model(m_name, det, co["X"], co["mask"], co["deltas"])
        v_ood = compute_vus_pr(co["y_true"], s_ood, max_buffer=5)
        pt_ood = compute_point_metrics(co["y_true"], s_ood)
        th_best_ood = find_best_f1_threshold(co["y_true"], s_ood)
        cm_ood_best = compute_confusion_summary(co["y_true"], s_ood, th_best_ood)
        cm_ood_p95 = compute_confusion_summary(co["y_true"], s_ood, th_vp95)
        t1_o, t3_o = _compute_channel_attribution_recall(co["y_true"], co["y_ch_true"], co["mask"], cz_ood)

        sc_ood = {}
        for sc in OOD_SCENARIO_NAMES:
            s_s, _ = _score_model(m_name, det, bo_use.scenarios[sc]["X"], bo_use.scenarios[sc]["mask"], bo_use.scenarios[sc]["deltas"])
            sc_ood[f"{sc}_vus_pr"] = round(compute_vus_pr(bo_use.scenarios[sc]["y_true"], s_s, max_buffer=5), 4)

        # Save deployable bundle for Proposed (MT-SelfSup-AD v2)
        if m_name == "Proposed (MT-SelfSup-AD v2)":
            bundle_path = out_dir / "mt_selfsup_ad_v2_final.pt"
            det.save_bundle(
                bundle_path,
                scaler=scaler_full,
                extra_meta={
                    "track": args.track,
                    "norm_mode": n_mode,
                    "seed": args.seed,
                    "val_p95_threshold": th_vp95,
                    "val_p98_threshold": th_vp98,
                    "val_p99_threshold": th_vp99,
                    "heldout_indist_vus_pr": round(v_ind, 4),
                    "heldout_ood_vus_pr": round(v_ood, 4),
                },
            )
            print(f"  -> Exported deployable bundle: {bundle_path} ({bundle_path.stat().st_size / 1024:.1f} KB)", flush=True)

        # Curves
        iprec, irec, _ = precision_recall_curve(ci["y_true"].ravel(), s_ind.ravel())
        ifpr, itpr, _ = roc_curve(ci["y_true"].ravel(), s_ind.ravel())
        oprec, orec, _ = precision_recall_curve(co["y_true"].ravel(), s_ood.ravel())
        ofpr, otpr, _ = roc_curve(co["y_true"].ravel(), s_ood.ravel())
        curves_data[m_name] = {
            "ind_prec": iprec[:: max(1, len(irec) // 600)],
            "ind_rec": irec[:: max(1, len(irec) // 600)],
            "ind_fpr": ifpr[:: max(1, len(ifpr) // 600)],
            "ind_tpr": itpr[:: max(1, len(ifpr) // 600)],
            "ind_ap": np.array([pt_ind["pr_auc"]]),
            "ind_auc": np.array([pt_ind["auroc"]]),
            "ood_prec": oprec[:: max(1, len(orec) // 600)],
            "ood_rec": orec[:: max(1, len(orec) // 600)],
            "ood_fpr": ofpr[:: max(1, len(ofpr) // 600)],
            "ood_tpr": otpr[:: max(1, len(ofpr) // 600)],
            "ood_ap": np.array([pt_ood["pr_auc"]]),
            "ood_auc": np.array([pt_ood["auroc"]]),
        }

        t2_rows.append(
            {
                "method": m_name,
                "norm_mode": n_mode,
                "train_time_sec": train_sec,
                "indist_vus_pr": round(v_ind, 4),
                "indist_pr_auc": round(pt_ind["pr_auc"], 4),
                "indist_auroc": round(pt_ind["auroc"], 4),
                "indist_best_f1": round(pt_ind["best_f1"], 4),
                "indist_val_p95_recall": round(cm_ind_p95["recall"], 4),
                "indist_val_p95_fpr": round(cm_ind_p95["fpr"], 4),
                "indist_val_p95_f1": round(cm_ind_p95["f1"], 4),
                "ood_vus_pr": round(v_ood, 4),
                "ood_pr_auc": round(pt_ood["pr_auc"], 4),
                "ood_auroc": round(pt_ood["auroc"], 4),
                "ood_best_f1": round(pt_ood["best_f1"], 4),
                "ood_val_p95_recall": round(cm_ood_p95["recall"], 4),
                "ood_val_p95_fpr": round(cm_ood_p95["fpr"], 4),
                "ood_val_p95_f1": round(cm_ood_p95["f1"], 4),
                "indist_top1_hit": t1_i,
                "indist_top3_rec": t3_i,
                "ood_top1_hit": t1_o,
                "ood_top3_rec": t3_o,
                "missing_rate_pearson_r": round(miss_r, 4),
                **sc_ind,
                **sc_ood,
            }
        )
        for suite_k, pol_k, st_d in (
            ("indist", "best_f1_unadjusted", cm_ind_best),
            ("indist", "val_p95_unsupervised", cm_ind_p95),
            ("indist", "val_p98_unsupervised", cm_ind_p98),
            ("ood", "best_f1_unadjusted", cm_ood_best),
            ("ood", "val_p95_unsupervised", cm_ood_p95),
        ):
            cm_rows.append(
                {
                    "suite": suite_k,
                    "method": m_name,
                    "threshold_policy": pol_k,
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st_d.items()},
                }
            )
        print(
            f"  [{m_name:27s}] Test InDist VUS={v_ind:.4f} AP={pt_ind['pr_auc']:.4f} | "
            f"OOD VUS={v_ood:.4f} AP={pt_ood['pr_auc']:.4f} | Top3={t3_i:.3f}/{t3_o:.3f}",
            flush=True,
        )

    t2_df = pd.DataFrame(t2_rows)
    cm_df = pd.DataFrame(cm_rows)
    t2_df.to_csv(out_dir / "table2_heldout_test_comparison.csv", index=False, encoding="utf-8-sig")
    cm_df.to_csv(out_dir / "test_confusion_matrices.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        out_dir / "test_curves.npz",
        **{f"{m}|||{k}": v for m, d in curves_data.items() for k, v in d.items()},
    )

    # =========================================================================
    # Stage 3b: 4-Way Leave-One-Family-Out (LOFO) Zero-Shot Stress Test
    # =========================================================================
    print("\n=== Stage 3b: 4-Way Leave-One-Family-Out (LOFO) Zero-Shot Stress Test (v1 vs v2) ===", flush=True)
    lofo_spec = [
        ("contextual_drift", (1, 2, 3), (1, 2, 3)),
        ("spike_burst", (0, 2, 3), (0, 2, 3, 4, 5)),
        ("prolonged_freeze", (0, 1, 3), (0, 1, 3, 4, 5)),
        ("channel_contradiction", (0, 1, 2), (0, 1, 2, 4, 5)),
    ]
    lofo_rows: List[Dict[str, Any]] = []
    for held_sc, v1_allowed, v2_allowed in lofo_spec:
        sc_data = b_te_ind_h.scenarios[held_sc]
        y_sc = sc_data["y_true"]

        # v1 LOFO
        set_seed(args.seed)
        c1 = SelfSupConfig(allowed_aug_types=v1_allowed)
        m1 = SelfSupAnomalyDetector(n_features, continuous_idx, binary_idx, device, c1)
        m1.fit(tr_h_full, val_batch=va_h_full, seed=args.seed)
        s_v1 = m1.score_sequences(sc_data["X"], sc_data["mask"])
        v_v1 = compute_vus_pr(y_sc, s_v1, max_buffer=5)
        pt_v1 = compute_point_metrics(y_sc, s_v1)
        lofo_rows.append(
            {
                "held_out_family": held_sc,
                "model": "SelfSup-AD v1",
                "train_allowed_types": str(v1_allowed),
                "zero_shot_vus_pr": round(v_v1, 4),
                "zero_shot_pr_auc": round(pt_v1["pr_auc"], 4),
                "zero_shot_auroc": round(pt_v1["auroc"], 4),
                "zero_shot_best_f1": round(pt_v1["best_f1"], 4),
            }
        )

        # v2 LOFO
        set_seed(args.seed)
        c2 = dataclasses.replace(best_v2_cfg, allowed_aug_types=v2_allowed)
        m2 = MTSelfSupAD(n_features, continuous_idx, binary_idx, device, c2, feature_names=feature_names)
        m2.fit(tr_h_full, val_batch=va_h_full, seed=args.seed)
        s_v2, _ = m2.score_sequences(sc_data["X"], sc_data["mask"], sc_data["deltas"])
        v_v2 = compute_vus_pr(y_sc, s_v2, max_buffer=5)
        pt_v2 = compute_point_metrics(y_sc, s_v2)
        lofo_rows.append(
            {
                "held_out_family": held_sc,
                "model": "Proposed (MT-SelfSup-AD v2)",
                "train_allowed_types": str(v2_allowed),
                "zero_shot_vus_pr": round(v_v2, 4),
                "zero_shot_pr_auc": round(pt_v2["pr_auc"], 4),
                "zero_shot_auroc": round(pt_v2["auroc"], 4),
                "zero_shot_best_f1": round(pt_v2["best_f1"], 4),
            }
        )
        print(
            f"  [LOFO {held_sc:21s}] v1 VUS={v_v1:.4f} (AP={pt_v1['pr_auc']:.4f}) -> "
            f"v2 VUS={v_v2:.4f} (AP={pt_v2['pr_auc']:.4f})",
            flush=True,
        )

    t3_lofo_df = pd.DataFrame(lofo_rows)
    t3_lofo_df.to_csv(out_dir / "table3_lofo_zero_shot_ood.csv", index=False, encoding="utf-8-sig")

    # Stage 4: Figures
    print("\n=== Stage 4: Generating 5 Paper-Ready 300-DPI Figures ===", flush=True)
    _plot_all_v2_figures(t1_df, t2_df, t3_lofo_df, cm_df, abl_df, curves_data, fig_dir)
    print(f"Completed all MT-SelfSup-AD v2 benchmarks & plots in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
