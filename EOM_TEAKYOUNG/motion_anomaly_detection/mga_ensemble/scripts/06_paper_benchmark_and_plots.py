"""Step 6: 5-Fold GroupKFold CV, 1-shot locked Held-Out Test evaluation, and paper figures.

Strictly runs:
- Protocol A: 5-Fold GroupKFold CV (groups=split_group_id) over the 850 non-test patients.
- Protocol B: 1-shot evaluation on locked Held-Out Test (150 patients), with thresholds
              calibrated solely on clean Validation (zero test peeking).
- Figures 1-5: 300-DPI publication-ready comparison plots in outputs/paper/figures/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from configs.default import DEFAULT_CSV_PATH, ExperimentConfig, GRUDHybridConfig, MaskedPCAConfig
from src.data.model_input import (
    PatientBatch,
    compute_time_deltas,
    fit_scaler,
    load_patient_sequences,
    load_table,
    transform_sequences,
)
from src.data.synthetic_anomalies import SCENARIO_NAMES, inject_validation_benchmark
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
    OneClassSVMBaseline,
    ProposedEnsembleConfig,
    ProposedMGAEnsemble,
    StatZScoreBaseline,
    VanillaLSTMAEBaseline,
    VanillaPCABaseline,
    VanillaTransformerAEBaseline,
)
from src.utils import ensure_dir, get_device, load_json, set_seed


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
            "legend.fontsize": 8.5,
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


def _score_any(model_key: str, det: Any, X: np.ndarray, mask: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    if model_key in {"Proposed (MGA-Ensemble)", "Phase-1 Baseline", "Tuned GRU-D Hybrid"}:
        scores, _ = det.score_sequences(X, mask, deltas)
        return scores
    if model_key == "Tuned Masked PCA":
        scores, _ = det.score_sequences(X, mask)
        return scores
    return det.score_sequences(X, mask)


def _build_models(
    n_features: int,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    device: torch.device,
    pca_cfg: MaskedPCAConfig,
    grud_cfg: GRUDHybridConfig,
    ens_cfg: ProposedEnsembleConfig,
    include_phase1: bool = False,
) -> List[Tuple[str, str, Any]]:
    """Return ordered list of (method_name, norm_mode, detector_instance)."""
    items: List[Tuple[str, str, Any]] = [
        ("Stat Z-Score", "global", StatZScoreBaseline()),
        ("Isolation Forest", "global", IsolationForestBaseline(n_estimators=200, max_samples=512)),
        ("One-Class SVM (RBF)", "global", OneClassSVMBaseline(n_components=200, nu=0.05)),
        ("Vanilla PCA", "global", VanillaPCABaseline(n_components=0.85)),
        ("LSTM-AE", "global", VanillaLSTMAEBaseline(n_features, device, epochs=12)),
        ("Transformer-AE", "global", VanillaTransformerAEBaseline(n_features, device, epochs=12)),
    ]
    if include_phase1:
        p1_pca = MaskedPCAConfig(patch_len=5, n_components=0.85, binary_scale_weight=1.0)
        p1_grud = GRUDHybridConfig(
            hidden_size=64, cnn_channels=32, dropout=0.2,
            forecast_weight=0.6, forecast5_weight=0.0, recon_weight=0.4,
            epochs=15, batch_size=128, eval_every=3, lr=1e-3, binary_weight=1.0,
        )
        p1_ens = ProposedEnsembleConfig(
            w_pca=0.5, ema_alpha=1.0, scale_quantile=0.95,
            min_binary_scale=1e-4, max_weight=0.3, max_z=10.0, use_semantic_groups=False,
        )
        items.append(
            (
                "Phase-1 Baseline",
                "hybrid_instance",
                ProposedMGAEnsemble(
                    feature_names, continuous_idx, binary_idx, device, p1_pca, p1_grud, p1_ens
                ),
            )
        )

    scorer_kw = {
        "max_z": ens_cfg.max_z,
        "max_weight": ens_cfg.max_weight,
        "scale_quantile": ens_cfg.scale_quantile,
        "min_binary_scale": ens_cfg.min_binary_scale,
        "binary_idx": binary_idx,
        "smooth_window": 1,
    }
    if ens_cfg.use_semantic_groups:
        from src.models.losses import build_semantic_feature_groups
        scorer_kw["feature_groups"] = build_semantic_feature_groups(feature_names)

    items.extend(
        [
            (
                "Tuned Masked PCA",
                "hybrid_instance",
                MaskedPCADetector(continuous_idx, binary_idx, pca_cfg, scorer_kwargs=scorer_kw),
            ),
            (
                "Tuned GRU-D Hybrid",
                "hybrid_instance",
                GRUDHybridAD(n_features, continuous_idx, binary_idx, device, grud_cfg, scorer_kwargs=scorer_kw),
            ),
            (
                "Proposed (MGA-Ensemble)",
                "hybrid_instance",
                ProposedMGAEnsemble(
                    feature_names, continuous_idx, binary_idx, device, pca_cfg, grud_cfg, ens_cfg
                ),
            ),
        ]
    )
    return items


def _plot_all_paper_figures(
    t1_df: pd.DataFrame,
    t2_df: pd.DataFrame,
    cm_test_df: pd.DataFrame,
    curves_data: Dict[str, Dict[str, np.ndarray]],
    abl_df: pd.DataFrame,
    stage1_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    _set_paper_style()
    main_methods = [
        "Stat Z-Score",
        "Isolation Forest",
        "One-Class SVM (RBF)",
        "Vanilla PCA",
        "LSTM-AE",
        "Transformer-AE",
        "Proposed (MGA-Ensemble)",
    ]
    short_label = {
        "Stat Z-Score": "Stat Z-Score",
        "Isolation Forest": "IsoForest",
        "One-Class SVM (RBF)": "OC-SVM",
        "Vanilla PCA": "Vanilla PCA",
        "LSTM-AE": "LSTM-AE",
        "Transformer-AE": "Trans-AE",
        "Phase-1 Baseline": "Phase-1 Base",
        "Tuned Masked PCA": "Tuned PCA",
        "Tuned GRU-D Hybrid": "Tuned GRU-D",
        "Proposed (MGA-Ensemble)": "Proposed\n(MGA-Ens)",
    }

    # =========================================================================
    # FIG 1: 5-Fold CV Mean±Std Bars + Held-Out Test Pareto (VUS-PR vs Time)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    sub_t1 = t1_df.set_index("method").loc[main_methods]
    x = np.arange(len(main_methods))
    w = 0.25
    metrics_cfg = [
        ("combined_vus_pr", "Combined VUS-PR", "#1b4f72"),
        ("combined_pr_auc", "PR-AUC (AP)", "#2874a6"),
        ("combined_auroc", "AUROC", "#7fb3d5"),
    ]
    for idx_m, (mcol, mlabel, color) in enumerate(metrics_cfg):
        means = sub_t1[f"{mcol}_mean"].to_numpy()
        stds = sub_t1[f"{mcol}_std"].to_numpy()
        bars = ax.bar(
            x + (idx_m - 1) * w,
            means,
            width=w,
            yerr=stds,
            capsize=3,
            color=color,
            edgecolor="white",
            label=mlabel,
        )
        if mcol == "combined_vus_pr":
            for b, val, sd in zip(bars, means, stds):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    float(val) + float(sd) + 0.012,
                    f"{val:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([short_label[m] for m in main_methods], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score (Mean ± SD across 5 Folds)")
    ax.set_title("(a) 5-Fold GroupKFold Cross-Validation Performance (850 Patients)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Held-out Test VUS-PR vs Runtime Pareto
    ax = axes[1]
    palette = {
        "Stat Z-Score": "#7f8c8d",
        "Isolation Forest": "#2ecc71",
        "One-Class SVM (RBF)": "#16a085",
        "Vanilla PCA": "#3498db",
        "LSTM-AE": "#9b59b6",
        "Transformer-AE": "#e67e22",
        "Phase-1 Baseline": "#95a5a6",
        "Tuned Masked PCA": "#2980b9",
        "Tuned GRU-D Hybrid": "#d35400",
        "Proposed (MGA-Ensemble)": "#c0392b",
    }
    pareto_offsets = {
        "Stat Z-Score": (8, -3, "left"),
        "Vanilla PCA": (8, -2, "left"),
        "Tuned Masked PCA": (8, 4, "left"),
        "Isolation Forest": (8, -2, "left"),
        "One-Class SVM (RBF)": (8, 3, "left"),
        "LSTM-AE": (-8, -13, "right"),
        "Transformer-AE": (8, 3, "left"),
        "Phase-1 Baseline": (-9, -11, "right"),
        "Tuned GRU-D Hybrid": (8, -3, "left"),
        "Proposed (MGA-Ensemble)": (8, 5, "left"),
    }
    for _, row in t2_df.iterrows():
        m = str(row["method"])
        is_prop = m == "Proposed (MGA-Ensemble)"
        px = max(0.05, float(row["train_time_sec"]))
        py = float(row["combined_vus_pr"])
        ax.scatter(
            px,
            py,
            s=190 if is_prop else 85,
            marker="*" if is_prop else "o",
            color=palette.get(m, "#34495e"),
            edgecolor="black",
            linewidth=0.8,
            zorder=5 if is_prop else 3,
        )
        ox, oy, ha_align = pareto_offsets.get(m, (8, 3, "left"))
        ax.annotate(
            short_label[m].replace("\n", " "),
            (px, py),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            fontsize=8,
            fontweight="bold" if is_prop else "normal",
            arrowprops={"arrowstyle": "-", "color": "#bdc3c7", "lw": 0.6} if m in {"Phase-1 Baseline", "LSTM-AE"} else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(0.035, 190)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Training Time (seconds, log scale)")
    ax.set_ylabel("Held-Out Test Combined VUS-PR")
    ax.set_title("(b) Accuracy vs. Training Cost Trade-off (Held-Out Test, 150 Patients)")
    ax.grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_overall_benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 2: Held-Out Test PR & ROC Curves
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    curve_order = [
        "Proposed (MGA-Ensemble)",
        "Tuned Masked PCA",
        "Tuned GRU-D Hybrid",
        "Phase-1 Baseline",
        "Transformer-AE",
        "LSTM-AE",
        "Vanilla PCA",
        "Isolation Forest",
        "One-Class SVM (RBF)",
        "Stat Z-Score",
    ]
    for m in curve_order:
        if m not in curves_data:
            continue
        cd = curves_data[m]
        is_prop = m == "Proposed (MGA-Ensemble)"
        is_p1 = m == "Phase-1 Baseline"
        lw = 2.6 if is_prop else (1.8 if is_p1 else 1.3)
        ls = "-" if is_prop else ("--" if "Tuned" in m or is_p1 else ":")
        c = palette.get(m, "#34495e")
        pr_v = float(np.asarray(cd["pr_auc"]).item())
        au_v = float(np.asarray(cd["auroc"]).item())
        axes[0].plot(
            cd["recall"],
            cd["precision"],
            linewidth=lw,
            linestyle=ls,
            color=c,
            label=f"{m} (AP={pr_v:.3f})",
            zorder=5 if is_prop else 2,
        )
        axes[1].plot(
            cd["fpr"],
            cd["tpr"],
            linewidth=lw,
            linestyle=ls,
            color=c,
            label=f"{m} (AUC={au_v:.3f})",
            zorder=5 if is_prop else 2,
        )

    pos_rate = float(curves_data["Proposed (MGA-Ensemble)"]["pos_rate"][0])
    axes[0].axhline(pos_rate, color="gray", linestyle="--", linewidth=0.9, label=f"Chance ({pos_rate:.3f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("(a) Precision-Recall Curve (Held-Out Test)")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.03)
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.92)

    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=0.9, label="Chance (0.500)")
    axes[1].set_xlabel("False Positive Rate (FPR)")
    axes[1].set_ylabel("True Positive Rate (Recall)")
    axes[1].set_title("(b) ROC Curve (Held-Out Test)")
    axes[1].set_xlim(0, 1.0)
    axes[1].set_ylim(0, 1.03)
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_pr_roc_curves.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 3: Scenario Breakdown Heatmap + Operational Clean Val-p95 Trade-off
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})
    heat_order = [
        "Stat Z-Score",
        "Isolation Forest",
        "One-Class SVM (RBF)",
        "Vanilla PCA",
        "LSTM-AE",
        "Transformer-AE",
        "Phase-1 Baseline",
        "Tuned Masked PCA",
        "Tuned GRU-D Hybrid",
        "Proposed (MGA-Ensemble)",
    ]
    t2_idx = t2_df.set_index("method").loc[heat_order]
    sc_cols = [
        "spike_burst_vus_pr",
        "prolonged_freeze_vus_pr",
        "channel_contradiction_vus_pr",
        "contextual_drift_vus_pr",
        "combined_vus_pr",
    ]
    sc_names = ["Spike\nBurst", "Prolonged\nFreeze", "Channel\nContradict", "Contextual\nDrift", "Combined\nVUS-PR"]
    hmat = t2_idx[sc_cols].to_numpy(dtype=np.float64)

    im = axes[0].imshow(hmat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_xticks(range(len(sc_names)))
    axes[0].set_xticklabels(sc_names, fontsize=8.5)
    axes[0].set_yticks(range(len(heat_order)))
    axes[0].set_yticklabels(heat_order, fontsize=8.5)
    axes[0].set_title("(a) Anomaly Scenario Breakdown (Held-Out Test VUS-PR)")
    for i in range(hmat.shape[0]):
        for j in range(hmat.shape[1]):
            v = hmat[i, j]
            axes[0].text(
                j, i, f"{v:.3f}", ha="center", va="center",
                color="white" if v > 0.55 else "black",
                fontsize=8,
                fontweight="bold" if i == len(heat_order) - 1 else "normal",
            )
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel (b): Clean Val-p95 Operational Recall vs FPR
    ax = axes[1]
    op_offsets = {
        "Vanilla PCA": (-8, 5, "right"),
        "One-Class SVM (RBF)": (-8, 4, "right"),
        "Isolation Forest": (8, -2, "left"),
        "Stat Z-Score": (8, -4, "left"),
        "LSTM-AE": (-10, 4, "right"),
        "Tuned GRU-D Hybrid": (-10, -10, "right"),
        "Phase-1 Baseline": (-10, 7, "right"),
        "Transformer-AE": (9, -6, "left"),
        "Tuned Masked PCA": (9, -2, "left"),
        "Proposed (MGA-Ensemble)": (-10, 4, "right"),
    }
    for m in heat_order:
        r = t2_idx.loc[m]
        is_prop = m == "Proposed (MGA-Ensemble)"
        fpr_v = float(r["val_p95_fpr"]) * 100.0
        rec_v = float(r["val_p95_recall"]) * 100.0
        ax.scatter(
            fpr_v, rec_v,
            s=190 if is_prop else 90,
            marker="*" if is_prop else "o",
            color=palette.get(m, "#34495e"),
            edgecolor="black",
            linewidth=0.8,
            zorder=5 if is_prop else 3,
        )
        ox, oy, ha_align = op_offsets.get(m, (8, 3, "left"))
        ax.annotate(
            short_label[m].replace("\n", " "),
            (fpr_v, rec_v),
            xytext=(ox, oy),
            textcoords="offset points",
            ha=ha_align,
            fontsize=8,
            fontweight="bold" if is_prop else "normal",
            arrowprops={"arrowstyle": "-", "color": "#bdc3c7", "lw": 0.6},
        )
    ax.axvline(5.0, color="gray", linestyle="--", linewidth=0.9, label="5% FPR Reference")
    ax.set_xlabel("False Positive Rate (%) at Unsupervised Val-p95 Threshold")
    ax.set_ylabel("Anomaly Recall (%)")
    ax.set_title("(b) Operational Alert Budget Trade-off (Val-p95 Threshold)")
    ax.set_xlim(max(0.0, float(t2_idx["val_p95_fpr"].min()) * 100 - 1.5), float(t2_idx["val_p95_fpr"].max()) * 100 + 2.2)
    ax.set_ylim(25, 106)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_scenario_and_operating_point.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 4: 6-Step Component Ablation + Before/After Calibration Audit
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    y_pos = np.arange(len(abl_df))
    h_bar = 0.25
    ax.barh(y_pos - h_bar, abl_df["combined_vus_pr"], height=h_bar, color="#1f618d", label="Combined VUS-PR")
    ax.barh(y_pos, abl_df["combined_pr_auc"], height=h_bar, color="#d35400", label="Combined PR-AUC")
    ax.barh(y_pos + h_bar, abl_df["combined_auroc"], height=h_bar, color="#27ae60", label="Combined AUROC")
    for idx_r, row in abl_df.iterrows():
        ax.text(float(row["combined_vus_pr"]) + 0.008, idx_r - h_bar, f"{row['combined_vus_pr']:.3f}", va="center", fontsize=7.5)
        ax.text(float(row["combined_pr_auc"]) + 0.008, idx_r, f"{row['combined_pr_auc']:.3f}", va="center", fontsize=7.5)
        ax.text(float(row["combined_auroc"]) + 0.008, idx_r + h_bar, f"{row['combined_auroc']:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(abl_df["variant"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Validation Score")
    ax.set_title("(a) Incremental 6-Step Component Ablation (Track B Validation)", pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, fontsize=8, frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # Panel (b): Before vs After Refactoring Rare-Binary FP Share & Missingness |r|
    ax = axes[1]
    old_row = stage1_df[stage1_df["phase"] == "phase1_old_scorer"].iloc[0]
    new_row = abl_df.iloc[-1]
    cats = ["Max Binary Top-5%\nFP Driver Share (%)", "Missingness Bias\n|Pearson r| (%)", "Min Scenario\nVUS-PR (%)"]
    before_vals = [
        float(old_row["max_binary_driver_share"]) * 100.0,
        abs(float(old_row["missing_rate_pearson_r"])) * 100.0,
        float(old_row["min_scenario_vus_pr"]) * 100.0,
    ]
    after_vals = [
        float(new_row["max_binary_driver_share"]) * 100.0,
        abs(float(new_row["missing_rate_pearson_r"])) * 100.0,
        float(new_row["min_scenario_vus_pr"]) * 100.0,
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, before_vals, width=0.35, color="#95a5a6", label="Before (Phase-1 Scorer)")
    ax.bar(xc + 0.18, after_vals, width=0.35, color="#c0392b", label="After (Proposed Tuned)")
    for i_c, (bv, av) in enumerate(zip(before_vals, after_vals)):
        ax.text(i_c - 0.18, bv + 1.5, f"{bv:.1f}%", ha="center", fontsize=8)
        ax.text(i_c + 0.18, av + 1.5, f"{av:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Rare-Binary Calibration & Robustness Audit")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_ablation_and_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIG 5: Paper Confusion Matrix Comparison (2x4 Held-Out Test)
    # =========================================================================
    cm_models = ["Isolation Forest", "LSTM-AE", "Transformer-AE", "Proposed (MGA-Ensemble)"]
    policies = [
        ("best_f1_unadjusted", "Best-F1\n(Unadjusted Optimal)"),
        ("val_p95_unsupervised", "Val-p95 Threshold\n(Zero Test Peeking)"),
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
            sub = cm_test_df[(cm_test_df["threshold_policy"] == pk) & (cm_test_df["method"] == mname)]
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
                f"{mname}\nP={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f} FPR={row['fpr']:.3f}",
                fontsize=9,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(fig_dir / "fig5_confusion_matrices_paper.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="5-Fold GroupKFold CV + Locked Test Benchmark + Paper Plots.")
    parser.add_argument("--csv_path", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--paper_dir", type=Path, default=PROJECT_ROOT / "outputs" / "paper")
    parser.add_argument("--track", type=str, default="track_b_gw16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replot_only", action="store_true")
    args = parser.parse_args()

    paper_dir = Path(args.paper_dir)
    fig_dir = ensure_dir(paper_dir / "figures")
    if args.replot_only:
        t1_df = pd.read_csv(paper_dir / "table1_5fold_cv_comparison.csv")
        t2_df = pd.read_csv(paper_dir / "table2_heldout_test_comparison.csv")
        cm_test_df = pd.read_csv(paper_dir / "test_confusion_matrices.csv")
        abl_df = pd.read_csv(paper_dir / "ablation_study.csv")
        stage1_df = pd.read_csv(paper_dir / "tuning_stage1_pca_scorer.csv")
        npz = np.load(paper_dir / "test_curves.npz")
        curves_data: Dict[str, Dict[str, np.ndarray]] = {}
        for full_k in npz.files:
            m_k, attr_k = full_k.split("|||", 1)
            curves_data.setdefault(m_k, {})[attr_k] = npz[full_k]
        _plot_all_paper_figures(t1_df, t2_df, cm_test_df, curves_data, abl_df, stage1_df, fig_dir)
        print(f"Re-plotted 5 figures to: {fig_dir}")
        return

    best_cfg = load_json(paper_dir / "best_proposed_config.json")

    pca_cfg = MaskedPCAConfig(**best_cfg["best_pca_config"])
    grud_cfg = GRUDHybridConfig(**best_cfg["best_grud_config"])
    ens_cfg = ProposedEnsembleConfig(**best_cfg["best_ensemble_config"])

    cfg = ExperimentConfig(seed=args.seed)
    set_seed(cfg.seed)
    device = get_device(cfg.prefer_cuda)
    print(f"Device: {device} | Track: {args.track}")

    table = load_table(args.csv_path, track=args.track, mask_poor_negative_gateway=True, verify_invariants=False)
    feature_names: List[str] = table["feature_names"]
    continuous_idx: List[int] = table["continuous_idx"]
    binary_idx: List[int] = table["binary_idx"]
    n_features = len(feature_names)
    seq_len = int(table["seq_len"])

    # =========================================================================
    # PROTOCOL A: 5-Fold GroupKFold CV over 850 non-test patients
    # =========================================================================
    print("\n=== Protocol A: 5-Fold GroupKFold CV (850 Non-Test Patients, groups=split_group_id) ===")
    non_test_idx = np.flatnonzero(table["splits"] != "test")
    n_cv_p = len(non_test_idx) // seq_len
    values_cv = table["values"][non_test_idx].reshape(n_cv_p, seq_len, n_features)
    masks_cv = table["masks"][non_test_idx].reshape(n_cv_p, seq_len, n_features)
    pids_cv = table["patient_ids"][non_test_idx].reshape(n_cv_p, seq_len)[:, 0]
    sids_cv = table["sequence_ids"][non_test_idx].reshape(n_cv_p, seq_len)[:, 0]
    rids_cv = table["row_ids"][non_test_idx].reshape(n_cv_p, seq_len)
    ts_cv = table["timestamps"][non_test_idx].reshape(n_cv_p, seq_len)
    meta_cv = table["meta_df"].iloc[non_test_idx].reset_index(drop=True)
    groups_2d = meta_cv["split_group_id"].to_numpy().reshape(n_cv_p, seq_len)
    assert np.all(groups_2d == groups_2d[:, :1]), "Patient spans multiple split_group_ids!"
    groups_cv = groups_2d[:, 0]

    gkf = GroupKFold(n_splits=5)
    fold_rows: List[Dict[str, Any]] = []

    for fold_i, (tr_p, va_p) in enumerate(gkf.split(np.zeros(n_cv_p), groups=groups_cv)):
        print(f"\n--- Fold {fold_i + 1}/5 (train={len(tr_p)}p, val={len(va_p)}p) ---")
        tr_row_mask = np.zeros(n_cv_p, dtype=bool)
        tr_row_mask[tr_p] = True
        fold_splits = np.repeat(np.where(tr_row_mask, "train", "validation"), seq_len)
        fold_scaler = fit_scaler(
            values_cv.reshape(-1, n_features),
            masks_cv.reshape(-1, n_features),
            fold_splits,
            feature_names,
            continuous_idx,
        )

        tr_g = _make_batch_from_subset(
            values_cv, masks_cv, tr_p, fold_scaler, feature_names, continuous_idx, binary_idx,
            pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "train", "global"
        )
        va_g = _make_batch_from_subset(
            values_cv, masks_cv, va_p, fold_scaler, feature_names, continuous_idx, binary_idx,
            pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "validation", "global"
        )
        tr_h = _make_batch_from_subset(
            values_cv, masks_cv, tr_p, fold_scaler, feature_names, continuous_idx, binary_idx,
            pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "train", "hybrid_instance"
        )
        va_h = _make_batch_from_subset(
            values_cv, masks_cv, va_p, fold_scaler, feature_names, continuous_idx, binary_idx,
            pids_cv, sids_cv, rids_cv, ts_cv, meta_cv, "validation", "hybrid_instance"
        )

        fold_seed = 3000 + fold_i
        bench_g = inject_validation_benchmark(
            va_g.X, va_g.mask, va_g.deltas, feature_names, continuous_idx, binary_idx, seed=fold_seed
        )
        bench_h = inject_validation_benchmark(
            va_h.X, va_h.mask, va_h.deltas, feature_names, continuous_idx, binary_idx, seed=fold_seed
        )

        models_list = _build_models(
            n_features, feature_names, continuous_idx, binary_idx, device, pca_cfg, grud_cfg, ens_cfg, include_phase1=False
        )
        for m_name, n_mode, det in models_list:
            set_seed(cfg.seed + fold_i)
            tr_b_use = tr_g if n_mode == "global" else tr_h
            va_b_use = va_g if n_mode == "global" else va_h
            bench_use = bench_g if n_mode == "global" else bench_h

            t0 = time.perf_counter()
            det.fit(tr_b_use, val_batch=va_b_use, seed=cfg.seed + fold_i)
            train_sec = round(time.perf_counter() - t0, 2)

            s_clean = _score_any(m_name, det, va_b_use.X, va_b_use.mask, va_b_use.deltas)
            th_p95 = float(np.quantile(s_clean, 0.95))
            miss_r = compute_missingness_correlation(s_clean, va_b_use.mask)["pearson_r"]

            y_comb = bench_use.scenarios["combined"]["y_true"]
            s_comb = _score_any(
                m_name, det,
                bench_use.scenarios["combined"]["X"],
                bench_use.scenarios["combined"]["mask"],
                bench_use.scenarios["combined"]["deltas"],
            )
            comb_vus = compute_vus_pr(y_comb, s_comb, max_buffer=5)
            pt = compute_point_metrics(y_comb, s_comb)
            cm_p95 = compute_confusion_summary(y_comb, s_comb, th_p95)

            sc_vus = {}
            for sc in SCENARIO_NAMES:
                s_sc = _score_any(
                    m_name, det,
                    bench_use.scenarios[sc]["X"],
                    bench_use.scenarios[sc]["mask"],
                    bench_use.scenarios[sc]["deltas"],
                )
                sc_vus[f"{sc}_vus_pr"] = compute_vus_pr(bench_use.scenarios[sc]["y_true"], s_sc, max_buffer=5)

            fold_rows.append(
                {
                    "fold": fold_i + 1,
                    "method": m_name,
                    "norm_mode": n_mode,
                    "train_time_sec": train_sec,
                    "combined_vus_pr": comb_vus,
                    "combined_pr_auc": pt["pr_auc"],
                    "combined_auroc": pt["auroc"],
                    "combined_best_f1": pt["best_f1"],
                    "clean_p95_recall": cm_p95["recall"],
                    "clean_p95_fpr": cm_p95["fpr"],
                    "clean_p95_f1": cm_p95["f1"],
                    "missing_rate_pearson_r": miss_r,
                    **sc_vus,
                }
            )
            print(
                f"  [{m_name:23s}] {train_sec:5.1f}s | VUS-PR={comb_vus:.4f} | "
                f"PR-AUC={pt['pr_auc']:.4f} | AUROC={pt['auroc']:.4f} | p95_F1={cm_p95['f1']:.4f}"
            )

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(paper_dir / "table1_5fold_cv_folds.csv", index=False, encoding="utf-8-sig")

    metric_cols = [
        "train_time_sec",
        "combined_vus_pr",
        "combined_pr_auc",
        "combined_auroc",
        "combined_best_f1",
        "clean_p95_recall",
        "clean_p95_fpr",
        "clean_p95_f1",
        "missing_rate_pearson_r",
        "spike_burst_vus_pr",
        "prolonged_freeze_vus_pr",
        "channel_contradiction_vus_pr",
        "contextual_drift_vus_pr",
    ]
    t1_summary_rows = []
    method_order = [m[0] for m in _build_models(n_features, feature_names, continuous_idx, binary_idx, device, pca_cfg, grud_cfg, ens_cfg, include_phase1=False)]
    for m_name in method_order:
        sub = folds_df[folds_df["method"] == m_name]
        rec: Dict[str, Any] = {"method": m_name, "norm_mode": sub["norm_mode"].iloc[0]}
        for mc in metric_cols:
            rec[f"{mc}_mean"] = round(float(sub[mc].mean()), 4)
            rec[f"{mc}_std"] = round(float(sub[mc].std(ddof=1)), 4)
        t1_summary_rows.append(rec)
    t1_df = pd.DataFrame(t1_summary_rows)
    t1_df.to_csv(paper_dir / "table1_5fold_cv_comparison.csv", index=False, encoding="utf-8-sig")

    # =========================================================================
    # PROTOCOL B: Final 1-Shot Locked Held-Out Test Set (150 Patients)
    # =========================================================================
    print("\n=== Protocol B: Final 1-Shot Held-Out Test Evaluation (150 Patients, seed=9999) ===")
    scaler_full = fit_scaler(
        table["values"], table["masks"], table["splits"], feature_names, continuous_idx
    )
    tr_g = load_patient_sequences(table, scaler_full, split="train", norm_mode="global")
    va_g = load_patient_sequences(table, scaler_full, split="validation", norm_mode="global")
    te_g = load_patient_sequences(table, scaler_full, split="test", norm_mode="global")

    tr_h = load_patient_sequences(table, scaler_full, split="train", norm_mode="hybrid_instance")
    va_h = load_patient_sequences(table, scaler_full, split="validation", norm_mode="hybrid_instance")
    te_h = load_patient_sequences(table, scaler_full, split="test", norm_mode="hybrid_instance")

    test_seed = 9999
    bench_te_g = inject_validation_benchmark(
        te_g.X, te_g.mask, te_g.deltas, feature_names, continuous_idx, binary_idx, seed=test_seed
    )
    bench_te_h = inject_validation_benchmark(
        te_h.X, te_h.mask, te_h.deltas, feature_names, continuous_idx, binary_idx, seed=test_seed
    )

    test_models = _build_models(
        n_features, feature_names, continuous_idx, binary_idx, device, pca_cfg, grud_cfg, ens_cfg, include_phase1=True
    )
    t2_rows: List[Dict[str, Any]] = []
    cm_test_rows: List[Dict[str, Any]] = []
    curves_data: Dict[str, Dict[str, np.ndarray]] = {}

    for m_name, n_mode, det in test_models:
        set_seed(cfg.seed)
        tr_use = tr_g if n_mode == "global" else tr_h
        va_use = va_g if n_mode == "global" else va_h
        te_use = te_g if n_mode == "global" else te_h
        bench_use = bench_te_g if n_mode == "global" else bench_te_h

        t0 = time.perf_counter()
        det.fit(tr_use, val_batch=va_use, seed=cfg.seed)
        train_sec = round(time.perf_counter() - t0, 2)

        # Calibrate p95 strictly on clean Validation (zero test peeking!)
        s_val_clean = _score_any(m_name, det, va_use.X, va_use.mask, va_use.deltas)
        th_val_p95 = float(np.quantile(s_val_clean, 0.95))

        s_te_clean = _score_any(m_name, det, te_use.X, te_use.mask, te_use.deltas)
        miss_r = compute_missingness_correlation(s_te_clean, te_use.mask)["pearson_r"]

        y_comb = bench_use.scenarios["combined"]["y_true"]
        s_comb = _score_any(
            m_name, det,
            bench_use.scenarios["combined"]["X"],
            bench_use.scenarios["combined"]["mask"],
            bench_use.scenarios["combined"]["deltas"],
        )
        comb_vus = compute_vus_pr(y_comb, s_comb, max_buffer=5)
        pt = compute_point_metrics(y_comb, s_comb)
        th_best = find_best_f1_threshold(y_comb, s_comb)
        cm_best = compute_confusion_summary(y_comb, s_comb, th_best)
        cm_vp95 = compute_confusion_summary(y_comb, s_comb, th_val_p95)

        sc_vus = {}
        for sc in SCENARIO_NAMES:
            s_sc = _score_any(
                m_name, det,
                bench_use.scenarios[sc]["X"],
                bench_use.scenarios[sc]["mask"],
                bench_use.scenarios[sc]["deltas"],
            )
            sc_vus[f"{sc}_vus_pr"] = round(compute_vus_pr(bench_use.scenarios[sc]["y_true"], s_sc, max_buffer=5), 4)

        prec_c, rec_c, _ = precision_recall_curve(y_comb.ravel(), s_comb.ravel())
        fpr_c, tpr_c, _ = roc_curve(y_comb.ravel(), s_comb.ravel())
        # Subsample dense curves for clean fast plotting if > 800 pts
        step_pr = max(1, len(rec_c) // 600)
        step_roc = max(1, len(fpr_c) // 600)
        curves_data[m_name] = {
            "precision": prec_c[::step_pr],
            "recall": rec_c[::step_pr],
            "fpr": fpr_c[::step_roc],
            "tpr": tpr_c[::step_roc],
            "pr_auc": np.array([pt["pr_auc"]]),
            "auroc": np.array([pt["auroc"]]),
            "pos_rate": np.array([float(y_comb.mean())]),
        }

        t2_rows.append(
            {
                "method": m_name,
                "norm_mode": n_mode,
                "train_time_sec": train_sec,
                "combined_vus_pr": round(comb_vus, 4),
                "combined_pr_auc": round(pt["pr_auc"], 4),
                "combined_auroc": round(pt["auroc"], 4),
                "combined_best_f1": round(pt["best_f1"], 4),
                "val_p95_recall": round(cm_vp95["recall"], 4),
                "val_p95_fpr": round(cm_vp95["fpr"], 4),
                "val_p95_f1": round(cm_vp95["f1"], 4),
                "missing_rate_pearson_r": round(miss_r, 4),
                **sc_vus,
            }
        )
        for pol, stats in (("best_f1_unadjusted", cm_best), ("val_p95_unsupervised", cm_vp95)):
            cm_test_rows.append(
                {
                    "method": m_name,
                    "threshold_policy": pol,
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
                }
            )
        print(
            f"  [{m_name:23s}] Test VUS-PR={comb_vus:.4f} | PR-AUC={pt['pr_auc']:.4f} | "
            f"AUROC={pt['auroc']:.4f} | BestF1={pt['best_f1']:.4f} | "
            f"ValP95_R={cm_vp95['recall']:.3f} FPR={cm_vp95['fpr']:.3f} | miss_r={miss_r:+.3f}"
        )

    t2_df = pd.DataFrame(t2_rows)
    cm_test_df = pd.DataFrame(cm_test_rows)
    t2_df.to_csv(paper_dir / "table2_heldout_test_comparison.csv", index=False, encoding="utf-8-sig")
    cm_test_df.to_csv(paper_dir / "test_confusion_matrices.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        paper_dir / "test_curves.npz",
        **{f"{m}|||{k}": v for m, d in curves_data.items() for k, v in d.items()},
    )

    # =========================================================================
    # Generate 5 Paper-Ready 300-DPI Figures
    # =========================================================================
    print("\n=== Generating 5 Paper Figures (300 DPI) ===")
    abl_df = pd.read_csv(paper_dir / "ablation_study.csv")
    stage1_df = pd.read_csv(paper_dir / "tuning_stage1_pca_scorer.csv")
    _plot_all_paper_figures(t1_df, t2_df, cm_test_df, curves_data, abl_df, stage1_df, fig_dir)
    print(f"Paper benchmark & figures saved to: {paper_dir}")


if __name__ == "__main__":
    main()
