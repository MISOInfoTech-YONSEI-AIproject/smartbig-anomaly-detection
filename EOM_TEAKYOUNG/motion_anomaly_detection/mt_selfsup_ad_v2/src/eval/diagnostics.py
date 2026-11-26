"""Reference-signal enrichment audit, clinical review candidate extraction, and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils import configure_matplotlib_korean, ensure_dir


def compute_reference_enrichment(
    val_meta_df: pd.DataFrame,
    scores_flat: np.ndarray,
    mask_3d: np.ndarray,
    top_pct: float = 0.05,
    label_prefix: str = "consensus",
) -> pd.DataFrame:
    """Compute top-k% lift across clinical/operational reference flags and missingness audit."""
    n = len(scores_flat)
    k = max(1, int(round(n * top_pct)))
    top_idx = np.argsort(scores_flat)[::-1][:k]
    is_top = np.zeros(n, dtype=bool)
    is_top[top_idx] = True

    immob = pd.to_numeric(val_meta_df["immobility_raw"], errors="coerce")
    immob_p95 = float(immob.quantile(0.95))

    signals: Dict[str, np.ndarray] = {
        "candidate_exit_label==1": (
            pd.to_numeric(val_meta_df["candidate_exit_label"], errors="coerce") == 1
        ).to_numpy(),
        f"immobility_raw>=p95({immob_p95:.0f}s)": (immob >= immob_p95).to_numpy(),
        "equipment_status=='고장'": (
            val_meta_df["equipment_status"].fillna("") == "고장"
        ).to_numpy(),
        "equipment_error_code!=''": (
            val_meta_df["equipment_error_code"].fillna("") != ""
        ).to_numpy(),
        "gateway_note!=''": (
            val_meta_df["gateway_note"].fillna("") != ""
        ).to_numpy(),
        "gateway_quality=='POOR'": (
            val_meta_df["gateway_quality_raw"].fillna("") == "POOR"
        ).to_numpy(),
        "motion_conflict==1": (
            pd.to_numeric(val_meta_df["motion_conflict"], errors="coerce") == 1
        ).to_numpy(),
        "gateway_conflict==1": (
            pd.to_numeric(val_meta_df["gateway_conflict"], errors="coerce") == 1
        ).to_numpy(),
        "posture_unmapped==1": (
            pd.to_numeric(val_meta_df["posture_unmapped"], errors="coerce") == 1
        ).to_numpy(),
        "sensor_join=='motion_only'": (
            val_meta_df["sensor_join_status"].fillna("") == "motion_only"
        ).to_numpy(),
    }

    obs_count = mask_3d.sum(axis=-1).ravel()
    rows = []
    for sig_name, sig_bool in signals.items():
        all_cnt = int(sig_bool.sum())
        top_cnt = int((sig_bool & is_top).sum())
        all_rate = float(all_cnt / n)
        top_rate = float(top_cnt / k)
        lift = float(top_rate / all_rate) if all_rate > 0 else 0.0
        rows.append(
            {
                "config": label_prefix,
                "signal": sig_name,
                "all_count": all_cnt,
                "top_count": top_cnt,
                "all_rate_pct": round(all_rate * 100.0, 3),
                "top_rate_pct": round(top_rate * 100.0, 3),
                "lift": round(lift, 3),
                "mean_obs_all": round(float(obs_count.mean()), 2),
                "mean_obs_top": round(float(obs_count[is_top].mean()), 2),
            }
        )

    return pd.DataFrame(rows)


def extract_clinical_review_candidates(
    val_meta_df: pd.DataFrame,
    consensus_scores: np.ndarray,
    per_model_ranks: Dict[str, np.ndarray],
    channel_z_dict: Dict[str, Optional[np.ndarray]],
    feature_names: List[str],
    patient_ids: np.ndarray,
    timestamps: np.ndarray,
    top_k: int = 50,
    nms_radius: int = 5,
    max_per_patient: int = 2,
) -> pd.DataFrame:
    """Extract top non-overlapping anomaly episodes for clinical reviewer labeling."""
    n_patients, seq_len = consensus_scores.shape
    flat_order = np.argsort(consensus_scores.ravel())[::-1]

    selected_peaks: List[Tuple[int, int]] = []
    patient_peaks: Dict[int, List[int]] = {}

    for flat_idx in flat_order:
        p = int(flat_idx // seq_len)
        t = int(flat_idx % seq_len)
        prev_ts = patient_peaks.get(p, [])
        if len(prev_ts) >= max_per_patient:
            continue
        if any(abs(t - pt) <= nms_radius for pt in prev_ts):
            continue
        patient_peaks.setdefault(p, []).append(t)
        selected_peaks.append((p, t))
        if len(selected_peaks) >= top_k:
            break

    valid_cz = [cz for cz in channel_z_dict.values() if cz is not None]
    mean_cz = np.mean(np.stack(valid_cz, axis=0), axis=0) if valid_cz else None

    records = []
    for rank_i, (p, t) in enumerate(selected_peaks, start=1):
        row_idx = p * seq_len + t
        meta = val_meta_df.iloc[row_idx]
        w_s = max(0, t - nms_radius)
        w_e = min(seq_len - 1, t + nms_radius)

        top3_str = ""
        if mean_cz is not None:
            cz_vec = mean_cz[p, t]
            top3_idx = np.argsort(cz_vec)[::-1][:3]
            parts = [
                f"{feature_names[j]}({cz_vec[j]:.2f})"
                for j in top3_idx
                if cz_vec[j] > 0.0
            ]
            top3_str = ", ".join(parts)

        rec: Dict[str, object] = {
            "rank": rank_i,
            "patient_id": str(patient_ids[p]),
            "row_id": str(meta["row_id"]),
            "peak_timestamp": str(timestamps[p, t]),
            "window_start_ts": str(timestamps[p, w_s]),
            "window_end_ts": str(timestamps[p, w_e]),
            "consensus_score": round(float(consensus_scores[p, t]), 5),
        }
        for m_name, m_ranks in per_model_ranks.items():
            rec[f"rank_{m_name}"] = round(float(m_ranks[p, t]), 4)

        rec["top3_driving_channels"] = top3_str
        for col in (
            "candidate_exit_label",
            "immobility_raw",
            "motion_index",
            "posture_raw",
            "gateway_c05",
            "gateway_c06",
            "gateway_c08",
            "gateway_quality_raw",
            "gateway_note",
            "equipment_status",
            "equipment_error_code",
            "motion_conflict",
            "gateway_conflict",
        ):
            val = meta[col] if col in meta.index else ""
            rec[col] = "" if pd.isna(val) else val

        # Blank fields ready for human clinical annotation
        rec["risk_label"] = ""
        rec["risk_type"] = ""
        rec["label_evidence"] = ""
        rec["label_reviewer"] = ""
        rec["label_reviewed_at"] = ""
        records.append(rec)

    return pd.DataFrame(records)


def plot_eda_overview(eda_stats: Dict[str, object], out_path: Path | str) -> Path:
    """Create 2x2 EDA overview chart covering missingness, postures, patient drift, immobility."""
    configure_matplotlib_korean()
    import matplotlib.pyplot as plt

    out = Path(out_path)
    ensure_dir(out.parent)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("환자 모니터링 통합 CSV v3 — 탐색적 데이터 분석 (EDA) 요약", fontsize=14, fontweight="bold")

    # (1) Feature missingness
    ax = axes[0, 0]
    miss_dict: Dict[str, float] = eda_stats["feature_missing_pct"]  # type: ignore[assignment]
    names = list(miss_dict.keys())
    vals = [miss_dict[k] for k in names]
    colors = ["#d95f02" if k.startswith("posture_") else ("#7570b3" if k.startswith("gateway_") else "#1b9e77") for k in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("결측률 (%)")
    ax.set_title("입력 피처 16종 결측률 (Track A/B)")
    ax.grid(axis="x", alpha=0.3)

    # (2) Posture distribution (mapped vs unmapped)
    ax = axes[0, 1]
    post_counts: Dict[str, int] = eda_stats["posture_raw_counts"]  # type: ignore[assignment]
    p_names = list(post_counts.keys())[:14]
    p_vals = [post_counts[k] for k in p_names]
    p_colors = ["#e7298a" if k in {"1", "2", "3", "4", "5", "6", "UPRIGHT", "<MISSING>"} else "#66a61e" for k in p_names]
    ax.bar(range(len(p_names)), p_vals, color=p_colors)
    ax.set_xticks(range(len(p_names)))
    ax.set_xticklabels(p_names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("관측 행 수")
    ax.set_title("posture_raw 분포 (초록: 매핑됨, 분홍: 미매핑/결측)")
    ax.grid(axis="y", alpha=0.3)

    # (3) Inter-patient baseline variation (box/hist of patient means)
    ax = axes[1, 0]
    p_means: Dict[str, List[float]] = eda_stats["patient_means_sample"]  # type: ignore[assignment]
    # Normalize each feature to [0, 1] range for multi-feature comparison boxplot
    box_data = []
    box_labels = []
    for col in ("motion_index", "gateway_c05", "gateway_c06", "gateway_c08"):
        arr = np.asarray(p_means[col], dtype=np.float64)
        arr = arr[np.isfinite(arr)]
        z = (arr - arr.mean()) / max(arr.std(), 1e-6)
        box_data.append(z)
        box_labels.append(f"{col}\n(μ={arr.mean():.1f}, σ={arr.std():.1f})")
    ax.boxplot(box_data, tick_labels=box_labels, showfliers=True)
    ax.set_ylabel("표준화 환자 평균 편차 (z)")
    ax.set_title("환자별 베이스라인 이질성 (1,000명 환자 평균 분포)")
    ax.grid(axis="y", alpha=0.3)

    # (4) Immobility step difference
    ax = axes[1, 1]
    imm_stats: Dict[str, float] = eda_stats["immobility_step_summary"]  # type: ignore[assignment]
    labels = ["+60초 증가", "감소/리셋 (<=0)", "기타 증가"]
    counts = [
        imm_stats["step_plus_60_pct"],
        imm_stats["step_reset_or_zero_pct"],
        imm_stats["step_other_pct"],
    ]
    ax.bar(labels, counts, color=["#386cb0", "#f0027f", "#bf5b17"])
    ax.set_ylabel("연속 시점 비율 (%)")
    ax.set_title("immobility_raw 연속 시점 변화량 (초 단위 검증)")
    for idx_b, v in enumerate(counts):
        ax.text(idx_b, v + 1.0, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_model_comparison(summary_df: pd.DataFrame, out_path: Path | str) -> Path:
    """Plot combined VUS-PR, scenario breakdown, and missingness correlation across configs."""
    configure_matplotlib_korean()
    import matplotlib.pyplot as plt

    out = Path(out_path)
    ensure_dir(out.parent)

    configs = summary_df[["track", "norm_mode"]].drop_duplicates().to_records(index=False)
    models = list(summary_df["model"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    fig.suptitle("비지도 이상탐지 모델·트랙·정규화 비교 (Validation 합성 벤치마크)", fontsize=13, fontweight="bold")

    # (1) Combined VUS-PR grouped bars
    ax = axes[0]
    x = np.arange(len(configs))
    width = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        sub = []
        for tr, nm in configs:
            row = summary_df[(summary_df["track"] == tr) & (summary_df["norm_mode"] == nm) & (summary_df["model"] == m)]
            sub.append(float(row["combined_vus_pr"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub, width=width, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{tr}\n({nm})" for tr, nm in configs], fontsize=8)
    ax.set_ylabel("Combined VUS-PR")
    ax.set_ylim(0, 1.05)
    ax.set_title("종합 VUS-PR 비교")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (2) Scenario breakdown heatmap for best track/norm per model
    ax = axes[1]
    sc_cols = [
        "spike_burst_vus_pr",
        "prolonged_freeze_vus_pr",
        "channel_contradiction_vus_pr",
        "contextual_drift_vus_pr",
    ]
    sc_labels = ["급변\n(Spike)", "장기부동\n(Freeze)", "채널모순\n(Contradict)", "문맥이탈\n(Drift)"]
    best_rows = summary_df.sort_values("combined_vus_pr", ascending=False).groupby(["track", "model"], as_index=False).first()
    heat_labels = [f"{r['track'][:7]}|{r['model']}" for _, r in best_rows.iterrows()]
    heat_mat = best_rows[sc_cols].to_numpy(dtype=np.float64)
    im = ax.imshow(heat_mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(sc_labels)))
    ax.set_xticklabels(sc_labels, fontsize=8)
    ax.set_yticks(range(len(heat_labels)))
    ax.set_yticklabels(heat_labels, fontsize=8)
    ax.set_title("시나리오별 VUS-PR (트랙×모델 최고 정규화)")
    for r_i in range(heat_mat.shape[0]):
        for c_i in range(heat_mat.shape[1]):
            val = heat_mat[r_i, c_i]
            ax.text(c_i, r_i, f"{val:.2f}", ha="center", va="center", color="white" if val > 0.55 else "black", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (3) Missingness bias audit (Pearson r vs missing rate)
    ax = axes[2]
    for i, m in enumerate(models):
        sub = []
        for tr, nm in configs:
            row = summary_df[(summary_df["track"] == tr) & (summary_df["norm_mode"] == nm) & (summary_df["model"] == m)]
            sub.append(float(row["missing_rate_pearson_r"].iloc[0]) if len(row) else 0.0)
        ax.bar(x + (i - (len(models) - 1) / 2) * width, sub, width=width, label=m)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.axhline(0.35, color="red", linestyle="--", linewidth=0.8, label="주의선 (±0.35)")
    ax.axhline(-0.35, color="red", linestyle="--", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{tr}\n({nm})" for tr, nm in configs], fontsize=8)
    ax.set_ylabel("점수-결측률 상관계수 (r)")
    ax.set_ylim(-0.6, 0.6)
    ax.set_title("결측 편향(Missingness Bias) 감사")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_top_anomaly_timelines(
    val_meta_df: pd.DataFrame,
    consensus_scores: np.ndarray,
    per_model_ranks: Dict[str, np.ndarray],
    mask_3d: np.ndarray,
    patient_ids: np.ndarray,
    out_path: Path | str,
    title_suffix: str = "",
    n_patients: int = 4,
) -> Path:
    """Plot top-n validation patients' consensus anomaly score and key sensor traces."""
    configure_matplotlib_korean()
    import matplotlib.pyplot as plt

    out = Path(out_path)
    ensure_dir(out.parent)

    seq_len = consensus_scores.shape[1]
    peak_per_p = consensus_scores.max(axis=1)
    top_p_indices = np.argsort(peak_per_p)[::-1][:n_patients]

    fig, axes = plt.subplots(n_patients, 1, figsize=(14, 3.2 * n_patients), sharex=True)
    if n_patients == 1:
        axes = [axes]
    fig.suptitle(f"상위 이상 후보 환자 시계열 타임라인 {title_suffix}", fontsize=13, fontweight="bold")

    t_axis = np.arange(seq_len)
    for ax_idx, p in enumerate(top_p_indices):
        ax = axes[ax_idx]
        s_row = p * seq_len
        e_row = s_row + seq_len
        sub_df = val_meta_df.iloc[s_row:e_row]

        ax.plot(t_axis, consensus_scores[p], color="#d62728", linewidth=2.0, label="Consensus Rank")
        for m_name, m_arr in per_model_ranks.items():
            ax.plot(t_axis, m_arr[p], linewidth=0.9, alpha=0.55, linestyle="--", label=m_name)

        miss_rate = 1.0 - mask_3d[p].mean(axis=-1)
        ax.fill_between(t_axis, 0, miss_rate, color="gray", alpha=0.18, label="행 결측률")

        # Mark candidate_exit_label == 1 on secondary axis or markers
        exit_idx = np.flatnonzero(pd.to_numeric(sub_df["candidate_exit_label"], errors="coerce").to_numpy() == 1)
        if len(exit_idx) > 0:
            ax.scatter(exit_idx, np.full_like(exit_idx, 1.02, dtype=float), marker="v", color="purple", s=30, label="exit_flag=1")

        ax2 = ax.twinx()
        motion = pd.to_numeric(sub_df["motion_index"], errors="coerce").to_numpy()
        ax2.plot(t_axis, motion, color="#1f77b4", alpha=0.5, linewidth=1.0, label="motion_index")
        ax2.set_ylabel("motion_index", color="#1f77b4", fontsize=8)
        ax2.set_ylim(-0.05, 1.1)

        peak_t = int(np.argmax(consensus_scores[p]))
        ax.set_title(f"환자 {patient_ids[p]} | 최고 합의 점수={consensus_scores[p, peak_t]:.3f} (t={peak_t}분)", fontsize=10)
        ax.set_ylabel("이상 순위 / 결측률")
        ax.set_ylim(0.0, 1.08)
        ax.grid(alpha=0.25)
        if ax_idx == 0:
            ax.legend(loc="upper left", ncol=4, fontsize=7.5)

    axes[-1].set_xlabel("관측 경과 시간 (분, 0~179)")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_reference_enrichment(enrichment_df: pd.DataFrame, out_path: Path | str) -> Path:
    """Plot top-5% reference signal lift comparison across configurations."""
    configure_matplotlib_korean()
    import matplotlib.pyplot as plt

    out = Path(out_path)
    ensure_dir(out.parent)

    configs = list(enrichment_df["config"].unique())
    signals = list(enrichment_df["signal"].unique())

    fig, ax = plt.subplots(figsize=(11, 6))
    y = np.arange(len(signals))
    height = 0.8 / max(1, len(configs))

    for i, cfg in enumerate(configs):
        sub = enrichment_df[enrichment_df["config"] == cfg].set_index("signal")
        lifts = [float(sub.loc[s, "lift"]) if s in sub.index else 0.0 for s in signals]
        ax.barh(y + (i - (len(configs) - 1) / 2) * height, lifts, height=height, label=cfg)

    ax.axvline(1.0, color="black", linestyle="--", linewidth=1.0, label="기준선 (Lift = 1.0)")
    ax.set_yticks(y)
    ax.set_yticklabels(signals, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("상위 5% 이상 구간 농축 배수 (Lift = Top5% 비율 / 전체 비율)")
    ax.set_title("라벨 미존재 Validation 구간 — 참고 임상·운영 신호 교차 검증 (Top 5% Lift)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices(
    cm_df: pd.DataFrame,
    track: str,
    norm_mode: str,
    out_path: Path | str,
) -> Path:
    """Plot 2x5 grid of row-normalized confusion matrices across 2 policies and 5 models."""
    configure_matplotlib_korean()
    import matplotlib.pyplot as plt

    out = Path(out_path)
    ensure_dir(out.parent)

    sub = cm_df[(cm_df["track"] == track) & (cm_df["norm_mode"] == norm_mode)]
    policies = [
        ("best_f1_unadjusted", "Best-F1\n(비보정 최적 임계값)"),
        ("unsupervised_clean_p95", "Clean Val p95\n(상위 5% 경보 예산)"),
    ]
    models = [
        "masked_pca",
        "saits_ad",
        "grud_hybrid",
        "selfsup_ad",
        "consensus_rank_ensemble",
    ]
    short_names = {
        "masked_pca": "Masked PCA",
        "saits_ad": "SAITS AD",
        "grud_hybrid": "GRU-D Hybrid",
        "selfsup_ad": "SelfSup AD",
        "consensus_rank_ensemble": "Consensus Ensemble",
    }

    fig, axes = plt.subplots(2, 5, figsize=(21, 8.8))
    fig.suptitle(
        f"혼동 행렬 (Confusion Matrix) — {track} | {norm_mode}\n"
        "Validation 합성 이상 벤치마크 (150명, 27,000시점) — 실제 임상 정답(risk_label) 아님",
        fontsize=13,
        fontweight="bold",
    )

    for r_i, (pol_key, pol_label) in enumerate(policies):
        for c_j, m_key in enumerate(models):
            ax = axes[r_i, c_j]
            match = sub[(sub["threshold_policy"] == pol_key) & (sub["model"] == m_key)]
            if len(match) == 0:
                ax.axis("off")
                continue
            row = match.iloc[0]
            mat = np.array(
                [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]],
                dtype=np.int64,
            )
            row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
            norm_mat = mat / row_sums

            ax.imshow(norm_mat, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
            for ii in range(2):
                for jj in range(2):
                    val = mat[ii, jj]
                    pct = norm_mat[ii, jj] * 100.0
                    txt_color = "white" if norm_mat[ii, jj] > 0.55 else "black"
                    ax.text(
                        jj,
                        ii,
                        f"{val:,}\n({pct:.1f}%)",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=9,
                        fontweight="bold",
                    )

            ax.set_xticks([0, 1])
            ax.set_xticklabels(["예측 정상(0)", "예측 이상(1)"], fontsize=8.5)
            ax.set_yticks([0, 1])
            if c_j == 0:
                ax.set_yticklabels(["실제 정상(0)", "실제 이상(1)"], fontsize=8.5)
                ax.set_ylabel(pol_label, fontsize=9.5, fontweight="bold")
            else:
                ax.set_yticklabels(["", ""])

            ax.set_title(
                f"{short_names[m_key]}\n"
                f"P={row['precision']:.3f} R={row['recall']:.3f} "
                f"F1={row['f1']:.3f} FPR={row['fpr']:.3f}",
                fontsize=9,
            )

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
