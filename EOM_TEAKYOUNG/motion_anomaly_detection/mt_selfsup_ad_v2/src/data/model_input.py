"""v3-compliant CSV loader, train-only scaler, and sequence/window builders.

Follows the specification in ``모델 입력용 통합 CSV v3.md``:
- Separates raw observations from explicit binary ``feature_mask`` tensors.
- Fits normalization statistics strictly on ``split == 'train'`` observed cells.
- Supports Track A (official 13 core features) and Track B (core 13 + gateway 3).
- Supports ``global`` scaling and ``hybrid_instance`` patient-level centering.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from configs.default import (
    BINARY_CORE_FEATURES,
    GATEWAY_3_FEATURES,
    PATIENT_CENTER_FEATURES,
    REFERENCE_META_COLUMNS,
    TRACK_FEATURES,
)


@dataclass
class ScalerStats:
    """Feature scaling statistics fitted solely on train observed values."""

    feature_names: List[str]
    continuous_idx: List[int]
    binary_idx: List[int]
    mean: np.ndarray
    std: np.ndarray
    median: np.ndarray
    iqr: np.ndarray
    train_row_count: int
    train_obs_counts: np.ndarray


@dataclass
class PatientBatch:
    """Full-sequence [N_patients, 180, F] batch with metadata and time deltas."""

    split: str
    norm_mode: str
    X: np.ndarray
    mask: np.ndarray
    deltas: np.ndarray
    patient_ids: np.ndarray
    sequence_ids: np.ndarray
    row_ids: np.ndarray
    timestamps: np.ndarray
    meta_df: pd.DataFrame
    feature_names: List[str]
    continuous_idx: List[int]
    binary_idx: List[int]


@dataclass
class WindowBatch:
    """Windowed [N_windows, window_size, F] batch with mapping back to patients."""

    X: np.ndarray
    mask: np.ndarray
    deltas: np.ndarray
    patient_indices: np.ndarray
    start_steps: np.ndarray
    n_patients: int
    seq_len: int
    window_size: int
    stride: int
    feature_names: List[str]
    continuous_idx: List[int]
    binary_idx: List[int]


def _verify_table_invariants(
    df: pd.DataFrame,
    feature_names: List[str],
    seq_len: int = 180,
) -> None:
    """Validate sorting, fixed sequence length, split integrity, and mask consistency."""
    if len(df) == 0:
        raise ValueError("Loaded CSV is empty.")

    # Check (patient_id, timestamp) ordering without mutating df.
    keys = list(zip(df["patient_id"].tolist(), df["timestamp"].tolist()))
    if any(keys[i] <= keys[i - 1] for i in range(1, len(keys))):
        raise ValueError("CSV rows are not strictly sorted by (patient_id, timestamp).")

    seq_sizes = df.groupby("sequence_id", sort=False).size()
    if not (seq_sizes == seq_len).all():
        bad = seq_sizes[seq_sizes != seq_len].head(5).to_dict()
        raise ValueError(f"Expected every sequence_id to have length {seq_len}, got {bad}")

    split_nunique = df.groupby("sequence_id", sort=False)["split"].nunique()
    if not (split_nunique == 1).all():
        raise ValueError("Found sequence_id spanning multiple splits.")

    for col in feature_names:
        mask_col = f"{col}_mask"
        if mask_col not in df.columns:
            raise KeyError(f"Missing expected mask column: {mask_col}")
        obs_arr = df[col].notna().to_numpy(dtype=np.int8)
        mask_arr = df[mask_col].to_numpy(dtype=np.int8)
        if not np.array_equal(obs_arr, mask_arr):
            n_diff = int(np.sum(obs_arr != mask_arr))
            raise ValueError(f"Mask mismatch in {col}: {n_diff} rows differ from {mask_col}.")


def load_table(
    csv_path: Path | str,
    track: str = "track_a_core13",
    mask_poor_negative_gateway: bool = True,
    seq_len: int = 180,
    verify_invariants: bool = True,
) -> Dict[str, object]:
    """Read CSV and extract validated feature values, binary masks, and reference metadata."""
    if track not in TRACK_FEATURES:
        raise ValueError(f"Unknown track '{track}'. Choose from {list(TRACK_FEATURES)}")

    feature_names = list(TRACK_FEATURES[track])
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, low_memory=False)

    if verify_invariants:
        _verify_table_invariants(df, feature_names=feature_names, seq_len=seq_len)

    values = df[feature_names].to_numpy(dtype=np.float32, copy=True)
    mask_cols = [f"{col}_mask" for col in feature_names]
    masks = df[mask_cols].to_numpy(dtype=np.float32, copy=True)

    poor_negative_masked_count = 0
    if mask_poor_negative_gateway and "gateway_quality_raw" in df.columns:
        is_poor = (df["gateway_quality_raw"] == "POOR").to_numpy()
        for j, col in enumerate(feature_names):
            if col in GATEWAY_3_FEATURES:
                col_vals = values[:, j]
                bad = is_poor & (~np.isnan(col_vals)) & (col_vals < 0.0)
                n_bad = int(np.sum(bad))
                if n_bad > 0:
                    values[bad, j] = np.nan
                    masks[bad, j] = 0.0
                    poor_negative_masked_count += n_bad

    binary_set = set(BINARY_CORE_FEATURES)
    continuous_idx = [i for i, c in enumerate(feature_names) if c not in binary_set]
    binary_idx = [i for i, c in enumerate(feature_names) if c in binary_set]

    meta_cols = [c for c in REFERENCE_META_COLUMNS if c in df.columns]
    meta_df = df[meta_cols].copy()

    return {
        "values": values,
        "masks": masks,
        "splits": df["split"].to_numpy(),
        "patient_ids": df["patient_id"].to_numpy(),
        "sequence_ids": df["sequence_id"].to_numpy(),
        "row_ids": df["row_id"].to_numpy(),
        "timestamps": df["timestamp"].to_numpy(),
        "feature_names": feature_names,
        "continuous_idx": continuous_idx,
        "binary_idx": binary_idx,
        "poor_negative_masked_count": poor_negative_masked_count,
        "meta_df": meta_df,
        "n_rows": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()),
        "seq_len": seq_len,
    }


def fit_scaler(
    values: np.ndarray,
    masks: np.ndarray,
    splits: np.ndarray,
    feature_names: List[str],
    continuous_idx: List[int],
) -> ScalerStats:
    """Fit mean/std and median/IQR strictly on ``splits == 'train'`` and ``masks == 1``."""
    train_mask_rows = splits == "train"
    n_train = int(np.sum(train_mask_rows))
    if n_train == 0:
        raise ValueError("Cannot fit scaler: no rows with split == 'train'.")

    n_features = values.shape[1]
    mean = np.zeros(n_features, dtype=np.float32)
    std = np.ones(n_features, dtype=np.float32)
    median = np.zeros(n_features, dtype=np.float32)
    iqr = np.ones(n_features, dtype=np.float32)
    obs_counts = np.zeros(n_features, dtype=np.int64)

    continuous_set = set(continuous_idx)
    binary_idx = [j for j in range(n_features) if j not in continuous_set]

    for j in range(n_features):
        valid = train_mask_rows & (masks[:, j] > 0.5) & (~np.isnan(values[:, j]))
        obs_counts[j] = int(np.sum(valid))
        if j in continuous_set:
            if obs_counts[j] == 0:
                raise ValueError(f"Feature '{feature_names[j]}' has 0 observed values in train.")
            col_vals = values[valid, j].astype(np.float64)
            mean[j] = float(np.mean(col_vals))
            std[j] = max(float(np.std(col_vals)), 1e-6)
            median[j] = float(np.median(col_vals))
            q25, q75 = np.percentile(col_vals, [25.0, 75.0])
            iqr[j] = max(float(q75 - q25), 1e-6)

    return ScalerStats(
        feature_names=list(feature_names),
        continuous_idx=list(continuous_idx),
        binary_idx=binary_idx,
        mean=mean,
        std=std,
        median=median,
        iqr=iqr,
        train_row_count=n_train,
        train_obs_counts=obs_counts,
    )


def compute_time_deltas(masks: np.ndarray, norm_scale: float = 30.0) -> np.ndarray:
    """Compute GRU-D elapsed steps since last observation for [N_p, T, F] masks."""
    n_patients, seq_len, n_features = masks.shape
    deltas = np.zeros((n_patients, seq_len, n_features), dtype=np.float32)
    for t in range(1, seq_len):
        prev_obs = masks[:, t - 1, :] > 0.5
        deltas[:, t, :] = np.where(prev_obs, 1.0, deltas[:, t - 1, :] + 1.0)
    return (deltas / float(norm_scale)).astype(np.float32)


def transform_sequences(
    patient_values: np.ndarray,
    patient_masks: np.ndarray,
    scaler: ScalerStats,
    feature_names: List[str],
    continuous_idx: List[int],
    norm_mode: str = "global",
    min_patient_obs: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Scale continuous features and zero-fill missing positions while preserving masks.

    Binary features keep exact {0.0, 1.0} values where observed.
    In ``hybrid_instance`` mode, channels in ``PATIENT_CENTER_FEATURES`` are centered by
    each patient's own observed median (falling back to ``scaler.median`` when a patient
    has fewer than ``min_patient_obs`` valid observations) and divided by ``scaler.std``.
    """
    if norm_mode not in {"global", "hybrid_instance"}:
        raise ValueError(f"Unsupported norm_mode '{norm_mode}'.")

    n_patients, seq_len, n_features = patient_values.shape
    scaled = np.zeros((n_patients, seq_len, n_features), dtype=np.float32)
    masks_clean = (patient_masks > 0.5).astype(np.float32)
    continuous_set = set(continuous_idx)
    patient_center_set = set(PATIENT_CENTER_FEATURES)

    for j in range(n_features):
        fname = feature_names[j]
        obs_j = masks_clean[:, :, j] > 0.5
        raw_j = np.where(obs_j, patient_values[:, :, j], 0.0)

        if j in continuous_set:
            if norm_mode == "hybrid_instance" and fname in patient_center_set:
                centers = np.full(n_patients, scaler.median[j], dtype=np.float32)
                for i in range(n_patients):
                    valid_i = obs_j[i]
                    if int(np.sum(valid_i)) >= min_patient_obs:
                        centers[i] = float(np.median(raw_j[i, valid_i]))
                scaled_j = (raw_j - centers[:, None]) / scaler.std[j]
            else:
                scaled_j = (raw_j - scaler.mean[j]) / scaler.std[j]
            scaled[:, :, j] = np.where(obs_j, scaled_j, 0.0)
        else:
            # Preserve exact {0.0, 1.0} values for binary targets.
            scaled[:, :, j] = np.where(obs_j, raw_j, 0.0)

    if np.isnan(scaled).any() or np.isinf(scaled).any():
        raise ValueError("Scaled sequence contains NaN or Inf values.")
    return scaled.astype(np.float32), masks_clean


def load_patient_sequences(
    table: Dict[str, object],
    scaler: ScalerStats,
    split: str,
    norm_mode: str = "global",
    min_patient_obs: int = 10,
) -> PatientBatch:
    """Slice one split ('train', 'validation', or 'test') into [N_p, 180, F]."""
    splits = table["splits"]
    idx = np.flatnonzero(splits == split)
    if len(idx) == 0:
        raise ValueError(f"No rows found for split='{split}'.")

    seq_len = int(table["seq_len"])
    if len(idx) % seq_len != 0:
        raise ValueError(f"Split '{split}' row count {len(idx)} not divisible by {seq_len}.")

    n_patients = len(idx) // seq_len
    feature_names: List[str] = table["feature_names"]
    n_features = len(feature_names)

    patient_ids_2d = table["patient_ids"][idx].reshape(n_patients, seq_len)
    seq_ids_2d = table["sequence_ids"][idx].reshape(n_patients, seq_len)
    if not np.all(patient_ids_2d == patient_ids_2d[:, :1]):
        raise ValueError(f"Patient boundary misalignment detected in split '{split}'.")
    if not np.all(seq_ids_2d == seq_ids_2d[:, :1]):
        raise ValueError(f"Sequence boundary misalignment detected in split '{split}'.")

    raw_vals = table["values"][idx].reshape(n_patients, seq_len, n_features)
    raw_masks = table["masks"][idx].reshape(n_patients, seq_len, n_features)

    X_scaled, masks_clean = transform_sequences(
        patient_values=raw_vals,
        patient_masks=raw_masks,
        scaler=scaler,
        feature_names=feature_names,
        continuous_idx=table["continuous_idx"],
        norm_mode=norm_mode,
        min_patient_obs=min_patient_obs,
    )
    deltas = compute_time_deltas(masks_clean)

    meta_df = table["meta_df"].iloc[idx].reset_index(drop=True)

    return PatientBatch(
        split=split,
        norm_mode=norm_mode,
        X=X_scaled,
        mask=masks_clean,
        deltas=deltas,
        patient_ids=patient_ids_2d[:, 0],
        sequence_ids=seq_ids_2d[:, 0],
        row_ids=table["row_ids"][idx].reshape(n_patients, seq_len),
        timestamps=table["timestamps"][idx].reshape(n_patients, seq_len),
        meta_df=meta_df,
        feature_names=feature_names,
        continuous_idx=list(table["continuous_idx"]),
        binary_idx=list(table["binary_idx"]),
    )


def load_sequences(
    patient_batch: PatientBatch,
    window_size: int = 30,
    stride: int = 30,
) -> WindowBatch:
    """Extract [N_w, window_size, F] windows from a PatientBatch without crossing patients."""
    n_patients, seq_len, n_features = patient_batch.X.shape
    starts = list(range(0, seq_len - window_size + 1, stride))
    if starts[-1] != seq_len - window_size:
        starts.append(seq_len - window_size)

    n_win_per_p = len(starts)
    total_windows = n_patients * n_win_per_p

    X_win = np.empty((total_windows, window_size, n_features), dtype=np.float32)
    M_win = np.empty((total_windows, window_size, n_features), dtype=np.float32)
    D_win = np.empty((total_windows, window_size, n_features), dtype=np.float32)
    p_idx_out = np.empty(total_windows, dtype=np.int64)
    start_out = np.empty(total_windows, dtype=np.int64)

    cursor = 0
    for p_idx in range(n_patients):
        for s in starts:
            e = s + window_size
            X_win[cursor] = patient_batch.X[p_idx, s:e]
            M_win[cursor] = patient_batch.mask[p_idx, s:e]
            D_win[cursor] = patient_batch.deltas[p_idx, s:e]
            p_idx_out[cursor] = p_idx
            start_out[cursor] = s
            cursor += 1

    return WindowBatch(
        X=X_win,
        mask=M_win,
        deltas=D_win,
        patient_indices=p_idx_out,
        start_steps=start_out,
        n_patients=n_patients,
        seq_len=seq_len,
        window_size=window_size,
        stride=stride,
        feature_names=list(patient_batch.feature_names),
        continuous_idx=list(patient_batch.continuous_idx),
        binary_idx=list(patient_batch.binary_idx),
    )


def stitch_window_scores(
    window_arr: np.ndarray,
    patient_indices: np.ndarray,
    start_steps: np.ndarray,
    n_patients: int,
    seq_len: int = 180,
) -> np.ndarray:
    """Average overlapping window outputs [N_w, W, ...] back to [N_p, seq_len, ...].

    NaN entries (e.g., unobserved positions) are ignored in the overlap mean and remain
    NaN only if every covering window had NaN at that position.
    """
    window_size = window_arr.shape[1]
    extra_shape = window_arr.shape[2:]
    sums = np.zeros((n_patients, seq_len, *extra_shape), dtype=np.float64)
    counts = np.zeros((n_patients, seq_len, *extra_shape), dtype=np.float64)

    for idx in range(window_arr.shape[0]):
        p = int(patient_indices[idx])
        s = int(start_steps[idx])
        e = s + window_size
        chunk = window_arr[idx]
        valid = ~np.isnan(chunk)
        sums[p, s:e] += np.where(valid, chunk, 0.0)
        counts[p, s:e] += valid.astype(np.float64)

    out = np.full((n_patients, seq_len, *extra_shape), np.nan, dtype=np.float32)
    nonzero = counts > 0
    out[nonzero] = (sums[nonzero] / counts[nonzero]).astype(np.float32)
    return out
