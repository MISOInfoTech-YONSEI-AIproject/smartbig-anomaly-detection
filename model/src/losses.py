"""Mixed-type (continuous + binary) masked losses and robust per-channel calibration."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_semantic_feature_groups(feature_names: List[str]) -> Dict[str, List[int]]:
    """Group semantically linked channels (e.g., 6 posture one-hot cols -> 1 group)."""
    groups: Dict[str, List[int]] = {}
    for idx, name in enumerate(feature_names):
        if name.startswith("motion_"):
            groups.setdefault("motion", []).append(idx)
        elif name.startswith("posture_"):
            groups.setdefault("posture", []).append(idx)
        elif name == "immobility_raw":
            groups.setdefault("immobility", []).append(idx)
        elif name == "presence":
            groups.setdefault("presence", []).append(idx)
        elif name == "exit_flag":
            groups.setdefault("exit", []).append(idx)
        else:
            groups.setdefault(name, []).append(idx)
    return groups


class MixedTypeMaskedLoss(nn.Module):
    """Compute Huber loss on continuous features and BCE-with-logits on binary features.

    Strictly masks losses by ``eval_mask`` so missing cells (``eval_mask == 0``) contribute
    exact zero loss and zero gradient.
    """

    def __init__(
        self,
        continuous_idx: List[int],
        binary_idx: List[int],
        huber_delta: float = 1.0,
        binary_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.huber_delta = float(huber_delta)
        self.binary_weight = float(binary_weight)

    def elementwise_error(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        eval_mask: torch.Tensor,
        fill_unobserved_with_nan: bool = False,
    ) -> torch.Tensor:
        """Compute [..., F] element-wise loss (zero or NaN where eval_mask == 0)."""
        err = torch.zeros_like(pred)
        if self.continuous_idx:
            c_idx = self.continuous_idx
            c_err = F.smooth_l1_loss(
                pred[..., c_idx],
                target[..., c_idx],
                beta=self.huber_delta,
                reduction="none",
            )
            err[..., c_idx] = c_err
        if self.binary_idx:
            b_idx = self.binary_idx
            b_tgt = target[..., b_idx].clamp(0.0, 1.0)
            b_err = F.binary_cross_entropy_with_logits(
                pred[..., b_idx],
                b_tgt,
                reduction="none",
            )
            err[..., b_idx] = b_err * self.binary_weight

        obs = eval_mask > 0.5
        if fill_unobserved_with_nan:
            return torch.where(obs, err, torch.full_like(err, float("nan")))
        return err * eval_mask

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        eval_mask: torch.Tensor,
    ) -> torch.Tensor:
        total = pred.new_tensor(0.0)
        if self.continuous_idx:
            c_idx = self.continuous_idx
            m_c = eval_mask[..., c_idx]
            c_err = F.smooth_l1_loss(
                pred[..., c_idx],
                target[..., c_idx],
                beta=self.huber_delta,
                reduction="none",
            )
            denom_c = m_c.sum()
            if denom_c > 0:
                total = total + (c_err * m_c).sum() / denom_c

        if self.binary_idx:
            b_idx = self.binary_idx
            m_b = eval_mask[..., b_idx]
            b_tgt = target[..., b_idx].clamp(0.0, 1.0)
            b_err = F.binary_cross_entropy_with_logits(
                pred[..., b_idx],
                b_tgt,
                reduction="none",
            )
            denom_b = m_b.sum()
            if denom_b > 0:
                total = total + self.binary_weight * ((b_err * m_b).sum() / denom_b)

        return total


class PerChannelRobustScorer:
    """Calibrate per-channel errors with tail-quantile scaling & semantic group aggregation."""

    def __init__(
        self,
        max_z: float = 8.0,
        max_weight: float = 0.15,
        scale_quantile: float = 0.99,
        min_binary_scale: float = 0.5,
        binary_idx: Optional[List[int]] = None,
        feature_groups: Optional[Dict[str, List[int]]] = None,
        smooth_window: int = 1,
    ) -> None:
        self.max_z = float(max_z)
        self.max_weight = float(max_weight)
        self.scale_quantile = float(scale_quantile)
        self.min_binary_scale = float(min_binary_scale)
        self.binary_idx = list(binary_idx) if binary_idx is not None else []
        self.feature_groups = (
            {k: list(v) for k, v in feature_groups.items()}
            if feature_groups is not None
            else None
        )
        self.smooth_window = max(1, int(smooth_window))
        self.median: Optional[np.ndarray] = None
        self.iqr: Optional[np.ndarray] = None

    def fit(self, errors: np.ndarray, masks: np.ndarray) -> "PerChannelRobustScorer":
        """Fit per-channel median and tail scale strictly on observed train cells."""
        n_features = errors.shape[-1]
        median = np.zeros(n_features, dtype=np.float32)
        iqr = np.ones(n_features, dtype=np.float32)
        binary_set = set(self.binary_idx)

        for j in range(n_features):
            valid = (masks[..., j] > 0.5) & np.isfinite(errors[..., j])
            vals = errors[..., j][valid]
            if len(vals) == 0:
                continue
            median[j] = float(np.median(vals))
            q_hi = float(np.percentile(vals, self.scale_quantile * 100.0))
            std = float(np.std(vals))
            min_scale = self.min_binary_scale if j in binary_set else 1e-4
            iqr[j] = max(q_hi - median[j], std, min_scale)

        self.median = median
        self.iqr = iqr
        return self

    @staticmethod
    def _causal_moving_avg(scores: np.ndarray, window: int) -> np.ndarray:
        """Apply strictly causal rolling mean along the time axis (last axis)."""
        if window <= 1 or scores.ndim < 2:
            return scores.astype(np.float32)
        seq_len = scores.shape[-1]
        k = min(window, seq_len)
        cs = np.cumsum(scores.astype(np.float64), axis=-1)
        out = cs.copy()
        out[..., k:] = cs[..., k:] - cs[..., :-k]
        denom = np.minimum(np.arange(1, seq_len + 1, dtype=np.float64), float(k))
        return (out / denom).astype(np.float32)

    def score(
        self, errors: np.ndarray, masks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute calibrated timestep scores [..., T] and channel z-scores [..., T, F]."""
        if self.median is None or self.iqr is None:
            raise RuntimeError("PerChannelRobustScorer must be fitted before scoring.")

        obs = (masks > 0.5) & np.isfinite(errors)
        raw_z = np.where(obs, (errors - self.median) / self.iqr, 0.0)
        channel_z = np.where(obs, np.clip(raw_z, 0.0, self.max_z), 0.0).astype(
            np.float32
        )

        if self.feature_groups:
            grp_means = []
            grp_valids = []
            for ch_indices in self.feature_groups.values():
                if not ch_indices:
                    continue
                g_obs = obs[..., ch_indices]
                g_cnt = g_obs.sum(axis=-1)
                g_sum = channel_z[..., ch_indices].sum(axis=-1)
                g_mean = np.divide(g_sum, np.maximum(g_cnt, 1), dtype=np.float32)
                g_valid = g_cnt > 0
                grp_means.append(np.where(g_valid, g_mean, 0.0))
                grp_valids.append(g_valid)

            grp_stack = np.stack(grp_means, axis=-1)
            valid_stack = np.stack(grp_valids, axis=-1)
            obs_count = valid_stack.sum(axis=-1)
            mean_z = np.divide(
                grp_stack.sum(axis=-1),
                np.maximum(obs_count, 1),
                dtype=np.float32,
            )
            max_z = np.where(valid_stack, grp_stack, 0.0).max(axis=-1)
        else:
            obs_count = obs.sum(axis=-1)
            mean_z = np.divide(
                channel_z.sum(axis=-1),
                np.maximum(obs_count, 1),
                dtype=np.float32,
            )
            max_z = channel_z.max(axis=-1)

        combined = (1.0 - self.max_weight) * mean_z + self.max_weight * max_z
        timestep_scores = np.where(obs_count > 0, combined, 0.0).astype(np.float32)
        if self.smooth_window > 1:
            timestep_scores = self._causal_moving_avg(
                timestep_scores, self.smooth_window
            )
        return timestep_scores, channel_z
