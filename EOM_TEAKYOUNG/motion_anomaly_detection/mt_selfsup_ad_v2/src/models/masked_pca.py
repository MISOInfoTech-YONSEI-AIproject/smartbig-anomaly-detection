"""Masked context-patch PCA anomaly detector (TSB-AD linear subspace baseline)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import PCA

from configs.default import MaskedPCAConfig
from src.data.model_input import PatientBatch
from src.models.losses import PerChannelRobustScorer


class MaskedPCADetector:
    """Patch-based PCA subspace detector that evaluates center-step observed error."""

    def __init__(
        self,
        continuous_idx: List[int],
        binary_idx: List[int],
        config: Optional[MaskedPCAConfig] = None,
        scorer_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.cfg = config or MaskedPCAConfig()
        self.feature_mean: Optional[np.ndarray] = None
        self.feature_std: Optional[np.ndarray] = None
        self.pca: Optional[PCA] = None
        sk = dict(scorer_kwargs or {})
        sk.setdefault("binary_idx", self.binary_idx)
        self.scorer = PerChannelRobustScorer(**sk)

    def _build_patches(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Build [N_p * T, patch_len * F] standardized context patches with 0 for missing."""
        assert self.feature_mean is not None and self.feature_std is not None
        n_patients, seq_len, n_features = X.shape
        normed = np.where(
            mask > 0.5,
            (X - self.feature_mean) / self.feature_std,
            0.0,
        ).astype(np.float32)
        if self.binary_idx and self.cfg.binary_scale_weight != 1.0:
            normed[:, :, self.binary_idx] *= float(self.cfg.binary_scale_weight)

        pad = self.cfg.patch_len // 2
        padded = np.pad(normed, ((0, 0), (pad, pad), (0, 0)), mode="constant", constant_values=0.0)
        shifts = [padded[:, offset : offset + seq_len, :] for offset in range(self.cfg.patch_len)]
        patches = np.concatenate(shifts, axis=-1)  # [N_p, T, patch_len * F]
        return patches.reshape(n_patients * seq_len, self.cfg.patch_len * n_features)

    def _center_errors(
        self, X: np.ndarray, mask: np.ndarray, patches: np.ndarray
    ) -> np.ndarray:
        """Project patches through PCA and compute center-step masked error [N_p, T, F]."""
        assert self.pca is not None and self.feature_mean is not None and self.feature_std is not None
        n_patients, seq_len, n_features = X.shape
        proj = self.pca.transform(patches)
        recon_patches = self.pca.inverse_transform(proj)

        pad = self.cfg.patch_len // 2
        center_start = pad * n_features
        center_normed = recon_patches[:, center_start : center_start + n_features].copy()
        if self.binary_idx and self.cfg.binary_scale_weight != 1.0:
            inv_w = 1.0 / max(float(self.cfg.binary_scale_weight), 1e-6)
            center_normed[:, self.binary_idx] *= inv_w
        center_recon = (
            center_normed.reshape(n_patients, seq_len, n_features) * self.feature_std
            + self.feature_mean
        )

        errors = np.full((n_patients, seq_len, n_features), np.nan, dtype=np.float32)
        diff = center_recon - X
        abs_diff = np.abs(diff)
        # Huber-like on continuous, L1 on binary for bounded linear PCA projections
        for j in self.continuous_idx:
            d = abs_diff[:, :, j]
            e = np.where(d < 1.0, 0.5 * (d ** 2), d - 0.5)
            errors[:, :, j] = np.where(mask[:, :, j] > 0.5, e, np.nan)
        for j in self.binary_idx:
            e = abs_diff[:, :, j]
            errors[:, :, j] = np.where(mask[:, :, j] > 0.5, e, np.nan)
        return errors

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Fit feature normalization, PCA subspace, and robust scorer on train only."""
        X_tr, M_tr = train_batch.X, train_batch.mask
        n_features = X_tr.shape[-1]
        mean = np.zeros(n_features, dtype=np.float32)
        std = np.ones(n_features, dtype=np.float32)
        for j in range(n_features):
            vals = X_tr[:, :, j][M_tr[:, :, j] > 0.5]
            if len(vals) > 0:
                mean[j] = float(np.mean(vals))
                std[j] = max(float(np.std(vals)), 1e-4)

        self.feature_mean = mean
        self.feature_std = std

        patches_tr = self._build_patches(X_tr, M_tr)
        n_comp: Any = self.cfg.n_components
        if isinstance(n_comp, int) and n_comp > min(patches_tr.shape):
            n_comp = min(patches_tr.shape)

        self.pca = PCA(n_components=n_comp, random_state=seed)
        self.pca.fit(patches_tr)

        train_err = self._center_errors(X_tr, M_tr, patches_tr)
        self.scorer.fit(train_err, M_tr)

        val_recon = None
        if val_batch is not None:
            patches_val = self._build_patches(val_batch.X, val_batch.mask)
            val_err = self._center_errors(val_batch.X, val_batch.mask, patches_val)
            val_recon = float(np.nanmean(val_err))

        return {
            "n_components": int(self.pca.n_components_),
            "explained_variance_ratio_sum": float(self.pca.explained_variance_ratio_.sum()),
            "train_mean_loss": float(np.nanmean(train_err)),
            "val_mean_loss": val_recon,
        }

    def score_sequences(
        self, X: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Score arbitrary [N_p, T, F] arrays without fitting."""
        patches = self._build_patches(X, mask)
        errors = self._center_errors(X, mask, patches)
        return self.scorer.score(errors, mask)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        """Compute anomaly scores and channel z-scores for a PatientBatch."""
        scores, channel_z = self.score_sequences(batch.X, batch.mask)
        return {
            "scores": scores,
            "channel_z": channel_z,
            "has_channel_attribution": True,
        }
