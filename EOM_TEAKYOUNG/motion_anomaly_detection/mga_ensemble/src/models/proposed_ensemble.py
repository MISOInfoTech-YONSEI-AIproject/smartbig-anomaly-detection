"""Proposed Tuned MGA-Ensemble (Group-Calibrated Masked PCA + Multi-Horizon Causal GRU-D).

100% pure-unsupervised, strictly inductive anomaly detector:
- Zero synthetic-prior leakage during training.
- Semantic feature-group + tail-quantile calibration prevents rare binary FP saturation.
- Train-only tail-normalized Z-fusion preserves unbounded extreme anomaly tails without
  evaluation-batch rank leakage, paired with causal EMA for temporal persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from configs.default import GRUDHybridConfig, MaskedPCAConfig
from src.data.model_input import PatientBatch
from src.models.grud_hybrid import GRUDHybridAD
from src.models.losses import build_semantic_feature_groups
from src.models.masked_pca import MaskedPCADetector


@dataclass
class ProposedEnsembleConfig:
    w_pca: float = 0.70
    ema_alpha: float = 0.70
    scale_quantile: float = 0.99
    min_binary_scale: float = 0.5
    max_weight: float = 0.15
    max_z: float = 8.0
    use_semantic_groups: bool = True


class ProposedMGAEnsemble:
    """Group-Calibrated Masked PCA + Multi-Horizon Causal GRU-D Hybrid Ensemble."""

    def __init__(
        self,
        feature_names: List[str],
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        pca_config: Optional[MaskedPCAConfig] = None,
        grud_config: Optional[GRUDHybridConfig] = None,
        ens_config: Optional[ProposedEnsembleConfig] = None,
    ) -> None:
        self.feature_names = list(feature_names)
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.pca_cfg = pca_config or MaskedPCAConfig()
        self.grud_cfg = grud_config or GRUDHybridConfig()
        self.ens_cfg = ens_config or ProposedEnsembleConfig()

        groups = (
            build_semantic_feature_groups(self.feature_names)
            if self.ens_cfg.use_semantic_groups
            else None
        )
        scorer_kwargs: Dict[str, Any] = {
            "max_z": self.ens_cfg.max_z,
            "max_weight": self.ens_cfg.max_weight,
            "scale_quantile": self.ens_cfg.scale_quantile,
            "min_binary_scale": self.ens_cfg.min_binary_scale,
            "binary_idx": self.binary_idx,
            "feature_groups": groups,
            "smooth_window": 1,
        }

        self.pca_det = MaskedPCADetector(
            continuous_idx=self.continuous_idx,
            binary_idx=self.binary_idx,
            config=self.pca_cfg,
            scorer_kwargs=scorer_kwargs,
        )
        self.grud_det = GRUDHybridAD(
            n_features=len(self.feature_names),
            continuous_idx=self.continuous_idx,
            binary_idx=self.binary_idx,
            device=self.device,
            config=self.grud_cfg,
            scorer_kwargs=scorer_kwargs,
        )
        self.pca_med: Optional[float] = None
        self.pca_scale: Optional[float] = None
        self.grud_med: Optional[float] = None
        self.grud_scale: Optional[float] = None

    @staticmethod
    def _fit_tail_stats(values: np.ndarray) -> Tuple[float, float]:
        """Fit train-only median and tail scale max(p95 - med, std, 1e-4)."""
        flat = values.ravel().astype(np.float64)
        med = float(np.median(flat))
        p95 = float(np.quantile(flat, 0.95))
        std = float(np.std(flat))
        scale = max(p95 - med, std, 1e-4)
        return med, scale

    @staticmethod
    def _causal_ema(scores: np.ndarray, alpha: float) -> np.ndarray:
        """Apply strictly causal exponential moving average along time axis T."""
        a = float(alpha)
        if a >= 1.0 - 1e-6 or scores.shape[1] <= 1:
            return scores.astype(np.float32, copy=False)
        a = max(1e-3, min(1.0, a))
        out = np.empty_like(scores, dtype=np.float32)
        out[:, 0] = scores[:, 0]
        a_f = np.float32(a)
        one_minus_a = np.float32(1.0 - a)
        for t in range(1, scores.shape[1]):
            out[:, t] = a_f * scores[:, t] + one_minus_a * out[:, t - 1]
        return out

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train Masked PCA, Multi-Horizon GRU-D, and train-only tail Z calibrators."""
        pca_info = self.pca_det.fit(train_batch, val_batch=val_batch, seed=seed)
        grud_info = self.grud_det.fit(train_batch, val_batch=val_batch, seed=seed)

        s_pca_tr, _ = self.pca_det.score_sequences(train_batch.X, train_batch.mask)
        s_grud_tr, _ = self.grud_det.score_sequences(
            train_batch.X, train_batch.mask, train_batch.deltas
        )
        self.pca_med, self.pca_scale = self._fit_tail_stats(s_pca_tr)
        self.grud_med, self.grud_scale = self._fit_tail_stats(s_grud_tr)

        return {"pca": pca_info, "grud": grud_info}

    def fuse_component_scores(
        self,
        s_pca: np.ndarray,
        cz_pca: np.ndarray,
        s_grud: np.ndarray,
        cz_grud: np.ndarray,
        w_pca: Optional[float] = None,
        ema_alpha: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fuse already-computed component scores using train tail-Z + causal EMA."""
        if (
            self.pca_med is None
            or self.pca_scale is None
            or self.grud_med is None
            or self.grud_scale is None
        ):
            raise RuntimeError("ProposedMGAEnsemble must be fitted before scoring.")
        w = float(self.ens_cfg.w_pca if w_pca is None else w_pca)
        alpha = float(self.ens_cfg.ema_alpha if ema_alpha is None else ema_alpha)

        z_pca = (s_pca - self.pca_med) / self.pca_scale
        z_grud = (s_grud - self.grud_med) / self.grud_scale
        fused = w * z_pca + (1.0 - w) * z_grud
        fused = self._causal_ema(fused, alpha)
        blended_cz = (w * cz_pca + (1.0 - w) * cz_grud).astype(np.float32)
        return fused.astype(np.float32), blended_cz

    def score_sequences(
        self, X: np.ndarray, mask: np.ndarray, deltas: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inductively score [N_p, T, F] sequences."""
        s_pca, cz_pca = self.pca_det.score_sequences(X, mask)
        s_grud, cz_grud = self.grud_det.score_sequences(X, mask, deltas)
        return self.fuse_component_scores(s_pca, cz_pca, s_grud, cz_grud)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        """Score a PatientBatch and return fused scores, channel attributions, and parts."""
        s_pca, cz_pca = self.pca_det.score_sequences(batch.X, batch.mask)
        s_grud, cz_grud = self.grud_det.score_sequences(batch.X, batch.mask, batch.deltas)
        scores, channel_z = self.fuse_component_scores(s_pca, cz_pca, s_grud, cz_grud)
        return {
            "scores": scores,
            "channel_z": channel_z,
            "pca_scores": s_pca,
            "grud_scores": s_grud,
            "has_channel_attribution": True,
        }
