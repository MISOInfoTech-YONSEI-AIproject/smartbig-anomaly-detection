"""GRU-D + Causal 1D-CNN Forecasting & Reconstruction Hybrid Anomaly Detector.

Explicitly models time-elapsed missingness decay (Che et al., GRU-D):
    gamma_x = exp(-relu(w_x * delta + b_x))
    gamma_h = exp(-relu(W_h(delta)))
Combines a causal 1-step-ahead forecasting head (h[t-1] -> x[t]) and a bottlenecked
reconstruction head (h[t] -> x[t]), evaluated strictly on observed positions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.default import GRUDHybridConfig
from src.data.model_input import PatientBatch
from src.models.losses import MixedTypeMaskedLoss, PerChannelRobustScorer


class GRUDCell(nn.Module):
    """Single-step GRU-D cell with feature-wise input decay and hidden-state decay."""

    def __init__(self, n_features: int, extra_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size

        self.decay_x_w = nn.Parameter(torch.ones(n_features) * 0.5)
        self.decay_x_b = nn.Parameter(torch.zeros(n_features))
        self.decay_h = nn.Linear(n_features, hidden_size)
        self.gru_cell = nn.GRUCell(n_features * 2 + extra_dim, hidden_size)

    def forward(
        self,
        x_t: torch.Tensor,
        m_t: torch.Tensor,
        delta_t: torch.Tensor,
        extra_t: torch.Tensor,
        x_last: torch.Tensor,
        h_prev: torch.Tensor,
        x_emp_mean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gamma_x = torch.exp(-F.relu(delta_t * self.decay_x_w + self.decay_x_b))
        gamma_h = torch.exp(-F.relu(self.decay_h(delta_t)))

        x_decayed = gamma_x * x_last + (1.0 - gamma_x) * x_emp_mean
        x_tilde = m_t * x_t + (1.0 - m_t) * x_decayed
        x_last_next = m_t * x_t + (1.0 - m_t) * x_last

        h_decayed = gamma_h * h_prev
        gru_in = torch.cat([x_tilde, m_t, extra_t], dim=-1)
        h_next = self.gru_cell(gru_in, h_decayed)
        return h_next, x_last_next


class _GRUDHybridNet(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int,
        cnn_channels: int,
        dropout: float,
        x_emp_mean: np.ndarray,
        use_forecast5: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.hidden_size = hidden_size
        self.use_forecast5 = bool(use_forecast5)
        self.register_buffer("x_emp_mean", torch.from_numpy(x_emp_mean.astype(np.float32)))

        # Strictly causal 1D-CNN stem (kernel_size=3, left pad 2)
        self.causal_conv = nn.Conv1d(n_features * 2, cnn_channels, kernel_size=3, padding=0)
        self.conv_norm = nn.LayerNorm(cnn_channels)
        self.cell = GRUDCell(n_features, cnn_channels, hidden_size)

        self.drop = nn.Dropout(dropout)
        self.forecast_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_features),
        )
        self.forecast5_head: Optional[nn.Sequential] = None
        if self.use_forecast5:
            self.forecast5_head = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, n_features),
            )
        bottleneck = max(16, hidden_size // 2)
        self.recon_head = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, n_features),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        deltas: torch.Tensor,
        x_last_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return (forecast1_pred [B, T, F], forecast5_pred_or_None, recon_pred [B, T, F])."""
        bsz, seq_len, _ = x.shape
        xm = torch.cat([x * mask, mask], dim=-1).transpose(1, 2)  # [B, 2F, T]
        xm_pad = F.pad(xm, (2, 0))  # causal left padding
        cnn_feat = F.gelu(self.causal_conv(xm_pad)).transpose(1, 2)  # [B, T, C]
        cnn_feat = self.conv_norm(cnn_feat)

        # Vectorized GRU-D decay and input interpolation across all timesteps
        gamma_x = torch.exp(-F.relu(deltas * self.cell.decay_x_w + self.cell.decay_x_b))
        gamma_h = torch.exp(-F.relu(self.cell.decay_h(deltas)))
        emp = self.x_emp_mean.view(1, 1, -1)
        x_decayed = gamma_x * x_last_prev + (1.0 - gamma_x) * emp
        x_tilde = mask * x + (1.0 - mask) * x_decayed
        gru_in_seq = torch.cat([x_tilde, mask, cnn_feat], dim=-1)  # [B, T, 2F+C]

        gru_in_steps = gru_in_seq.unbind(dim=1)
        gamma_h_steps = gamma_h.unbind(dim=1)

        h = x.new_zeros((bsz, self.hidden_size))
        hs: List[torch.Tensor] = []
        for t in range(seq_len):
            h = self.cell.gru_cell(gru_in_steps[t], gamma_h_steps[t] * h)
            hs.append(h)

        h_seq = torch.stack(hs, dim=1)  # [B, T, H]
        recon_pred = self.recon_head(self.drop(h_seq))

        # Causal 1-step forecast: h[t-1] -> x[t] for t >= 1
        h_prev_seq = torch.cat([h_seq[:, :1, :].detach(), h_seq[:, :-1, :]], dim=1)
        forecast_pred = self.forecast_head(self.drop(h_prev_seq))

        # Causal 5-step forecast: h[t-5] -> x[t] for t >= 5
        forecast5_pred: Optional[torch.Tensor] = None
        if self.forecast5_head is not None:
            pad5 = min(5, seq_len)
            h_prev5_seq = torch.cat([h_seq[:, :pad5, :].detach(), h_seq[:, :-pad5, :]], dim=1)
            forecast5_pred = self.forecast5_head(self.drop(h_prev5_seq))

        return forecast_pred, forecast5_pred, recon_pred


class GRUDHybridAD:
    """GRU-D + Causal CNN Multi-Horizon Forecast/Reconstruction Hybrid Detector."""

    def __init__(
        self,
        n_features: int,
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        config: Optional[GRUDHybridConfig] = None,
        scorer_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.n_features = n_features
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.cfg = config or GRUDHybridConfig()
        self.model: Optional[_GRUDHybridNet] = None
        self.loss_fn = MixedTypeMaskedLoss(
            continuous_idx=self.continuous_idx,
            binary_idx=self.binary_idx,
            huber_delta=self.cfg.huber_delta,
            binary_weight=self.cfg.binary_weight,
        )
        sk = dict(scorer_kwargs or {})
        sk.setdefault("binary_idx", self.binary_idx)
        self.scorer = PerChannelRobustScorer(**sk)

    def _normalized_weights(self) -> Tuple[float, float, float]:
        fw = max(0.0, float(self.cfg.forecast_weight))
        fw5 = max(0.0, float(getattr(self.cfg, "forecast5_weight", 0.0)))
        rw = max(0.0, float(self.cfg.recon_weight))
        tot = max(fw + fw5 + rw, 1e-6)
        return fw / tot, fw5 / tot, rw / tot

    def _build_net(self, x_emp_mean: np.ndarray) -> _GRUDHybridNet:
        use_f5 = float(getattr(self.cfg, "forecast5_weight", 0.0)) > 0.0
        return _GRUDHybridNet(
            n_features=self.n_features,
            hidden_size=self.cfg.hidden_size,
            cnn_channels=self.cfg.cnn_channels,
            dropout=self.cfg.dropout,
            x_emp_mean=x_emp_mean,
            use_forecast5=use_f5,
        ).to(self.device)

    @staticmethod
    def _compute_x_last_prev(
        X: np.ndarray, mask: np.ndarray, emp_mean: np.ndarray
    ) -> np.ndarray:
        """Compute forward-filled last observed value prior to each timestep t."""
        n_patients, seq_len, n_features = X.shape
        out = np.empty((n_patients, seq_len, n_features), dtype=np.float32)
        out[:, 0, :] = emp_mean[None, :]
        for t in range(1, seq_len):
            prev_obs = mask[:, t - 1, :] > 0.5
            out[:, t, :] = np.where(prev_obs, X[:, t - 1, :], out[:, t - 1, :])
        return out

    @torch.no_grad()
    def _compute_errors(
        self, X: np.ndarray, mask: np.ndarray, deltas: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        assert self.model is not None
        self.model.eval()
        emp_mean = self.model.x_emp_mean.detach().cpu().numpy()
        x_last_prev = self._compute_x_last_prev(X, mask, emp_mean)
        ds = TensorDataset(
            torch.from_numpy(X),
            torch.from_numpy(mask),
            torch.from_numpy(deltas),
            torch.from_numpy(x_last_prev),
        )
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)

        err_chunks: List[np.ndarray] = []
        loss_vals: List[float] = []
        fw, fw5, rw = self._normalized_weights()

        for xb, mb, db, xlp in dl:
            xb = xb.to(self.device)
            mb = mb.to(self.device)
            db = db.to(self.device)
            xlp = xlp.to(self.device)

            f_pred, f5_pred, r_pred = self.model(xb, mb, db, xlp)
            f_loss = self.loss_fn(f_pred[:, 1:, :], xb[:, 1:, :], mb[:, 1:, :])
            r_loss = self.loss_fn(r_pred, xb, mb)
            total_loss = fw * f_loss + rw * r_loss
            if f5_pred is not None and xb.size(1) > 5:
                f5_loss = self.loss_fn(f5_pred[:, 5:, :], xb[:, 5:, :], mb[:, 5:, :])
                total_loss = total_loss + fw5 * f5_loss
            loss_vals.append(float(total_loss.item()))

            f_err = self.loss_fn.elementwise_error(
                f_pred, xb, mb, fill_unobserved_with_nan=True
            )
            r_err = self.loss_fn.elementwise_error(
                r_pred, xb, mb, fill_unobserved_with_nan=True
            )
            if f5_pred is not None and xb.size(1) > 5:
                f5_err = self.loss_fn.elementwise_error(
                    f5_pred, xb, mb, fill_unobserved_with_nan=True
                )
                comb = fw * f_err + fw5 * f5_err + rw * r_err
                denom14 = max(fw + rw, 1e-6)
                comb[:, 1:5, :] = (fw * f_err[:, 1:5, :] + rw * r_err[:, 1:5, :]) / denom14
            else:
                comb = fw * f_err + rw * r_err
            # At step 0, forecast heads have no prior step so use reconstruction error only.
            comb[:, 0, :] = r_err[:, 0, :]
            err_chunks.append(comb.cpu().numpy())

        return np.concatenate(err_chunks, axis=0), float(np.mean(loss_vals))

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train GRU-D hybrid on [N_p, 180, F] patient sequences."""
        torch.manual_seed(seed)
        X_tr, M_tr, D_tr = train_batch.X, train_batch.mask, train_batch.deltas

        emp_mean = np.zeros(self.n_features, dtype=np.float32)
        for j in range(self.n_features):
            obs_vals = X_tr[:, :, j][M_tr[:, :, j] > 0.5]
            if len(obs_vals) > 0:
                emp_mean[j] = float(np.mean(obs_vals))

        self.model = self._build_net(emp_mean)
        xlp_tr = self._compute_x_last_prev(X_tr, M_tr, emp_mean)
        ds = TensorDataset(
            torch.from_numpy(X_tr),
            torch.from_numpy(M_tr),
            torch.from_numpy(D_tr),
            torch.from_numpy(xlp_tr),
        )
        gen = torch.Generator().manual_seed(seed)
        dl = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=True, generator=gen)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, self.cfg.epochs)
        )

        best_val = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        history: List[Dict[str, float]] = []
        fw, fw5, rw = self._normalized_weights()

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            ep_losses: List[float] = []
            for xb, mb, db, xlp in dl:
                xb = xb.to(self.device)
                mb = mb.to(self.device)
                db = db.to(self.device)
                xlp = xlp.to(self.device)
                f_pred, f5_pred, r_pred = self.model(xb, mb, db, xlp)
                f_loss = self.loss_fn(f_pred[:, 1:, :], xb[:, 1:, :], mb[:, 1:, :])
                r_loss = self.loss_fn(r_pred, xb, mb)
                loss = fw * f_loss + rw * r_loss
                if f5_pred is not None and xb.size(1) > 5:
                    f5_loss = self.loss_fn(f5_pred[:, 5:, :], xb[:, 5:, :], mb[:, 5:, :])
                    loss = loss + fw5 * f5_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                optimizer.step()
                ep_losses.append(float(loss.item()))

            scheduler.step()
            train_loss = float(np.mean(ep_losses))
            row: Dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if val_batch is not None and (
                epoch % self.cfg.eval_every == 0 or epoch == self.cfg.epochs
            ):
                _, val_loss = self._compute_errors(
                    val_batch.X, val_batch.mask, val_batch.deltas
                )
                row["val_hybrid_loss"] = val_loss
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
            history.append(row)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        train_err, _ = self._compute_errors(X_tr, M_tr, D_tr)
        self.scorer.fit(train_err, M_tr)

        return {
            "final_train_loss": history[-1]["train_loss"],
            "best_val_hybrid_loss": best_val if val_batch is not None else None,
            "history": history,
        }

    def score_sequences(
        self, X: np.ndarray, mask: np.ndarray, deltas: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        errors, _ = self._compute_errors(X, mask, deltas)
        return self.scorer.score(errors, mask)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        errors, val_loss = self._compute_errors(batch.X, batch.mask, batch.deltas)
        scores, channel_z = self.scorer.score(errors, batch.mask)
        return {
            "scores": scores,
            "channel_z": channel_z,
            "has_channel_attribution": True,
            "val_hybrid_loss": val_loss,
        }
