"""SAITS-inspired Diagonal-Masked Self-Attention Transformer for Anomaly Detection.

Combines:
- Explicit input masks ``[X_masked, effective_mask]``.
- Diagonal-masked self-attention (DMSA) blocks preventing direct token self-copying.
- SAITS MIT (masked imputation task) + ORT (observed reconstruction task) training.
- 3-pass interleaved masked inference so every observed timestep is reconstructed solely
  from neighboring timesteps, avoiding identity-mapping shortcuts on contaminated train data.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from configs.default import SAITSConfig
from src.data.model_input import PatientBatch, load_sequences, stitch_window_scores
from src.models.losses import MixedTypeMaskedLoss, PerChannelRobustScorer


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for short time-series windows."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class DMSABlock(nn.Module):
    """Diagonal-Masked Self-Attention block with Pre-LN residual and FFN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, diag_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=diag_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class _SAITSBackbone(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_features * 2, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [DMSABlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, n_features)

    def forward(self, x_corrupted: torch.Tensor, effective_mask: torch.Tensor) -> torch.Tensor:
        seq_len = x_corrupted.size(1)
        inp = torch.cat([x_corrupted * effective_mask, effective_mask], dim=-1)
        h = self.in_drop(self.pos_enc(self.in_proj(inp)))
        diag_mask = torch.eye(seq_len, device=x_corrupted.device, dtype=h.dtype) * (-1e9)
        for blk in self.blocks:
            h = blk(h, diag_mask)
        return self.out_proj(self.final_norm(h))


class SAITSMaskedAD:
    """SAITS-based mask-aware transformer reconstruction detector."""

    def __init__(
        self,
        n_features: int,
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        config: Optional[SAITSConfig] = None,
        window_size: int = 30,
        train_stride: int = 15,
        eval_stride: int = 15,
    ) -> None:
        self.n_features = n_features
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.cfg = config or SAITSConfig()
        self.window_size = window_size
        self.train_stride = train_stride
        self.eval_stride = eval_stride

        self.model = _SAITSBackbone(
            n_features=n_features,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            d_ff=self.cfg.d_ff,
            n_layers=self.cfg.n_layers,
            dropout=self.cfg.dropout,
        ).to(device)
        self.loss_fn = MixedTypeMaskedLoss(
            continuous_idx=self.continuous_idx,
            binary_idx=self.binary_idx,
            huber_delta=self.cfg.huber_delta,
            binary_weight=self.cfg.binary_weight,
        )
        self.scorer = PerChannelRobustScorer()

    @torch.no_grad()
    def _interleaved_errors(
        self, X: np.ndarray, mask: np.ndarray, stride: int
    ) -> np.ndarray:
        """Compute [N_p, 180, F] reconstruction errors using 3 interleaved masked passes."""
        self.model.eval()
        n_patients, seq_len, n_features = X.shape
        starts = list(range(0, seq_len - self.window_size + 1, stride))
        if starts[-1] != seq_len - self.window_size:
            starts.append(seq_len - self.window_size)

        total_w = n_patients * len(starts)
        X_win = np.empty((total_w, self.window_size, n_features), dtype=np.float32)
        M_win = np.empty((total_w, self.window_size, n_features), dtype=np.float32)
        p_idx_out = np.empty(total_w, dtype=np.int64)
        s_out = np.empty(total_w, dtype=np.int64)

        cur = 0
        for p in range(n_patients):
            for s in starts:
                e = s + self.window_size
                X_win[cur] = X[p, s:e]
                M_win[cur] = mask[p, s:e]
                p_idx_out[cur] = p
                s_out[cur] = s
                cur += 1

        ds = TensorDataset(torch.from_numpy(X_win), torch.from_numpy(M_win))
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)

        win_err_chunks: List[np.ndarray] = []
        for xb, mb in dl:
            xb = xb.to(self.device)
            mb = mb.to(self.device)
            pred_full = torch.zeros_like(xb)

            for phase in range(3):
                keep = torch.ones_like(mb)
                keep[:, phase::3, :] = 0.0
                eff_mask = mb * keep
                pred_p = self.model(xb * eff_mask, eff_mask)
                pred_full[:, phase::3, :] = pred_p[:, phase::3, :]

            err_b = self.loss_fn.elementwise_error(
                pred_full, xb, mb, fill_unobserved_with_nan=True
            )
            win_err_chunks.append(err_b.cpu().numpy())

        win_err = np.concatenate(win_err_chunks, axis=0)
        return stitch_window_scores(
            win_err, p_idx_out, s_out, n_patients=n_patients, seq_len=seq_len
        )

    @torch.no_grad()
    def eval_masked_imputation_loss(
        self, X: np.ndarray, mask: np.ndarray, seed: int = 12345
    ) -> float:
        """Deterministic 15% masked imputation loss on validation sequences (label-free surrogate)."""
        self.model.eval()
        rng = np.random.default_rng(seed)
        n_patients, seq_len, n_features = X.shape
        starts = list(range(0, seq_len - self.window_size + 1, self.eval_stride))
        if starts[-1] != seq_len - self.window_size:
            starts.append(seq_len - self.window_size)

        X_w = np.stack([X[p, s : s + self.window_size] for p in range(n_patients) for s in starts])
        M_w = np.stack([mask[p, s : s + self.window_size] for p in range(n_patients) for s in starts])
        drop = (rng.random(M_w.shape) < self.cfg.val_mask_ratio).astype(np.float32) * M_w
        # Ensure at least some entries stay masked/observed cleanly
        eff = M_w - drop

        ds = TensorDataset(
            torch.from_numpy(X_w), torch.from_numpy(M_w), torch.from_numpy(eff), torch.from_numpy(drop)
        )
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)
        losses: List[float] = []
        for xb, _mb, eb, db in dl:
            xb, eb, db = xb.to(self.device), eb.to(self.device), db.to(self.device)
            pred = self.model(xb * eb, eb)
            loss = self.loss_fn(pred, xb, db)
            losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else 0.0

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train SAITS using MIT + ORT dual masked loss and fit robust scorer on train."""
        torch.manual_seed(seed)
        win_tr = load_sequences(
            train_batch, window_size=self.window_size, stride=self.train_stride
        )
        ds = TensorDataset(torch.from_numpy(win_tr.X), torch.from_numpy(win_tr.mask))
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

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            ep_losses: List[float] = []
            for xb, mb in dl:
                xb = xb.to(self.device)
                mb = mb.to(self.device)

                mit_rand = (torch.rand_like(mb) < self.cfg.mit_mask_ratio).float()
                mit_mask = mb * mit_rand
                ort_mask = mb * (1.0 - mit_rand)

                pred = self.model(xb * ort_mask, ort_mask)
                mit_loss = self.loss_fn(pred, xb, mit_mask)
                ort_loss = self.loss_fn(pred, xb, ort_mask)
                loss = mit_loss + self.cfg.ort_weight * ort_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                optimizer.step()
                ep_losses.append(float(loss.item()))

            scheduler.step()
            train_loss = float(np.mean(ep_losses))
            row: Dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if val_batch is not None:
                val_mit = self.eval_masked_imputation_loss(val_batch.X, val_batch.mask)
                row["val_mit_loss"] = val_mit
                if val_mit < best_val:
                    best_val = val_mit
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
            history.append(row)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        train_err = self._interleaved_errors(
            train_batch.X, train_batch.mask, stride=self.eval_stride
        )
        self.scorer.fit(train_err, train_batch.mask)

        return {
            "final_train_loss": history[-1]["train_loss"],
            "best_val_mit_loss": best_val if val_batch is not None else None,
            "history": history,
        }

    def score_sequences(
        self, X: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute calibrated timestep scores and channel z-scores for [N_p, 180, F]."""
        errors = self._interleaved_errors(X, mask, stride=self.eval_stride)
        return self.scorer.score(errors, mask)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        scores, channel_z = self.score_sequences(batch.X, batch.mask)
        surrogate = self.eval_masked_imputation_loss(batch.X, batch.mask)
        return {
            "scores": scores,
            "channel_z": channel_z,
            "has_channel_attribution": True,
            "val_mit_loss": surrogate,
        }
