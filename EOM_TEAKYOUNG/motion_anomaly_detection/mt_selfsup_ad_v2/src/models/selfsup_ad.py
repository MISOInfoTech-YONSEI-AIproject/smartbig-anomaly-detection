"""Self-Supervised Pseudo-Anomaly Detector (CutAddPaste / AnomalyBERT style).

Learns to classify timestep-level pseudo-anomalies injected strictly onto observed
``mask == 1`` entries on 30-step windows, preventing overfitting to contaminated normal data.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.default import SelfSupConfig
from src.data.model_input import PatientBatch, load_sequences, stitch_window_scores
from src.data.synthetic_anomalies import augment_batch_selfsup
from src.models.saits_ad import SinusoidalPositionalEncoding


class _SelfSupEncoder(nn.Module):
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
        self.conv_stem = nn.Sequential(
            nn.Conv1d(n_features * 2, d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.norm_in = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x * mask, mask], dim=-1).transpose(1, 2)  # [B, 2F, W]
        h = self.conv_stem(inp).transpose(1, 2)
        h = self.pos_enc(self.norm_in(h))
        h = self.encoder(h)
        return self.head(h).squeeze(-1)  # [B, W]


class SelfSupAnomalyDetector:
    """Self-supervised transformer detector trained on masked pseudo-anomaly augmentation."""

    def __init__(
        self,
        n_features: int,
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        config: Optional[SelfSupConfig] = None,
        window_size: int = 30,
        train_stride: int = 15,
        eval_stride: int = 15,
    ) -> None:
        self.n_features = n_features
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.cfg = config or SelfSupConfig()
        self.window_size = window_size
        self.train_stride = train_stride
        self.eval_stride = eval_stride

        self.model = _SelfSupEncoder(
            n_features=n_features,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            d_ff=self.cfg.d_ff,
            n_layers=self.cfg.n_layers,
            dropout=self.cfg.dropout,
        ).to(device)

    @torch.no_grad()
    def _eval_selfsup_bce(self, X: np.ndarray, mask: np.ndarray, seed: int = 54321) -> float:
        """Deterministic validation pseudo-anomaly BCE for model checkpoint selection."""
        self.model.eval()
        rng = np.random.default_rng(seed)
        n_patients, seq_len, n_features = X.shape
        starts = list(range(0, seq_len - self.window_size + 1, self.eval_stride))
        if starts[-1] != seq_len - self.window_size:
            starts.append(seq_len - self.window_size)
        X_w = np.stack([X[p, s : s + self.window_size] for p in range(n_patients) for s in starts])
        M_w = np.stack([mask[p, s : s + self.window_size] for p in range(n_patients) for s in starts])
        X_aug, M_aug, Y_aug = augment_batch_selfsup(
            X_w,
            M_w,
            self.continuous_idx,
            self.binary_idx,
            anomaly_prob=self.cfg.anomaly_prob,
            allowed_types=getattr(self.cfg, "allowed_aug_types", None),
            rng=rng,
        )
        ds = TensorDataset(
            torch.from_numpy(X_aug), torch.from_numpy(M_aug), torch.from_numpy(Y_aug)
        )
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)
        losses: List[float] = []
        for xb, mb, yb in dl:
            xb, mb, yb = xb.to(self.device), mb.to(self.device), yb.to(self.device)
            logits = self.model(xb, mb)
            step_valid = (mb.sum(dim=-1) > 0.5).float()
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            denom = step_valid.sum()
            if denom > 0:
                losses.append(float(((bce * step_valid).sum() / denom).item()))
        return float(np.mean(losses)) if losses else 0.0

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train self-supervised detector with on-the-fly masked pseudo-anomaly injection."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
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
            for xb_np, mb_np in dl:
                X_aug, M_aug, Y_aug = augment_batch_selfsup(
                    xb_np.numpy(),
                    mb_np.numpy(),
                    continuous_idx=self.continuous_idx,
                    binary_idx=self.binary_idx,
                    anomaly_prob=self.cfg.anomaly_prob,
                    allowed_types=getattr(self.cfg, "allowed_aug_types", None),
                    rng=rng,
                )
                xb = torch.from_numpy(X_aug).to(self.device)
                mb = torch.from_numpy(M_aug).to(self.device)
                yb = torch.from_numpy(Y_aug).to(self.device)

                logits = self.model(xb, mb)
                step_valid = (mb.sum(dim=-1) > 0.5).float()
                bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                denom = step_valid.sum()
                if denom <= 0:
                    continue
                loss = (bce * step_valid).sum() / denom

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                optimizer.step()
                ep_losses.append(float(loss.item()))

            scheduler.step()
            train_loss = float(np.mean(ep_losses))
            row: Dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if val_batch is not None:
                val_bce = self._eval_selfsup_bce(val_batch.X, val_batch.mask)
                row["val_selfsup_bce"] = val_bce
                if val_bce < best_val:
                    best_val = val_bce
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
            history.append(row)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        return {
            "final_train_loss": history[-1]["train_loss"],
            "best_val_selfsup_bce": best_val if val_batch is not None else None,
            "history": history,
        }

    @torch.no_grad()
    def score_sequences(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Predict stitched anomaly probabilities [N_p, 180] in [0, 1]."""
        self.model.eval()
        n_patients, seq_len, n_features = X.shape
        starts = list(range(0, seq_len - self.window_size + 1, self.eval_stride))
        if starts[-1] != seq_len - self.window_size:
            starts.append(seq_len - self.window_size)

        total_w = n_patients * len(starts)
        X_w = np.empty((total_w, self.window_size, n_features), dtype=np.float32)
        M_w = np.empty((total_w, self.window_size, n_features), dtype=np.float32)
        p_idx_out = np.empty(total_w, dtype=np.int64)
        s_out = np.empty(total_w, dtype=np.int64)

        cur = 0
        for p in range(n_patients):
            for s in starts:
                e = s + self.window_size
                X_w[cur] = X[p, s:e]
                M_w[cur] = mask[p, s:e]
                p_idx_out[cur] = p
                s_out[cur] = s
                cur += 1

        ds = TensorDataset(torch.from_numpy(X_w), torch.from_numpy(M_w))
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)
        prob_chunks: List[np.ndarray] = []
        for xb, mb in dl:
            xb, mb = xb.to(self.device), mb.to(self.device)
            probs = torch.sigmoid(self.model(xb, mb))
            valid = mb.sum(dim=-1) > 0.5
            probs = torch.where(valid, probs, torch.full_like(probs, float("nan")))
            prob_chunks.append(probs.cpu().numpy())

        win_probs = np.concatenate(prob_chunks, axis=0)
        stitched = stitch_window_scores(
            win_probs, p_idx_out, s_out, n_patients=n_patients, seq_len=seq_len
        )
        return np.nan_to_num(stitched, nan=0.0).astype(np.float32)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        scores = self.score_sequences(batch.X, batch.mask)
        val_bce = self._eval_selfsup_bce(batch.X, batch.mask)
        return {
            "scores": scores,
            "channel_z": None,
            "has_channel_attribution": False,
            "val_selfsup_bce": val_bce,
        }
