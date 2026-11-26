"""Multi-Task Dual-Branch Self-Supervised Transformer (MT-SelfSup-AD v2).

Upgrades SelfSup-AD v1 for both peak detection accuracy and unseen-OOD clinical reliability:
1. Extended 60-minute context window with time-elapsed missingness (delta) encoding.
2. Multi-scale dilated temporal Conv1d stem (dilations 1, 2, 4) + 3-layer Transformer Encoder.
3. Three joint task heads:
   - Step-level anomaly head (Focal-BCE)
   - Channel-level anomaly localization head (Focal-BCE -> full per-sensor attribution)
   - Unsupervised Masked Imputation Task (MIT) reconstruction head + 3-pass block-interleaved
     inference calibrated via PerChannelRobustScorer (provides OOD defense without synthetic labels).
4. Strictly inductive train-only tail Z-fusion + causal EMA, with bundle save/load.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from configs.default import MTSelfSupConfig
from src.data.model_input import PatientBatch, ScalerStats, load_sequences, stitch_window_scores
from src.data.synthetic_anomalies import augment_batch_selfsup_v2
from src.models.losses import MixedTypeMaskedLoss, PerChannelRobustScorer
from src.models.saits_ad import SinusoidalPositionalEncoding


class _MTSelfSupNet(nn.Module):
    """Multi-scale dilated Conv1d + Pre-LN Transformer with step, channel, and MIT heads."""

    def __init__(
        self,
        n_features: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float,
        use_delta_input: bool = True,
        use_multiscale_stem: bool = True,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.use_delta_input = bool(use_delta_input)
        self.use_multiscale_stem = bool(use_multiscale_stem)
        in_ch = n_features * (3 if self.use_delta_input else 2)

        if self.use_multiscale_stem:
            c1 = d_model // 3
            c2 = d_model // 3
            c3 = d_model - c1 - c2
            self.stem_b1 = nn.Conv1d(in_ch, c1, kernel_size=3, padding=1, dilation=1)
            self.stem_b2 = nn.Conv1d(in_ch, c2, kernel_size=3, padding=2, dilation=2)
            self.stem_b3 = nn.Conv1d(in_ch, c3, kernel_size=5, padding=8, dilation=4)
            self.stem_proj = nn.Linear(d_model, d_model)
        else:
            self.stem_single = nn.Conv1d(in_ch, d_model, kernel_size=3, padding=1)

        self.norm_in = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=512)
        self.in_drop = nn.Dropout(dropout)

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
        self.final_norm = nn.LayerNorm(d_model)

        half_d = max(16, d_model // 2)
        self.step_head = nn.Sequential(
            nn.Linear(d_model, half_d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(half_d, 1),
        )
        self.channel_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_features),
        )
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_features),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        deltas: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (step_logits [B, W], ch_logits [B, W, F], recon_pred [B, W, F])."""
        if self.use_delta_input:
            if deltas is None:
                d_feat = torch.zeros_like(x)
            else:
                d_feat = torch.log1p(torch.clamp(deltas, min=0.0) * 30.0) / 4.0
            inp = torch.cat([x * mask, mask, d_feat], dim=-1).transpose(1, 2)
        else:
            inp = torch.cat([x * mask, mask], dim=-1).transpose(1, 2)

        if self.use_multiscale_stem:
            h_cat = torch.cat(
                [self.stem_b1(inp), self.stem_b2(inp), self.stem_b3(inp)], dim=1
            )
            h = F.gelu(h_cat).transpose(1, 2)
            h = self.stem_proj(h)
        else:
            h = F.gelu(self.stem_single(inp)).transpose(1, 2)

        h = self.in_drop(self.pos_enc(self.norm_in(h)))
        h = self.final_norm(self.encoder(h))

        step_logits = self.step_head(h).squeeze(-1)
        ch_logits = self.channel_head(h)
        recon_pred = self.recon_head(h)
        return step_logits, ch_logits, recon_pred


def _masked_focal_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Numerically stable masked Focal-BCE loss."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if gamma > 0.0:
        pt = torch.exp(-bce)
        loss_el = ((1.0 - pt) ** float(gamma)) * bce
    else:
        loss_el = bce
    denom = valid_mask.sum()
    if denom <= 0:
        return logits.new_tensor(0.0)
    return (loss_el * valid_mask).sum() / denom


def _causal_ema(scores: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal exponential moving average along time axis T."""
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


class MTSelfSupAD:
    """Multi-Task Dual-Branch Self-Supervised + MIT Reconstruction Transformer Detector."""

    def __init__(
        self,
        n_features: int,
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        config: Optional[MTSelfSupConfig] = None,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.n_features = int(n_features)
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.cfg = config or MTSelfSupConfig()
        self.feature_names = list(feature_names) if feature_names is not None else None

        self.model = _MTSelfSupNet(
            n_features=self.n_features,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            d_ff=self.cfg.d_ff,
            n_layers=self.cfg.n_layers,
            dropout=self.cfg.dropout,
            use_delta_input=self.cfg.use_delta_input,
            use_multiscale_stem=self.cfg.use_multiscale_stem,
        ).to(device)

        self.recon_loss_fn = MixedTypeMaskedLoss(
            continuous_idx=self.continuous_idx,
            binary_idx=self.binary_idx,
            huber_delta=1.0,
            binary_weight=0.5,
        )
        self.recon_scorer = PerChannelRobustScorer(
            max_z=8.0,
            max_weight=0.15,
            scale_quantile=0.99,
            min_binary_scale=0.4,
            binary_idx=self.binary_idx,
            smooth_window=1,
        )
        self.cls_med: Optional[float] = None
        self.cls_scale: Optional[float] = None
        self.rec_med: Optional[float] = None
        self.rec_scale: Optional[float] = None

    @staticmethod
    def _fit_tail_stats(values: np.ndarray) -> Tuple[float, float]:
        flat = values.ravel().astype(np.float64)
        med = float(np.median(flat))
        p95 = float(np.quantile(flat, 0.95))
        std = float(np.std(flat))
        scale = max(p95 - med, std, 1e-4)
        return med, scale

    def _window_arrays(
        self, X: np.ndarray, mask: np.ndarray, deltas: Optional[np.ndarray], stride: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_patients, seq_len, n_features = X.shape
        win_len = min(int(self.cfg.window_size), seq_len)
        starts = list(range(0, seq_len - win_len + 1, stride))
        if not starts:
            starts = [0]
        elif starts[-1] != seq_len - win_len:
            starts.append(seq_len - win_len)

        d_arr = deltas if deltas is not None else np.zeros_like(X, dtype=np.float32)
        total_w = n_patients * len(starts)
        X_w = np.empty((total_w, win_len, n_features), dtype=np.float32)
        M_w = np.empty((total_w, win_len, n_features), dtype=np.float32)
        D_w = np.empty((total_w, win_len, n_features), dtype=np.float32)
        p_idx_out = np.empty(total_w, dtype=np.int64)
        s_out = np.empty(total_w, dtype=np.int64)

        cur = 0
        for p in range(n_patients):
            for s in starts:
                e = s + win_len
                X_w[cur] = X[p, s:e]
                M_w[cur] = mask[p, s:e]
                D_w[cur] = d_arr[p, s:e]
                p_idx_out[cur] = p
                s_out[cur] = s
                cur += 1
        return X_w, M_w, D_w, p_idx_out, s_out

    @torch.no_grad()
    def _eval_validation_surrogate(
        self,
        X: np.ndarray,
        mask: np.ndarray,
        deltas: Optional[np.ndarray],
        seed: int = 54321,
    ) -> Tuple[float, float, float]:
        """Deterministic label-free validation surrogate (selfsup + MIT)."""
        self.model.eval()
        rng = np.random.default_rng(seed)
        X_w, M_w, D_w, _, _ = self._window_arrays(X, mask, deltas, stride=self.cfg.eval_stride)
        X_aug, M_aug, Y_step, Y_ch = augment_batch_selfsup_v2(
            X_w,
            M_w,
            self.continuous_idx,
            self.binary_idx,
            anomaly_prob=self.cfg.anomaly_prob,
            allowed_types=self.cfg.allowed_aug_types,
            rng=rng,
        )
        drop = (rng.random(M_w.shape) < self.cfg.mit_mask_ratio).astype(np.float32) * M_w
        eff = M_w - drop

        ds = TensorDataset(
            torch.from_numpy(X_aug),
            torch.from_numpy(M_aug),
            torch.from_numpy(D_w),
            torch.from_numpy(Y_step),
            torch.from_numpy(Y_ch),
            torch.from_numpy(X_w),
            torch.from_numpy(eff),
            torch.from_numpy(drop),
        )
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)

        cls_losses: List[float] = []
        mit_losses: List[float] = []
        for x_a, m_a, d_b, y_s, y_c, x_c, e_m, d_m in dl:
            x_a, m_a, d_b = x_a.to(self.device), m_a.to(self.device), d_b.to(self.device)
            y_s, y_c = y_s.to(self.device), y_c.to(self.device)
            s_log, c_log, _ = self.model(x_a, m_a, d_b)
            valid_step = (m_a.sum(dim=-1) > 0.5).float()
            l_cls = _masked_focal_bce(s_log, y_s, valid_step, gamma=self.cfg.focal_gamma)
            if self.cfg.use_channel_head:
                l_ch = _masked_focal_bce(c_log, y_c, m_a, gamma=self.cfg.focal_gamma)
                l_cls = l_cls + self.cfg.channel_loss_weight * l_ch
            cls_losses.append(float(l_cls.item()))

            if self.cfg.use_mit_branch:
                x_c, e_m, d_m = x_c.to(self.device), e_m.to(self.device), d_m.to(self.device)
                _, _, r_pred = self.model(x_c * e_m, e_m, d_b)
                l_mit = self.recon_loss_fn(r_pred, x_c, d_m)
                mit_losses.append(float(l_mit.item()))

        val_cls = float(np.mean(cls_losses)) if cls_losses else 0.0
        val_mit = float(np.mean(mit_losses)) if mit_losses else 0.0
        total = val_cls + (self.cfg.mit_loss_weight * val_mit if self.cfg.use_mit_branch else 0.0)
        return total, val_cls, val_mit

    @torch.no_grad()
    def _classifier_predictions(
        self, X: np.ndarray, mask: np.ndarray, deltas: Optional[np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict stitched step_prob [N_p, T] and per-channel prob [N_p, T, F]."""
        self.model.eval()
        n_patients, seq_len, _ = X.shape
        X_w, M_w, D_w, p_idx, s_out = self._window_arrays(
            X, mask, deltas, stride=self.cfg.eval_stride
        )
        ds = TensorDataset(torch.from_numpy(X_w), torch.from_numpy(M_w), torch.from_numpy(D_w))
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)

        step_chunks: List[np.ndarray] = []
        ch_chunks: List[np.ndarray] = []
        for xb, mb, db in dl:
            xb, mb, db = xb.to(self.device), mb.to(self.device), db.to(self.device)
            s_log, c_log, _ = self.model(xb, mb, db)
            s_p = torch.sigmoid(s_log)
            c_p = torch.sigmoid(c_log)

            valid_step = mb.sum(dim=-1) > 0.5
            valid_ch = mb > 0.5
            s_p = torch.where(valid_step, s_p, torch.full_like(s_p, float("nan")))
            c_p = torch.where(valid_ch, c_p, torch.full_like(c_p, float("nan")))
            step_chunks.append(s_p.cpu().numpy())
            ch_chunks.append(c_p.cpu().numpy())

        win_step = np.concatenate(step_chunks, axis=0)
        win_ch = np.concatenate(ch_chunks, axis=0)

        step_prob = stitch_window_scores(
            win_step, p_idx, s_out, n_patients=n_patients, seq_len=seq_len
        )
        ch_prob = stitch_window_scores(
            win_ch, p_idx, s_out, n_patients=n_patients, seq_len=seq_len
        )
        step_prob = np.nan_to_num(step_prob, nan=0.0).astype(np.float32)
        ch_prob = np.where(mask > 0.5, np.nan_to_num(ch_prob, nan=0.0), 0.0).astype(np.float32)
        return step_prob, ch_prob

    @torch.no_grad()
    def _mit_block_errors(
        self, X: np.ndarray, mask: np.ndarray, deltas: Optional[np.ndarray]
    ) -> np.ndarray:
        """Compute [N_p, T, F] MIT reconstruction errors via 3-pass block masking."""
        self.model.eval()
        n_patients, seq_len, _ = X.shape
        X_w, M_w, D_w, p_idx, s_out = self._window_arrays(
            X, mask, deltas, stride=self.cfg.eval_stride
        )
        win_len = X_w.shape[1]
        block = max(1, int(self.cfg.mit_eval_block_size))
        t_blocks = torch.arange(win_len, device=self.device) // block

        ds = TensorDataset(torch.from_numpy(X_w), torch.from_numpy(M_w), torch.from_numpy(D_w))
        dl = DataLoader(ds, batch_size=self.cfg.batch_size * 2, shuffle=False)

        err_chunks: List[np.ndarray] = []
        for xb, mb, db in dl:
            xb, mb, db = xb.to(self.device), mb.to(self.device), db.to(self.device)
            pred_full = torch.zeros_like(xb)
            for phase in range(3):
                phase_mask = (t_blocks % 3) == phase  # [W]
                keep = (~phase_mask).view(1, win_len, 1).float()
                eff_mask = mb * keep
                _, _, r_pred = self.model(xb * eff_mask, eff_mask, db)
                pred_full[:, phase_mask, :] = r_pred[:, phase_mask, :]

            err_b = self.recon_loss_fn.elementwise_error(
                pred_full, xb, mb, fill_unobserved_with_nan=True
            )
            err_chunks.append(err_b.cpu().numpy())

        win_err = np.concatenate(err_chunks, axis=0)
        return stitch_window_scores(
            win_err, p_idx, s_out, n_patients=n_patients, seq_len=seq_len
        )

    @staticmethod
    def _top2_channel_pool(ch_prob: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Average top-2 observed channel probabilities per timestep [N_p, T]."""
        obs = mask > 0.5
        masked = np.where(obs, ch_prob, -1.0)
        sorted_desc = np.sort(masked, axis=-1)[..., ::-1]
        k = min(2, sorted_desc.shape[-1])
        topk = sorted_desc[..., :k]
        valid = topk >= 0.0
        cnt = valid.sum(axis=-1)
        tot = np.where(valid, topk, 0.0).sum(axis=-1)
        return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0).astype(np.float32)

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train MT-SelfSup-AD joint branches and fit strictly inductive train calibrators."""
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)

        win_tr = load_sequences(
            train_batch, window_size=self.cfg.window_size, stride=self.cfg.train_stride
        )
        ds = TensorDataset(
            torch.from_numpy(win_tr.X),
            torch.from_numpy(win_tr.mask),
            torch.from_numpy(win_tr.deltas),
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

        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            ep_losses: List[float] = []
            for xb_np, mb_np, db_np in dl:
                X_aug, M_aug, Y_step, Y_ch = augment_batch_selfsup_v2(
                    xb_np.numpy(),
                    mb_np.numpy(),
                    continuous_idx=self.continuous_idx,
                    binary_idx=self.binary_idx,
                    anomaly_prob=self.cfg.anomaly_prob,
                    allowed_types=self.cfg.allowed_aug_types,
                    rng=rng,
                )
                xa = torch.from_numpy(X_aug).to(self.device)
                ma = torch.from_numpy(M_aug).to(self.device)
                db = db_np.to(self.device)
                ys = torch.from_numpy(Y_step).to(self.device)
                yc = torch.from_numpy(Y_ch).to(self.device)

                s_log, c_log, _ = self.model(xa, ma, db)
                valid_step = (ma.sum(dim=-1) > 0.5).float()
                if valid_step.sum() <= 0:
                    continue

                loss = _masked_focal_bce(s_log, ys, valid_step, gamma=self.cfg.focal_gamma)
                if self.cfg.use_channel_head:
                    l_ch = _masked_focal_bce(c_log, yc, ma, gamma=self.cfg.focal_gamma)
                    loss = loss + self.cfg.channel_loss_weight * l_ch

                if self.cfg.use_mit_branch:
                    xc = xb_np.to(self.device)
                    mc = mb_np.to(self.device)
                    mit_rand = (torch.rand_like(mc) < self.cfg.mit_mask_ratio).float()
                    mit_mask = mc * mit_rand
                    ort_mask = mc * (1.0 - mit_rand)
                    _, _, r_pred = self.model(xc * ort_mask, ort_mask, db)
                    l_mit = self.recon_loss_fn(r_pred, xc, mit_mask) + 0.25 * self.recon_loss_fn(
                        r_pred, xc, ort_mask
                    )
                    loss = loss + self.cfg.mit_loss_weight * l_mit

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                optimizer.step()
                ep_losses.append(float(loss.item()))

            scheduler.step()
            train_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            row: Dict[str, float] = {"epoch": float(epoch), "train_loss": train_loss}

            if val_batch is not None:
                val_tot, val_cls, val_mit = self._eval_validation_surrogate(
                    val_batch.X, val_batch.mask, val_batch.deltas
                )
                row["val_total_surrogate"] = val_tot
                row["val_selfsup_bce"] = val_cls
                row["val_mit_loss"] = val_mit
                if val_tot < best_val:
                    best_val = val_tot
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                    }
            history.append(row)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        # Fit strictly train-only inductive calibrators
        step_tr, ch_tr = self._classifier_predictions(
            train_batch.X, train_batch.mask, train_batch.deltas
        )
        if self.cfg.use_channel_head:
            top2_tr = self._top2_channel_pool(ch_tr, train_batch.mask)
            cpw = float(self.cfg.channel_pool_weight)
            s_cls_tr = (1.0 - cpw) * step_tr + cpw * top2_tr
        else:
            s_cls_tr = step_tr
        self.cls_med, self.cls_scale = self._fit_tail_stats(s_cls_tr)

        if self.cfg.use_mit_branch:
            err_tr = self._mit_block_errors(train_batch.X, train_batch.mask, train_batch.deltas)
            self.recon_scorer.fit(err_tr, train_batch.mask)
            s_rec_tr, _ = self.recon_scorer.score(err_tr, train_batch.mask)
            self.rec_med, self.rec_scale = self._fit_tail_stats(s_rec_tr)
        else:
            self.rec_med, self.rec_scale = 0.0, 1.0

        return {
            "final_train_loss": history[-1]["train_loss"],
            "best_val_surrogate": best_val if val_batch is not None else None,
            "history": history,
        }

    def score_components(
        self, X: np.ndarray, mask: np.ndarray, deltas: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        """Compute raw component tensors for fast Stage-1 fusion tuning."""
        step_prob, ch_prob = self._classifier_predictions(X, mask, deltas)
        if self.cfg.use_mit_branch:
            err = self._mit_block_errors(X, mask, deltas)
            s_rec, cz_rec = self.recon_scorer.score(err, mask)
        else:
            s_rec = np.zeros(X.shape[:2], dtype=np.float32)
            cz_rec = np.zeros_like(X, dtype=np.float32)
        return {
            "step_prob": step_prob,
            "ch_prob": ch_prob,
            "s_rec": s_rec,
            "cz_rec": cz_rec,
        }

    def fuse_from_components(
        self,
        comps: Dict[str, np.ndarray],
        mask: np.ndarray,
        channel_pool_weight: Optional[float] = None,
        recon_fusion_weight: Optional[float] = None,
        ema_alpha: Optional[float] = None,
        cls_z_cap: Optional[float] = None,
        cls_stats: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fuse already-computed components using specified inductive weights."""
        if self.cls_med is None or self.cls_scale is None:
            raise RuntimeError("MTSelfSupAD must be fitted before scoring.")

        cpw = float(self.cfg.channel_pool_weight if channel_pool_weight is None else channel_pool_weight)
        rfw = float(self.cfg.recon_fusion_weight if recon_fusion_weight is None else recon_fusion_weight)
        alpha = float(self.cfg.ema_alpha if ema_alpha is None else ema_alpha)
        cap = float(self.cfg.cls_z_cap if cls_z_cap is None else cls_z_cap)

        step_prob = comps["step_prob"]
        ch_prob = comps["ch_prob"]
        s_rec = comps["s_rec"]
        cz_rec = comps["cz_rec"]

        if self.cfg.use_channel_head and cpw > 0.0:
            top2 = self._top2_channel_pool(ch_prob, mask)
            s_cls = (1.0 - cpw) * step_prob + cpw * top2
        else:
            s_cls = step_prob

        c_med, c_scale = (self.cls_med, self.cls_scale) if cls_stats is None else cls_stats
        z_cls = np.clip((s_cls - c_med) / c_scale, -5.0, cap)

        if self.cfg.use_mit_branch and rfw > 0.0:
            assert self.rec_med is not None and self.rec_scale is not None
            z_rec = np.clip((s_rec - self.rec_med) / self.rec_scale, -5.0, cap)
            fused = (1.0 - rfw) * z_cls + rfw * z_rec
        else:
            fused = z_cls

        fused = _causal_ema(fused, alpha)

        if self.cfg.use_channel_head:
            cz_cls = np.where(mask > 0.5, ch_prob * 8.0, 0.0).astype(np.float32)
            if self.cfg.use_mit_branch and rfw > 0.0:
                channel_z = ((1.0 - rfw) * cz_cls + rfw * cz_rec).astype(np.float32)
            else:
                channel_z = cz_cls
        elif self.cfg.use_mit_branch:
            channel_z = cz_rec.astype(np.float32)
        else:
            channel_z = np.zeros_like(ch_prob, dtype=np.float32)

        return fused.astype(np.float32), channel_z

    def score_sequences(
        self, X: np.ndarray, mask: np.ndarray, deltas: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Inductively score [N_p, T, F] sequences returning (scores, channel_z)."""
        comps = self.score_components(X, mask, deltas)
        return self.fuse_from_components(comps, mask)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        """Score a PatientBatch returning scores, per-channel attribution, and surrogate."""
        scores, channel_z = self.score_sequences(batch.X, batch.mask, batch.deltas)
        val_tot, val_cls, val_mit = self._eval_validation_surrogate(
            batch.X, batch.mask, batch.deltas
        )
        return {
            "scores": scores,
            "channel_z": channel_z,
            "has_channel_attribution": bool(self.cfg.use_channel_head or self.cfg.use_mit_branch),
            "val_total_surrogate": val_tot,
            "val_selfsup_bce": val_cls,
            "val_mit_loss": val_mit,
        }

    def save_bundle(
        self,
        path: Path | str,
        scaler: Optional[ScalerStats] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Save a self-contained single-file bundle for deployment inference."""
        payload: Dict[str, Any] = {
            "format": "mt_selfsup_ad_v2_bundle",
            "n_features": self.n_features,
            "continuous_idx": self.continuous_idx,
            "binary_idx": self.binary_idx,
            "feature_names": self.feature_names,
            "config": asdict(self.cfg),
            "model_state_dict": {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            },
            "cls_med": self.cls_med,
            "cls_scale": self.cls_scale,
            "rec_med": self.rec_med,
            "rec_scale": self.rec_scale,
            "recon_scorer": {
                "max_z": self.recon_scorer.max_z,
                "max_weight": self.recon_scorer.max_weight,
                "scale_quantile": self.recon_scorer.scale_quantile,
                "min_binary_scale": self.recon_scorer.min_binary_scale,
                "binary_idx": self.recon_scorer.binary_idx,
                "smooth_window": self.recon_scorer.smooth_window,
                "median": self.recon_scorer.median,
                "iqr": self.recon_scorer.iqr,
            },
            "scaler": asdict(scaler) if scaler is not None else None,
            "extra_meta": dict(extra_meta or {}),
        }
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)

    @classmethod
    def load_bundle(
        cls,
        path: Path | str,
        device: Optional[torch.device] = None,
    ) -> Tuple["MTSelfSupAD", Optional[ScalerStats], Dict[str, Any]]:
        """Reconstruct a ready-to-infer MTSelfSupAD instance and ScalerStats from bundle."""
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        payload = torch.load(Path(path), map_location=dev, weights_only=False)
        cfg_dict = dict(payload["config"])
        if cfg_dict.get("allowed_aug_types") is not None:
            cfg_dict["allowed_aug_types"] = tuple(cfg_dict["allowed_aug_types"])
        cfg = MTSelfSupConfig(**cfg_dict)

        det = cls(
            n_features=int(payload["n_features"]),
            continuous_idx=list(payload["continuous_idx"]),
            binary_idx=list(payload["binary_idx"]),
            device=dev,
            config=cfg,
            feature_names=payload.get("feature_names"),
        )
        det.model.load_state_dict(payload["model_state_dict"])
        det.model.to(dev)
        det.model.eval()

        det.cls_med = payload["cls_med"]
        det.cls_scale = payload["cls_scale"]
        det.rec_med = payload["rec_med"]
        det.rec_scale = payload["rec_scale"]

        rs = payload["recon_scorer"]
        det.recon_scorer = PerChannelRobustScorer(
            max_z=rs["max_z"],
            max_weight=rs["max_weight"],
            scale_quantile=rs["scale_quantile"],
            min_binary_scale=rs["min_binary_scale"],
            binary_idx=rs["binary_idx"],
            smooth_window=rs["smooth_window"],
        )
        det.recon_scorer.median = rs["median"]
        det.recon_scorer.iqr = rs["iqr"]

        scaler_dict = payload.get("scaler")
        scaler = ScalerStats(**scaler_dict) if scaler_dict is not None else None
        extra_meta = dict(payload.get("extra_meta") or {})
        return det, scaler, extra_meta
