"""Inference layers extracted from the team MT-SelfSup-AD v2 checkpoint implementation."""
from __future__ import annotations
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .losses import MixedTypeMaskedLoss, PerChannelRobustScorer


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for short time-series windows."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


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


class MTSelfSupAD:
    def __init__(
        self,
        n_features: int,
        continuous_idx: List[int],
        binary_idx: List[int],
        device: torch.device,
        config: SimpleNamespace,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.n_features = int(n_features)
        self.continuous_idx = list(continuous_idx)
        self.binary_idx = list(binary_idx)
        self.device = device
        self.cfg = config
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

    @classmethod
    def load_bundle(
        cls,
        path: Path | str,
        device: Optional[torch.device] = None,
    ) -> Tuple["MTSelfSupAD", Optional[SimpleNamespace], Dict[str, Any]]:
        """Reconstruct a ready-to-infer MTSelfSupAD instance and SimpleNamespace from bundle."""
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        numpy_types = [
            np._core.multiarray._reconstruct,
            np.ndarray,
            np.dtype,
            type(np.dtype("float32")),
            type(np.dtype("float64")),
            type(np.dtype("int64")),
            type(np.dtype("int32")),
        ]
        with torch.serialization.safe_globals(numpy_types):
            payload = torch.load(Path(path), map_location=dev, weights_only=True)
        cfg_dict = dict(payload["config"])
        if cfg_dict.get("allowed_aug_types") is not None:
            cfg_dict["allowed_aug_types"] = tuple(cfg_dict["allowed_aug_types"])
        cfg = SimpleNamespace(**cfg_dict)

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
        scaler = SimpleNamespace(**scaler_dict) if scaler_dict is not None else None
        extra_meta = dict(payload.get("extra_meta") or {})
        return det, scaler, extra_meta
