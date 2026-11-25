"""Six classic off-the-shelf TSAD baselines for academic paper comparisons.

All baselines follow standard unsupervised conventions on globally-scaled, zero-filled
inputs without hybrid patient normalization, semantic group calibration, or causal GRU-D decay:
1. StatZScoreBaseline         - Train mean/std z-score magnitude
2. IsolationForestBaseline    - Random forest isolation depth on per-step feature vectors
3. OneClassSVMBaseline        - RBF Nystroem + SGD One-Class SVM
4. VanillaPCABaseline         - Standard 1-step PCA L2 reconstruction error
5. VanillaLSTMAEBaseline      - PyTorch 2-layer LSTM Autoencoder (windowed MSE)
6. VanillaTransformerAEBaseline - PyTorch 2-layer Transformer Encoder Autoencoder (windowed MSE)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.model_input import PatientBatch, load_sequences, stitch_window_scores
from src.models.saits_ad import SinusoidalPositionalEncoding


class StatZScoreBaseline:
    """Classic statistical |z|-score magnitude detector fitted on train observations."""

    def __init__(self) -> None:
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        X, M = train_batch.X, train_batch.mask
        n_f = X.shape[-1]
        mean = np.zeros(n_f, dtype=np.float32)
        std = np.ones(n_f, dtype=np.float32)
        for j in range(n_f):
            vals = X[:, :, j][M[:, :, j] > 0.5]
            if len(vals) > 0:
                mean[j] = float(np.mean(vals))
                std[j] = max(float(np.std(vals)), 1e-4)
        self.mean = mean
        self.std = std
        return {"n_features": n_f}

    def score_sequences(self, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert self.mean is not None and self.std is not None
        z = np.abs((X - self.mean) / self.std) * (mask > 0.5)
        cnt = np.maximum((mask > 0.5).sum(axis=-1), 1)
        return np.where((mask > 0.5).sum(axis=-1) > 0, z.sum(axis=-1) / cnt, 0.0).astype(
            np.float32
        )

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        return {"scores": self.score_sequences(batch.X, batch.mask)}


class IsolationForestBaseline:
    """Standard Isolation Forest applied to flattened zero-filled feature rows."""

    def __init__(self, n_estimators: int = 200, max_samples: int = 512) -> None:
        self.n_estimators = int(n_estimators)
        self.max_samples = int(max_samples)
        self.scaler = StandardScaler()
        self.model: Optional[IsolationForest] = None

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        X_flat = train_batch.X.reshape(-1, train_batch.X.shape[-1])
        X_norm = self.scaler.fit_transform(X_flat)
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(self.max_samples, len(X_norm)),
            random_state=seed,
            n_jobs=-1,
        )
        self.model.fit(X_norm)
        return {"n_estimators": self.n_estimators}

    def score_sequences(self, X: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.model is not None
        n_p, seq_len, n_f = X.shape
        X_norm = self.scaler.transform(X.reshape(-1, n_f))
        scores = -self.model.score_samples(X_norm)
        return scores.reshape(n_p, seq_len).astype(np.float32)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        return {"scores": self.score_sequences(batch.X, batch.mask)}


class OneClassSVMBaseline:
    """Scalable RBF kernel One-Class SVM via Nystroem approximation + SGDOneClassSVM."""

    def __init__(self, n_components: int = 200, nu: float = 0.05) -> None:
        self.n_components = int(n_components)
        self.nu = float(nu)
        self.pipe: Any = None

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        X_flat = train_batch.X.reshape(-1, train_batch.X.shape[-1])
        n_comp = min(self.n_components, len(X_flat))
        self.pipe = make_pipeline(
            StandardScaler(),
            Nystroem(kernel="rbf", n_components=n_comp, random_state=seed),
            SGDOneClassSVM(nu=self.nu, max_iter=1000, tol=1e-4, random_state=seed),
        )
        self.pipe.fit(X_flat)
        return {"n_components": n_comp}

    def score_sequences(self, X: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.pipe is not None
        n_p, seq_len, n_f = X.shape
        scores = -self.pipe.decision_function(X.reshape(-1, n_f))
        return scores.reshape(n_p, seq_len).astype(np.float32)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        return {"scores": self.score_sequences(batch.X, batch.mask)}


class VanillaPCABaseline:
    """Standard 1-step PCA L2 reconstruction error on zero-filled observations."""

    def __init__(self, n_components: float = 0.85) -> None:
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca: Optional[PCA] = None

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        X_flat = train_batch.X.reshape(-1, train_batch.X.shape[-1])
        X_norm = self.scaler.fit_transform(X_flat)
        n_comp = self.n_components
        if isinstance(n_comp, int) and n_comp > min(X_norm.shape):
            n_comp = min(X_norm.shape)
        self.pca = PCA(n_components=n_comp, random_state=seed)
        self.pca.fit(X_norm)
        return {"n_components": int(self.pca.n_components_)}

    def score_sequences(self, X: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.pca is not None
        n_p, seq_len, n_f = X.shape
        X_norm = self.scaler.transform(X.reshape(-1, n_f))
        recon = self.pca.inverse_transform(self.pca.transform(X_norm))
        mse = np.mean((X_norm - recon) ** 2, axis=-1)
        return mse.reshape(n_p, seq_len).astype(np.float32)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        return {"scores": self.score_sequences(batch.X, batch.mask)}


class _LSTMAENet(nn.Module):
    def __init__(self, n_features: int, hidden_size: int = 64, latent: int = 32) -> None:
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        self.bottleneck = nn.Sequential(
            nn.Linear(hidden_size, latent),
            nn.GELU(),
            nn.Linear(latent, hidden_size),
        )
        self.decoder = nn.LSTM(hidden_size, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        self.out = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, _ = self.encoder(x)
        z = self.bottleneck(enc_out)
        dec_out, _ = self.decoder(z)
        return self.out(dec_out)


class _TransformerAENet(nn.Module):
    def __init__(
        self,
        n_features: int,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(n_features, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out = nn.Linear(d_model, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos(self.in_proj(x))
        return self.out(self.enc(h))


class _WindowedMSEDetectorBase:
    """Shared windowed MSE trainer & stitched scorer for standard deep AE baselines."""

    def __init__(
        self,
        n_features: int,
        device: torch.device,
        epochs: int = 12,
        batch_size: int = 128,
        lr: float = 1e-3,
        window_size: int = 30,
        stride: int = 15,
    ) -> None:
        self.n_features = n_features
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.window_size = window_size
        self.stride = stride
        self.model: Optional[nn.Module] = None

    def _build_model(self) -> nn.Module:
        raise NotImplementedError

    def fit(
        self,
        train_batch: PatientBatch,
        val_batch: Optional[PatientBatch] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        torch.manual_seed(seed)
        self.model = self._build_model().to(self.device)
        win_tr = load_sequences(train_batch, window_size=self.window_size, stride=self.stride)
        ds = TensorDataset(torch.from_numpy(win_tr.X))
        gen = torch.Generator().manual_seed(seed)
        dl = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()
        final_loss = 0.0

        for _ in range(self.epochs):
            self.model.train()
            losses: List[float] = []
            for (xb,) in dl:
                xb = xb.to(self.device)
                pred = self.model(xb)
                loss = loss_fn(pred, xb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
            final_loss = float(np.mean(losses))
        return {"final_train_mse": final_loss}

    @torch.no_grad()
    def score_sequences(self, X: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        n_patients, seq_len, n_features = X.shape
        starts = list(range(0, seq_len - self.window_size + 1, self.stride))
        if starts[-1] != seq_len - self.window_size:
            starts.append(seq_len - self.window_size)

        total_w = n_patients * len(starts)
        X_w = np.empty((total_w, self.window_size, n_features), dtype=np.float32)
        p_idx = np.empty(total_w, dtype=np.int64)
        s_out = np.empty(total_w, dtype=np.int64)
        cur = 0
        for p in range(n_patients):
            for s in starts:
                X_w[cur] = X[p, s : s + self.window_size]
                p_idx[cur] = p
                s_out[cur] = s
                cur += 1

        dl = DataLoader(TensorDataset(torch.from_numpy(X_w)), batch_size=self.batch_size * 2, shuffle=False)
        err_chunks: List[np.ndarray] = []
        for (xb,) in dl:
            xb = xb.to(self.device)
            pred = self.model(xb)
            mse_t = ((pred - xb) ** 2).mean(dim=-1)  # [B, W]
            err_chunks.append(mse_t.cpu().numpy())

        stitched = stitch_window_scores(
            np.concatenate(err_chunks, axis=0),
            p_idx,
            s_out,
            n_patients=n_patients,
            seq_len=seq_len,
        )
        return np.nan_to_num(stitched, nan=0.0).astype(np.float32)

    def score_patients(self, batch: PatientBatch) -> Dict[str, Any]:
        return {"scores": self.score_sequences(batch.X, batch.mask)}


class VanillaLSTMAEBaseline(_WindowedMSEDetectorBase):
    """Standard 2-layer LSTM Autoencoder on zero-filled 30-step windows."""

    def __init__(self, n_features: int, device: torch.device, epochs: int = 12) -> None:
        super().__init__(n_features=n_features, device=device, epochs=epochs)

    def _build_model(self) -> nn.Module:
        return _LSTMAENet(self.n_features)


class VanillaTransformerAEBaseline(_WindowedMSEDetectorBase):
    """Standard 2-layer Transformer Encoder Autoencoder on zero-filled 30-step windows."""

    def __init__(self, n_features: int, device: torch.device, epochs: int = 12) -> None:
        super().__init__(n_features=n_features, device=device, epochs=epochs)

    def _build_model(self) -> nn.Module:
        return _TransformerAENet(self.n_features)
