"""Minute-by-minute scoring from the team realtime inference pack, step 14."""
from __future__ import annotations
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import torch
from .network import MTSelfSupAD

GATEWAY_3_FEATURES = ["gateway_c05", "gateway_c06", "gateway_c08"]
PATIENT_CENTER_FEATURES = ["motion_index", "motion_ma3", *GATEWAY_3_FEATURES]


class RealtimeMTSelfSupInferencer:
    """Zero-lookahead (<= t only) 1-minute streaming anomaly detector for MT-SelfSup-AD v2."""

    def __init__(
        self,
        bundle_path: str | Path,
        device: Optional[torch.device] = None,
        min_patient_obs: int = 10,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.det, self.scaler, self.meta = MTSelfSupAD.load_bundle(
            bundle_path, device=self.device
        )
        if self.scaler is None or self.det.feature_names is None:
            raise ValueError("Loaded bundle is missing scaler or feature_names.")

        self.feature_names: List[str] = list(self.det.feature_names)
        self.continuous_set = set(self.det.continuous_idx)
        self.patient_center_set = set(PATIENT_CENTER_FEATURES)
        self.gateway_set = set(GATEWAY_3_FEATURES)

        self.min_patient_obs = int(min_patient_obs)
        self.window_size = int(self.det.cfg.window_size)  # 60
        self.mit_block = max(1, int(self.det.cfg.mit_eval_block_size))  # 5
        self.cpw = float(self.det.cfg.channel_pool_weight)  # 0.25
        self.rfw = float(self.det.cfg.recon_fusion_weight)  # 0.30
        self.ema_alpha = float(self.det.cfg.ema_alpha)  # 0.85
        self.cls_z_cap = float(self.det.cfg.cls_z_cap)  # 15.0

        self._states: Dict[str, Dict[str, Any]] = {}

    def reset_patient(self, patient_id: str) -> None:
        """Clear streaming buffers when a patient is discharged or starts a new session."""
        self._states.pop(patient_id, None)

    def _get_state(self, patient_id: str) -> Dict[str, Any]:
        if patient_id not in self._states:
            n_f = len(self.feature_names)
            self._states[patient_id] = {
                "t": 0,
                "obs_hist": {
                    j: []
                    for j, fn in enumerate(self.feature_names)
                    if fn in self.patient_center_set
                },
                "prev_mask": np.zeros(n_f, dtype=np.float32),
                "raw_delta": np.zeros(n_f, dtype=np.float32),
                "buf_x": deque(maxlen=self.window_size),
                "buf_m": deque(maxlen=self.window_size),
                "buf_d": deque(maxlen=self.window_size),
                "ema_prev": None,
            }
        return self._states[patient_id]

    @torch.no_grad()
    def step(
        self,
        patient_id: str,
        row: Dict[str, Any],
        threshold: float,
    ) -> Dict[str, Any]:
        """Ingest one 1-minute patient record strictly <= t and return anomaly score & Top-3 channels."""
        st = self._get_state(patient_id)
        t = int(st["t"])
        n_f = len(self.feature_names)
        is_poor = str(row.get("gateway_quality_raw", "")) == "POOR"

        # 1) POOR negative masking + Strict Causal hybrid_instance normalization
        x_t = np.zeros(n_f, dtype=np.float32)
        m_t = np.zeros(n_f, dtype=np.float32)

        for j, fname in enumerate(self.feature_names):
            val = row.get(fname, np.nan)
            valid = val is not None and not pd.isna(val)
            if valid:
                fval = float(val)
                if is_poor and fname in self.gateway_set and fval < 0.0:
                    valid = False
            if not valid:
                continue

            m_t[j] = 1.0
            if j in self.continuous_set:
                if fname in self.patient_center_set:
                    hist_j: List[float] = st["obs_hist"][j]
                    hist_j.append(fval)
                    center = (
                        float(np.median(hist_j))
                        if len(hist_j) >= self.min_patient_obs
                        else float(self.scaler.median[j])
                    )
                    x_t[j] = np.float32((fval - center) / float(self.scaler.std[j]))
                else:
                    x_t[j] = np.float32(
                        (fval - float(self.scaler.mean[j])) / float(self.scaler.std[j])
                    )
            else:
                x_t[j] = np.float32(fval)

        # 2) Causal GRU-D elapsed time delta since last observation
        if t == 0:
            raw_delta = np.zeros(n_f, dtype=np.float32)
        else:
            prev_obs = st["prev_mask"] > 0.5
            raw_delta = np.where(prev_obs, 1.0, st["raw_delta"] + 1.0).astype(
                np.float32
            )
        d_t = (raw_delta / 30.0).astype(np.float32)

        st["prev_mask"] = m_t
        st["raw_delta"] = raw_delta
        st["buf_x"].append(x_t)
        st["buf_m"].append(m_t)
        st["buf_d"].append(d_t)

        # 3) Right-aligned causal window [max(0, t-59)..t], reading ONLY final position [:, -1]
        L = len(st["buf_x"])
        xb = torch.from_numpy(np.stack(st["buf_x"], axis=0)[None, :, :]).to(self.device)
        mb = torch.from_numpy(np.stack(st["buf_m"], axis=0)[None, :, :]).to(self.device)
        db = torch.from_numpy(np.stack(st["buf_d"], axis=0)[None, :, :]).to(self.device)

        s_log, c_log, _ = self.det.model(xb, mb, db)
        valid_step = bool(mb[0, -1, :].sum().item() > 0.5)
        step_p = float(torch.sigmoid(s_log[0, -1]).item()) if valid_step else 0.0
        ch_p = np.where(
            m_t > 0.5, torch.sigmoid(c_log[0, -1, :]).cpu().numpy(), 0.0
        ).astype(np.float32)

        if self.det.cfg.use_channel_head and self.cpw > 0.0:
            obs_ch = ch_p[m_t > 0.5]
            top2 = (
                float(np.sort(obs_ch)[::-1][: min(2, len(obs_ch))].mean())
                if len(obs_ch) > 0
                else 0.0
            )
            s_cls = (1.0 - self.cpw) * step_p + self.cpw * top2
        else:
            s_cls = step_p
        z_cls = float(
            np.clip(
                (s_cls - float(self.det.cls_med)) / float(self.det.cls_scale),
                -5.0,
                self.cls_z_cap,
            )
        )

        if self.det.cfg.use_mit_branch and self.rfw > 0.0:
            if L > 1:
                b_mask = min(self.mit_block, L - 1)
                eff_mb = mb.clone()
                eff_mb[:, L - b_mask : L, :] = 0.0
                _, _, r_pred = self.det.model(xb * eff_mb, eff_mb, db)
                err_last = (
                    self.det.recon_loss_fn.elementwise_error(
                        r_pred[:, -1:, :],
                        xb[:, -1:, :],
                        mb[:, -1:, :],
                        fill_unobserved_with_nan=True,
                    )
                    .cpu()
                    .numpy()
                )
                s_rec_arr, cz_rec_arr = self.det.recon_scorer.score(
                    err_last, m_t[None, None, :]
                )
                s_rec = float(s_rec_arr[0, 0])
                cz_rec = cz_rec_arr[0, 0]
            else:
                s_rec = 0.0
                cz_rec = np.zeros(n_f, dtype=np.float32)
            z_rec = float(
                np.clip(
                    (s_rec - float(self.det.rec_med)) / float(self.det.rec_scale),
                    -5.0,
                    self.cls_z_cap,
                )
            )
            fused_raw = (1.0 - self.rfw) * z_cls + self.rfw * z_rec
        else:
            s_rec, z_rec = 0.0, 0.0
            cz_rec = np.zeros(n_f, dtype=np.float32)
            fused_raw = z_cls

        # 4) Strictly causal EMA (alpha = 0.85)
        score_t = (
            np.float32(fused_raw)
            if st["ema_prev"] is None
            else np.float32(
                np.float32(self.ema_alpha) * np.float32(fused_raw)
                + np.float32(1.0 - self.ema_alpha) * st["ema_prev"]
            )
        )
        st["ema_prev"] = score_t
        st["t"] = t + 1

        cz_cls = np.where(m_t > 0.5, ch_p * 8.0, 0.0).astype(np.float32)
        channel_z = ((1.0 - self.rfw) * cz_cls + self.rfw * cz_rec).astype(np.float32)
        top3_idx = np.argsort(-channel_z)[:3]

        return {
            "patient_id": patient_id,
            "t": t,
            "window_len": L,
            "score": float(score_t),
            "threshold": float(threshold),
            "is_anomaly": bool(float(score_t) >= float(threshold)),
            "z_cls": z_cls,
            "z_rec": z_rec,
            "channel_scores": {
                name: float(channel_z[j]) if m_t[j] else None
                for j, name in enumerate(self.feature_names)
            },
            "top3_channels": [
                (self.feature_names[j], float(channel_z[j]))
                for j in top3_idx
                if m_t[j] > 0.5
            ],
        }
