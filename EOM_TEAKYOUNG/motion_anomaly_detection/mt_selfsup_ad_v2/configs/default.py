"""Central dataclass configuration for data ingestion, models, and experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_default_csv_path() -> Path:
    """Resolve dataset CSV path across Windows local and Linux/Colab environments."""
    env_path = os.environ.get("PATIENT_CSV_PATH", "").strip()
    if env_path:
        return Path(env_path)
    candidates = [
        PROJECT_ROOT / "data" / "patient_model_dataset.csv",
        PROJECT_ROOT / "patient_model_dataset.csv",
        Path("/content/mga_ensemble_colab/data/patient_model_dataset.csv"),
        Path("/content/patient_model_dataset.csv"),
        Path("/content/drive/MyDrive/patient_model_dataset.csv"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return PROJECT_ROOT / "data" / "patient_model_dataset.csv"


DEFAULT_CSV_PATH = _resolve_default_csv_path()

CONTINUOUS_CORE_FEATURES: List[str] = [
    "motion_index",
    "motion_ma3",
    "motion_residual_ma3",
    "motion_delta1",
    "immobility_raw",
]

BINARY_CORE_FEATURES: List[str] = [
    "presence",
    "exit_flag",
    "posture_supine",
    "posture_left_lateral",
    "posture_right_lateral",
    "posture_prone",
    "posture_sitting",
    "posture_standing",
]

CORE_13_FEATURES: List[str] = CONTINUOUS_CORE_FEATURES + BINARY_CORE_FEATURES

GATEWAY_3_FEATURES: List[str] = [
    "gateway_c05",
    "gateway_c06",
    "gateway_c08",
]

TRACK_FEATURES: Dict[str, List[str]] = {
    "track_a_core13": CORE_13_FEATURES,
    "track_b_gw16": CORE_13_FEATURES + GATEWAY_3_FEATURES,
}

# Features with strong inter-patient baseline shifts (centered per patient in hybrid_instance mode).
# Excludes residual/delta features and cumulative duration counter (immobility_raw).
PATIENT_CENTER_FEATURES: List[str] = [
    "motion_index",
    "motion_ma3",
    "gateway_c05",
    "gateway_c06",
    "gateway_c08",
]

REFERENCE_META_COLUMNS: List[str] = [
    "row_id",
    "patient_id",
    "device_id",
    "timestamp",
    "split",
    "split_group_id",
    "sequence_id",
    "risk_label",
    "label_mask",
    "label_source",
    "review_status",
    "risk_type",
    "candidate_exit_label",
    "candidate_exit_reason",
    "posture_raw",
    "posture_unmapped",
    "immobility_raw",
    "presence",
    "exit_flag",
    "motion_index",
    "gateway_c05",
    "gateway_c06",
    "gateway_c08",
    "gateway_quality_raw",
    "gateway_unit_raw",
    "gateway_note",
    "sensor_join_status",
    "motion_conflict",
    "gateway_conflict",
    "equipment_status",
    "equipment_event_type",
    "equipment_error_code",
    "before_registry_admission",
]


@dataclass
class DataConfig:
    csv_path: Path = DEFAULT_CSV_PATH
    track: str = "track_a_core13"
    norm_mode: str = "global"  # "global" or "hybrid_instance"
    mask_poor_negative_gateway: bool = True
    min_patient_obs_for_center: int = 10
    seq_len: int = 180
    window_size: int = 30
    train_stride: int = 15
    eval_stride: int = 15


@dataclass
class MaskedPCAConfig:
    patch_len: int = 5
    n_components: float = 0.85
    max_components: int = 32
    binary_scale_weight: float = 0.5


@dataclass
class SAITSConfig:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    dropout: float = 0.1
    mit_mask_ratio: float = 0.20
    ort_weight: float = 0.5
    val_mask_ratio: float = 0.15
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    huber_delta: float = 1.0
    binary_weight: float = 1.0
    grad_clip: float = 1.0


@dataclass
class GRUDHybridConfig:
    hidden_size: int = 64
    cnn_channels: int = 32
    dropout: float = 0.2
    forecast_weight: float = 0.35
    forecast5_weight: float = 0.35
    recon_weight: float = 0.30
    epochs: int = 15
    batch_size: int = 128
    eval_every: int = 3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    huber_delta: float = 1.0
    binary_weight: float = 0.4
    grad_clip: float = 1.0


@dataclass
class SelfSupConfig:
    d_model: int = 64
    n_heads: int = 4
    d_ff: int = 128
    n_layers: int = 2
    dropout: float = 0.1
    anomaly_prob: float = 0.5
    epochs: int = 15
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    allowed_aug_types: Tuple[int, ...] | None = None


@dataclass
class MTSelfSupConfig:
    window_size: int = 60
    train_stride: int = 15
    eval_stride: int = 15
    d_model: int = 96
    n_heads: int = 4
    d_ff: int = 192
    n_layers: int = 3
    dropout: float = 0.15
    use_delta_input: bool = True
    use_multiscale_stem: bool = True
    use_channel_head: bool = True
    use_mit_branch: bool = True
    anomaly_prob: float = 0.55
    mit_mask_ratio: float = 0.20
    channel_loss_weight: float = 0.50
    mit_loss_weight: float = 0.35
    focal_gamma: float = 1.5
    recon_fusion_weight: float = 0.20
    channel_pool_weight: float = 0.25
    ema_alpha: float = 0.85
    cls_z_cap: float = 15.0
    mit_eval_block_size: int = 5
    epochs: int = 20
    batch_size: int = 128
    lr: float = 1.2e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    allowed_aug_types: Tuple[int, ...] | None = None


@dataclass
class ExperimentConfig:
    seed: int = 42
    benchmark_seed: int = 2026
    prefer_cuda: bool = True
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")
    tracks: Tuple[str, ...] = ("track_a_core13", "track_b_gw16")
    norm_modes: Tuple[str, ...] = ("global", "hybrid_instance")
    models: Tuple[str, ...] = ("masked_pca", "saits_ad", "grud_hybrid", "selfsup_ad")
    data: DataConfig = field(default_factory=DataConfig)
    masked_pca: MaskedPCAConfig = field(default_factory=MaskedPCAConfig)
    saits: SAITSConfig = field(default_factory=SAITSConfig)
    grud_hybrid: GRUDHybridConfig = field(default_factory=GRUDHybridConfig)
    selfsup: SelfSupConfig = field(default_factory=SelfSupConfig)
