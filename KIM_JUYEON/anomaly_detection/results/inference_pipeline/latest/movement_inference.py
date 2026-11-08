from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn


class MaskedAutoencoder(nn.Module):
    def __init__(
        self,
        window_length,
        feature_count,
        hidden_dim=64,
        latent_dim=16,
    ):
        super().__init__()

        self.window_length = window_length
        self.feature_count = feature_count

        flat_size = window_length * feature_count

        # 관측값과 유효값 마스크를 함께 입력
        self.encoder = nn.Sequential(
            nn.Linear(flat_size * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )

        # 압축된 표현으로 관측값 복원
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, flat_size),
        )

    def forward(self, values, mask):
        valid_mask = mask.bool()
        masked_values = values.masked_fill(~valid_mask, 0.0)

        combined_input = torch.cat(
            [
                masked_values.flatten(start_dim=1),
                valid_mask.to(values.dtype).flatten(start_dim=1),
            ],
            dim=1,
        )

        reconstructed = self.decoder(self.encoder(combined_input))

        return reconstructed.reshape(
            -1,
            self.window_length,
            self.feature_count,
        )

def standardize_windows(raw_values, feature_mask):
    raw_values = np.asarray(raw_values)
    feature_mask = np.asarray(feature_mask)

    if (
        raw_values.ndim != 3
        or raw_values.shape[1:] != (
            WINDOW_LENGTH,
            len(FEATURE_ORDER),
        )
    ):
        raise ValueError("원본 입력 형태 확인 필요")

    if feature_mask.shape != raw_values.shape:
        raise ValueError("원본 입력·마스크 형태 불일치")

    if not np.isin(feature_mask, [0, 1]).all():
        raise ValueError("마스크에는 0·1 또는 False·True만 사용 가능")

    valid_mask = feature_mask.astype(bool)

    if not np.isfinite(raw_values[valid_mask]).all():
        raise ValueError("유효값 위치에 결측값 또는 무한대 존재")

    # 무효 위치는 0으로 유지하고 유효 위치에만 표준화 적용
    scaled_values = np.zeros(raw_values.shape, dtype=np.float32)

    for feature_index, feature in enumerate(FEATURE_ORDER):
        parameter = parameter_table[feature]
        feature_valid = valid_mask[:, :, feature_index]

        # 계산 정밀도 확보 후 모델 입력 형식으로 변환
        observed_values = np.asarray(
            raw_values[:, :, feature_index][feature_valid],
            dtype=np.float64,
        )

        standardized = (
            observed_values - float(parameter["center"])
        ) / float(parameter["scale"])

        scaled_values[:, :, feature_index][feature_valid] = (
            standardized.astype(np.float32)
        )

    if not np.isfinite(scaled_values).all():
        raise ValueError("표준화 결과에 비유한값 존재")

    return scaled_values, valid_mask

def predict_windows(values, feature_mask, batch_size=128):
    values = np.asarray(values, dtype=np.float32)
    feature_mask = np.asarray(feature_mask)

    expected_shape = (WINDOW_LENGTH, len(FEATURE_ORDER))

    if values.ndim != 3 or values.shape[1:] != expected_shape:
        raise ValueError(
            f"입력 형태 확인 필요: (구간 수, {WINDOW_LENGTH}, "
            f"{len(FEATURE_ORDER)})"
        )

    if feature_mask.shape != values.shape:
        raise ValueError("입력값·마스크 형태 불일치")

    if not np.isin(feature_mask, [0, 1]).all():
        raise ValueError("마스크에는 0·1 또는 False·True만 사용 가능")

    if not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("배치 크기는 양의 정수 필요")

    valid_mask = feature_mask.astype(bool)

    if not np.isfinite(values[valid_mask]).all():
        raise ValueError("유효값 위치에 결측값 또는 무한대 존재")

    # 무효 위치는 0으로 채우고 점수 계산에서 제외
    clean_values = np.where(valid_mask, values, 0.0)
    valid_counts = valid_mask.sum(axis=(1, 2))
    scorable = valid_counts > 0

    scores = np.full(len(values), np.nan, dtype=np.float64)
    scorable_indices = np.flatnonzero(scorable)

    model.eval()
    model_device = next(model.parameters()).device

    with torch.inference_mode():
        for start in range(0, len(scorable_indices), batch_size):
            indices = scorable_indices[start:start + batch_size]

            batch_values = torch.as_tensor(
                clean_values[indices],
                dtype=torch.float32,
                device=model_device,
            )
            batch_mask = torch.as_tensor(
                valid_mask[indices],
                dtype=torch.bool,
                device=model_device,
            )

            reconstructed = model(batch_values, batch_mask)

            squared_error = (reconstructed - batch_values).square()
            squared_error = squared_error.masked_fill(~batch_mask, 0.0)

            batch_scores = (
                squared_error.sum(dim=(1, 2))
                / batch_mask.sum(dim=(1, 2))
            )

            if not torch.isfinite(batch_scores).all().item():
                raise ValueError("추론 점수에 비유한값 발생")

            scores[indices] = batch_scores.cpu().numpy()

    # 판정 불가 구간은 경보값도 결측으로 유지
    predictions = pd.array([pd.NA] * len(values), dtype="Int64")
    predictions[scorable] = (
        scores[scorable] >= THRESHOLD
    ).astype(np.int64)

    return pd.DataFrame({
        "window_position": np.arange(len(values)),
        "score": scores,
        "prediction": predictions,
        "valid_value_count": valid_counts,
        "status": np.where(scorable, "scored", "unscorable"),
    })

def predict_raw_windows(raw_values, feature_mask, batch_size=128):
    scaled_values, valid_mask = standardize_windows(
        raw_values,
        feature_mask,
    )

    return predict_windows(
        scaled_values,
        valid_mask,
        batch_size=batch_size,
    )


def load_pipeline(config_path, device=None):
    global model, FEATURE_ORDER, WINDOW_LENGTH, THRESHOLD, parameter_table

    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))

    # 추론에 필요한 모델·표준화 파일의 변경 여부 확인
    for name in ["model_config", "model_weights", "normalization_config"]:
        artifact = config["artifacts"][name]
        path = Path(artifact["path"])

        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)

        if digest.hexdigest() != artifact["sha256"]:
            raise ValueError(f"참조 파일 변경 확인 필요: {name}")

    model_settings = json.loads(
        Path(config["artifacts"]["model_config"]["path"]).read_text(
            encoding="utf-8"
        )
    )
    normalization = json.loads(
        Path(config["artifacts"]["normalization_config"]["path"]).read_text(
            encoding="utf-8"
        )
    )

    FEATURE_ORDER = list(config["feature_columns"])
    WINDOW_LENGTH = int(config["window_length"])
    THRESHOLD = float(config["threshold"])

    if FEATURE_ORDER != list(model_settings["feature_columns"]):
        raise ValueError("모델·추론 설정의 변수 순서 불일치")
    if WINDOW_LENGTH != int(model_settings["window_length"]):
        raise ValueError("모델·추론 설정의 윈도우 길이 불일치")
    if THRESHOLD != float(model_settings["threshold"]):
        raise ValueError("모델·추론 설정의 임계값 불일치")
    if config["threshold_operator"] != ">=":
        raise ValueError("임계값 비교 연산자 확인 필요")
    if not np.isfinite(THRESHOLD):
        raise ValueError("유효하지 않은 임계값")
    if normalization["fit_split"] != "train":
        raise ValueError("Train 기준 표준화 설정 필요")

    parameter_table = {
        item["feature"]: item
        for item in normalization["parameters"]
    }

    for feature in FEATURE_ORDER:
        parameter = parameter_table[feature]
        if (
            parameter["method"] != "standardize"
            or not np.isfinite(parameter["center"])
            or not np.isfinite(parameter["scale"])
            or parameter["scale"] <= 0
        ):
            raise ValueError(f"표준화 설정 확인 필요: {feature}")

    selected_device = torch.device(
        device if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model = MaskedAutoencoder(
        window_length=WINDOW_LENGTH,
        feature_count=len(FEATURE_ORDER),
        hidden_dim=int(model_settings.get("hidden_dim", 64)),
        latent_dim=int(model_settings.get("latent_dim", 16)),
    ).to(selected_device)

    weights = torch.load(
        config["artifacts"]["model_weights"]["path"],
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(weights, strict=True)
    model.eval()

    return {
        "model": config["model_name"],
        "device": str(selected_device),
        "threshold": THRESHOLD,
    }
