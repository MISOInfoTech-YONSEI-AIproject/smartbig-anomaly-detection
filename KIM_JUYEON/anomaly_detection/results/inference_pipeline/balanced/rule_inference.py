import json
from pathlib import Path

import numpy as np
import pandas as pd


def predict_windows(values, feature_mask, feature_names, config_path=None):
    """표준화한 윈도우와 유효값 마스크의 점수·경보 산출."""
    if config_path is None:
        config_path = Path(__file__).with_name('inference_config.json')

    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if config['selected_model'] != 'rule_baseline' or config['threshold_operator'] != '>=':
        raise ValueError('지원하는 규칙 모델 또는 경보 기준 확인 필요')

    # 입력 변수 순서·배열 형태·마스크 확인
    expected_features = config['feature_columns']
    if list(feature_names) != expected_features:
        raise ValueError('입력 변수 순서 불일치')

    values = np.asarray(values, dtype=np.float64)
    feature_mask = np.asarray(feature_mask)
    expected_shape = (config['window_length'], len(expected_features))

    if values.ndim != 3 or values.shape[1:] != expected_shape:
        raise ValueError(f'입력 형태 확인 필요: (윈도우 수, {expected_shape[0]}, {expected_shape[1]})')
    if feature_mask.shape != values.shape or not np.isin(feature_mask, [0, 1]).all():
        raise ValueError('마스크 형태 또는 값 확인 필요')

    mask = feature_mask.astype(bool)
    if not np.isfinite(values[mask]).all():
        raise ValueError('유효 위치에 비유한 값 발견')

    # 유효값의 최대 절댓값과 고정 임계값 적용
    valid_count = mask.sum(axis=(1, 2))
    scorable = valid_count > 0
    scores = np.where(mask, np.abs(values), 0.0).max(axis=(1, 2))
    scores[~scorable] = np.nan

    predictions = pd.array(
        scores >= float(config['threshold']), dtype='Int8'
    )
    predictions[~scorable] = pd.NA

    return pd.DataFrame({
        'rule_score': scores,
        'prediction': predictions,
        'valid_value_count': valid_count,
        'status': np.where(scorable, 'scored', 'unscorable'),
    })
