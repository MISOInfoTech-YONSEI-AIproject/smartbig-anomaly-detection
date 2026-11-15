"""Per-window mask-aware tree features; no fitting across patients or splits."""
import numpy as np

STAT_NAMES = ("mean", "std", "min", "max", "range", "first", "last", "net_change",
              "slope_per_step", "adjacent_abs_change", "observed_fraction", "max_missing_run")


def extract_window_features(values, mask, feature_names):
    values, mask = np.asarray(values), np.asarray(mask)
    if values.ndim != 3 or mask.shape != values.shape or mask.dtype != bool:
        raise ValueError("같은 크기의 3차원 값과 bool 마스크가 필요합니다.")
    if len(feature_names) != values.shape[2] or not np.isfinite(values[mask]).all():
        raise ValueError("변수 이름 또는 유효 관측값을 확인하세요.")
    n, length, channels = values.shape
    result = np.full((n, channels*len(STAT_NAMES)), np.nan, np.float64)
    for row in range(n):
        for channel in range(channels):
            valid = mask[row, :, channel]
            idx = np.flatnonzero(valid)
            missing, longest = 0, 0
            for is_valid in valid:
                missing = 0 if is_valid else missing+1
                longest = max(longest, missing)
            stats = np.full(len(STAT_NAMES), np.nan)
            stats[-2:] = [len(idx)/length, longest]
            if len(idx):
                x = values[row, idx, channel].astype(float)
                stats[:8] = [x.mean(), x.std(), x.min(), x.max(), x.max()-x.min(), x[0], x[-1], x[-1]-x[0]]
                if len(idx) >= 2:
                    t = idx.astype(float)-idx.mean()
                    stats[8] = np.dot(t, x-x.mean())/np.dot(t, t)
                pairs = valid[1:] & valid[:-1]
                if pairs.any():
                    stats[9] = np.abs(np.diff(values[row, :, channel]))[pairs].mean()
            result[row, channel*len(STAT_NAMES):(channel+1)*len(STAT_NAMES)] = stats
    return result, [f"{name}__{stat}" for name in feature_names for stat in STAT_NAMES]


def masked_log_loss(y, probabilities, mask):
    y, p, mask = np.asarray(y), np.asarray(probabilities), np.asarray(mask, dtype=bool)
    if y.shape != p.shape or mask.shape != y.shape:
        raise ValueError("라벨·확률·마스크 크기가 다릅니다.")
    if not mask.any(): return None
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("확률은 0~1 사이의 유한값이어야 합니다.")
    p = np.clip(p[mask].astype(float), 1e-7, 1-1e-7)
    truth = y[mask]
    return float(-(truth*np.log(p)+(1-truth)*np.log1p(-p)).mean())
