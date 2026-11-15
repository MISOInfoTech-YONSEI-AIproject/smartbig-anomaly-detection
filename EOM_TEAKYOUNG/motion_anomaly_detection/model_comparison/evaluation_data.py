"""Controlled pattern-injection benchmark; labels mean injected, never clinical risk."""
from pathlib import Path
from dataclasses import replace
import csv
import io
import zipfile
import numpy as np

MAIN_TYPES = ("spike", "level_shift", "stuck")
HOLDOUT_TYPE = "oscillation"


def read_scalers(zip_path):
    suffix = "KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/normalization_parameters.csv"
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.endswith(suffix)]
        if len(names) != 1: raise ValueError("정규화 기준 파일을 하나만 찾아야 합니다.")
        rows = csv.DictReader(io.StringIO(archive.read(names[0]).decode("utf-8-sig")))
        return {r["변수"]: (float(r["중심값"]), float(r["나눗값"])) for r in rows}


def raw_motion(d, scalers):
    center, scale = scalers["motion_index"]
    return d.X[:, :, 0].astype(np.float64)*scale+center


def coherent_view(d, motion, scalers):
    """Recompute motion-derived inputs consistently for both reference and injected views.

    Original masks are never expanded. The first two MA positions and first delta
    position lack pre-window context, so are masked identically in BOTH classes.
    """
    x, m = d.X.copy(), d.feature_mask.copy()
    center, scale = scalers["motion_index"]
    x[:, :, 0] = np.where(m[:, :, 0], (motion-center)/scale, 0)
    m[:, :, 1:4] = False; x[:, :, 1:4] = 0
    for t in range(d.X.shape[1]):
        if t >= 2:
            valid = d.feature_mask[:, t, 1] & d.feature_mask[:, t-2:t+1, 0].all(1)
            average = motion[:, t-2:t+1].mean(1)
            for c, name, values in [(1, "motion_ma3", average),
                                     (2, "motion_residual_ma3", motion[:, t]-average)]:
                use = valid & d.feature_mask[:, t, c]
                center, scale = scalers[name]
                x[:, t, c] = np.where(use, (values-center)/scale, 0)
                m[:, t, c] = use
        if t >= 1:
            valid = d.feature_mask[:, t, 3] & d.feature_mask[:, t-1:t+1, 0].all(1)
            center, scale = scalers["motion_delta1"]
            x[:, t, 3] = np.where(valid, (motion[:, t]-motion[:, t-1]-center)/scale, 0)
            m[:, t, 3] = valid
    assert np.isfinite(x).all() and np.all(x[~m] == 0)
    return x, m


def inject_one(values, valid, kind, random):
    out = values.copy()
    if kind == "spike":
        choices = np.flatnonzero(valid & (np.arange(len(valid)) >= 3) & (np.arange(len(valid)) < len(valid)-2))
        t = int(random.choice(choices)); amount = random.uniform(.45, .65)
        out[t] = np.clip(out[t] + (amount if out[t] < .5 else -amount), 0, 1)
        start, end = t, t+1
    else:
        length = int(random.integers(8, 13))
        possible = [s for s in range(3, len(values)-length+1) if valid[s:s+length].sum() >= 4]
        if not possible: raise ValueError("변형에 필요한 관측값이 부족합니다.")
        start = int(random.choice(possible)); end = start+length
        idx = np.flatnonzero(valid[start:end])+start
        if kind == "level_shift":
            amount = random.uniform(.25, .45)
            out[idx] = np.clip(out[idx] + (amount if np.median(out[idx]) < .5 else -amount), 0, 1)
        elif kind == "stuck":
            center = float(np.median(out[idx]))
            level = random.uniform(.55, .85) if center < .5 else random.uniform(.15, .45)
            out[idx] = level
        elif kind == "oscillation":
            amount = random.uniform(.2, .4)
            out[idx] = np.clip(out[idx] + np.where((idx-start) % 2 == 0, amount, -amount), 0, 1)
        else: raise ValueError("알 수 없는 변형 유형")
    changed = np.flatnonzero(valid & (np.abs(out-values) > 1e-6))
    if len(changed) == 0: raise ValueError("변형 후 값이 바뀌지 않았습니다.")
    assert np.array_equal(out[~valid], values[~valid])
    return out, {"type": kind, "start_step": start, "end_step_exclusive": end,
                 "changed_motion_points": len(changed), "max_absolute_change": float(np.abs(out-values)[changed].max())}


def build_split(d, scalers, seed, split, heldout=False):
    if split not in {"validation", "test"}:
        raise ValueError("변형 생성은 Validation/Test에만 허용됩니다.")
    random = np.random.default_rng(seed)
    original_motion = raw_motion(d, scalers)
    reference_x, reference_m = coherent_view(d, original_motion, scalers)
    kinds = ([HOLDOUT_TYPE]*len(d.X) if heldout else
             np.asarray(MAIN_TYPES)[random.permutation(len(d.X)) % len(MAIN_TYPES)].tolist())
    modified_motion = original_motion.copy(); details = []
    for i, kind in enumerate(kinds):
        modified_motion[i], record = inject_one(original_motion[i], d.feature_mask[i, :, 0], kind, random)
        details.append({"source_window_id": str(d.window_ids[i]), "split": split, **record})
    injected_x, injected_m = coherent_view(d, modified_motion, scalers)
    assert np.array_equal(reference_m, injected_m), "변형 여부가 결측 패턴에 노출되면 안 됩니다."
    assert np.array_equal(reference_x[:, :, 4:], injected_x[:, :, 4:]), "비대상 상태값을 바꾸면 안 됩니다."
    x = np.concatenate([reference_x, injected_x]); mask = np.concatenate([reference_m, injected_m])
    n = len(d.X); metadata = []; ids = []
    for variant in ("reference", "injected"):
        for i, source in enumerate(d.metadata):
            wid = str(d.window_ids[i])+"__"+variant+("_holdout" if heldout else "")
            metadata.append({**source, "window_id": wid, "source_window_id": str(d.window_ids[i]),
                             "injection_type": "reference" if variant == "reference" else kinds[i]})
            ids.append(wid)
    y = np.concatenate([np.zeros(n), np.ones(n)]).astype(np.float32)[:, None]
    result = replace(d, X=x, feature_mask=mask, window_ids=np.asarray(ids), metadata=metadata,
                     y=y, label_mask=np.ones_like(y, bool))
    assert not np.shares_memory(result.X, d.X)
    return result, details


