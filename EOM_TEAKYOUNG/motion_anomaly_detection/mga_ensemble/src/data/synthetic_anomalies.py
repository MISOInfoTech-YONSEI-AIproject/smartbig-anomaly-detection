"""Domain-grounded synthetic anomaly benchmark & self-supervised augmentation.

All injections strictly respect authentic sensor missingness: values are modified only
where ``mask == 1``, never turning missing timesteps into fabricated observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


SCENARIO_NAMES: Tuple[str, ...] = (
    "spike_burst",
    "prolonged_freeze",
    "channel_contradiction",
    "contextual_drift",
)


@dataclass
class ValidationBenchmark:
    """Collection of validation anomaly benchmark scenarios."""

    scenarios: Dict[str, Dict[str, np.ndarray]]


def _idx_map(feature_names: List[str]) -> Dict[str, int]:
    return {name: i for i, name in enumerate(feature_names)}


def _apply_spike_burst(
    X: np.ndarray,
    mask: np.ndarray,
    p: int,
    s: int,
    e: int,
    fmap: Dict[str, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject 3-8 min sharp activity / vital spike strictly on observed entries."""
    mag = float(rng.uniform(3.5, 6.0))
    targets = ["motion_index", "motion_delta1", "motion_residual_ma3"]
    if "gateway_c05" in fmap:
        targets.extend(["gateway_c05", "gateway_c08"])

    touched = np.zeros(e - s, dtype=bool)
    for name in targets:
        if name not in fmap:
            continue
        j = fmap[name]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            jitter = rng.normal(loc=mag, scale=0.4, size=e - s).astype(np.float32)
            X[p, s:e, j] = np.where(obs, X[p, s:e, j] + jitter, 0.0)
            touched |= obs
    return touched


def _apply_prolonged_freeze(
    X: np.ndarray,
    mask: np.ndarray,
    p: int,
    s: int,
    e: int,
    fmap: Dict[str, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject 12-25 min flatline on motion/vitals plus elevated immobility ramp."""
    touched = np.zeros(e - s, dtype=bool)
    for name in ("motion_index", "motion_ma3", "motion_residual_ma3", "motion_delta1"):
        if name not in fmap:
            continue
        j = fmap[name]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            base = float(rng.uniform(-1.2, -0.6))
            X[p, s:e, j] = np.where(obs, base, 0.0)
            touched |= obs

    if "immobility_raw" in fmap:
        j = fmap["immobility_raw"]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            ramp = np.linspace(2.5, float(rng.uniform(3.5, 5.0)), e - s, dtype=np.float32)
            X[p, s:e, j] = np.where(obs, ramp, 0.0)
            touched |= obs

    for name in ("gateway_c05", "gateway_c08"):
        if name in fmap:
            j = fmap[name]
            obs = mask[p, s:e, j] > 0.5
            if obs.any():
                shift = float(rng.choice([-2.5, 2.5]))
                X[p, s:e, j] = np.where(obs, shift, 0.0)
                touched |= obs
    return touched


def _apply_channel_contradiction(
    X: np.ndarray,
    mask: np.ndarray,
    X_ref: np.ndarray,
    p: int,
    s: int,
    e: int,
    fmap: Dict[str, int],
    binary_idx: List[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject cross-channel state mismatch (exit/posture vs presence/motion)."""
    touched = np.zeros(e - s, dtype=bool)

    if "exit_flag" in fmap:
        j = fmap["exit_flag"]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            X[p, s:e, j] = np.where(obs, 1.0, 0.0)
            touched |= obs

    if "presence" in fmap:
        j = fmap["presence"]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            # Contradict exit_flag=1 with presence=1 and zeroed motion, or vice versa
            X[p, s:e, j] = np.where(obs, 1.0, 0.0)
            touched |= obs

    # Flip postures to standing/prone contradiction or donor binary pattern
    posture_cols = [c for c in fmap if c.startswith("posture_")]
    if posture_cols:
        # Force rare posture standing=1 when observed
        for pc in posture_cols:
            j = fmap[pc]
            obs = mask[p, s:e, j] > 0.5
            if obs.any():
                val = 1.0 if pc == "posture_standing" else 0.0
                X[p, s:e, j] = np.where(obs, val, 0.0)
                touched |= obs

    # Simultaneously clamp motion_index low while gateway spikes (if available)
    if "motion_index" in fmap:
        j = fmap["motion_index"]
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            X[p, s:e, j] = np.where(obs, -0.8, 0.0)
            touched |= obs

    if not touched.any() and binary_idx:
        n_p = X_ref.shape[0]
        donor = int((p + rng.integers(1, max(2, n_p))) % n_p)
        for j in binary_idx:
            obs = mask[p, s:e, j] > 0.5
            if obs.any():
                X[p, s:e, j] = np.where(obs, X_ref[donor, s:e, j], 0.0)
                touched |= obs

    return touched


def _apply_contextual_drift(
    X: np.ndarray,
    mask: np.ndarray,
    X_ref: np.ndarray,
    p: int,
    s: int,
    e: int,
    continuous_idx: List[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """CutAddPaste-style cross-patient patch transplant + linear drift on observed cells."""
    n_patients, seq_len, _ = X_ref.shape
    donor = int((p + rng.integers(1, max(2, n_patients))) % n_patients)
    d_start = int(rng.integers(0, seq_len - (e - s) + 1))

    touched = np.zeros(e - s, dtype=bool)
    sign = float(rng.choice([-1.0, 1.0]))
    drift = np.linspace(0.0, sign * float(rng.uniform(2.5, 4.0)), e - s, dtype=np.float32)

    # Transplant subset of continuous channels so cross-channel context breaks cleanly
    chosen = rng.choice(
        continuous_idx,
        size=max(2, len(continuous_idx) // 2),
        replace=False,
    )
    for j in chosen:
        obs = mask[p, s:e, j] > 0.5
        if obs.any():
            donor_patch = X_ref[donor, d_start : d_start + (e - s), j]
            X[p, s:e, j] = np.where(obs, donor_patch + drift, 0.0)
            touched |= obs
    return touched


def _inject_single_scenario(
    X_clean: np.ndarray,
    mask_clean: np.ndarray,
    deltas_clean: np.ndarray,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    scenario: str,
    seed: int,
    patient_fraction: float = 0.40,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_mod = X_clean.copy()
    n_patients, seq_len, _ = X_mod.shape
    y_true = np.zeros((n_patients, seq_len), dtype=np.int32)
    fmap = _idx_map(feature_names)

    n_selected = max(1, int(round(n_patients * patient_fraction)))
    selected_patients = rng.choice(n_patients, size=n_selected, replace=False)

    len_ranges = {
        "spike_burst": (3, 9),
        "prolonged_freeze": (12, 26),
        "channel_contradiction": (5, 16),
        "contextual_drift": (8, 19),
    }
    min_len, max_len = len_ranges[scenario]

    for p in selected_patients:
        n_segs = int(rng.integers(1, 3))
        occupied = np.zeros(seq_len, dtype=bool)
        for _ in range(n_segs):
            dur = int(rng.integers(min_len, max_len))
            for _attempt in range(10):
                s = int(rng.integers(5, seq_len - dur - 5))
                e = s + dur
                if not occupied[max(0, s - 5) : min(seq_len, e + 5)].any():
                    occupied[s:e] = True
                    break
            else:
                continue

            if scenario == "spike_burst":
                touched = _apply_spike_burst(X_mod, mask_clean, p, s, e, fmap, rng)
            elif scenario == "prolonged_freeze":
                touched = _apply_prolonged_freeze(X_mod, mask_clean, p, s, e, fmap, rng)
            elif scenario == "channel_contradiction":
                touched = _apply_channel_contradiction(
                    X_mod, mask_clean, X_clean, p, s, e, fmap, binary_idx, rng
                )
            elif scenario == "contextual_drift":
                touched = _apply_contextual_drift(
                    X_mod, mask_clean, X_clean, p, s, e, continuous_idx, rng
                )
            else:
                raise ValueError(f"Unknown scenario '{scenario}'")

            y_true[p, s:e] = np.where(touched, 1, y_true[p, s:e])

    return {
        "X": X_mod,
        "mask": mask_clean.copy(),
        "deltas": deltas_clean.copy(),
        "y_true": y_true,
    }


def inject_validation_benchmark(
    X_val: np.ndarray,
    mask_val: np.ndarray,
    deltas_val: np.ndarray,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    seed: int = 2026,
) -> ValidationBenchmark:
    """Create 4 isolated validation scenarios plus a combined multi-scenario suite."""
    scenarios: Dict[str, Dict[str, np.ndarray]] = {}
    for offset, name in enumerate(SCENARIO_NAMES):
        scenarios[name] = _inject_single_scenario(
            X_clean=X_val,
            mask_clean=mask_val,
            deltas_clean=deltas_val,
            feature_names=feature_names,
            continuous_idx=continuous_idx,
            binary_idx=binary_idx,
            scenario=name,
            seed=seed + offset * 101,
            patient_fraction=0.40,
        )

    # Combined suite: assign 60% of validation patients to mixed anomaly scenarios
    rng = np.random.default_rng(seed + 999)
    n_patients, seq_len, _ = X_val.shape
    X_comb = X_val.copy()
    y_comb = np.zeros((n_patients, seq_len), dtype=np.int32)
    scenario_id = np.zeros((n_patients, seq_len), dtype=np.int32)
    fmap = _idx_map(feature_names)

    n_selected = int(round(n_patients * 0.60))
    chosen_patients = rng.choice(n_patients, size=n_selected, replace=False)

    for idx_p, p in enumerate(chosen_patients):
        sc_idx = idx_p % len(SCENARIO_NAMES)
        sc_name = SCENARIO_NAMES[sc_idx]
        if sc_name == "spike_burst":
            dur = int(rng.integers(3, 9))
            s = int(rng.integers(10, seq_len - dur - 10))
            touched = _apply_spike_burst(X_comb, mask_val, p, s, s + dur, fmap, rng)
        elif sc_name == "prolonged_freeze":
            dur = int(rng.integers(12, 25))
            s = int(rng.integers(10, seq_len - dur - 10))
            touched = _apply_prolonged_freeze(X_comb, mask_val, p, s, s + dur, fmap, rng)
        elif sc_name == "channel_contradiction":
            dur = int(rng.integers(5, 15))
            s = int(rng.integers(10, seq_len - dur - 10))
            touched = _apply_channel_contradiction(
                X_comb, mask_val, X_val, p, s, s + dur, fmap, binary_idx, rng
            )
        else:
            dur = int(rng.integers(8, 18))
            s = int(rng.integers(10, seq_len - dur - 10))
            touched = _apply_contextual_drift(
                X_comb, mask_val, X_val, p, s, s + dur, continuous_idx, rng
            )

        y_comb[p, s : s + dur] = np.where(touched, 1, 0)
        scenario_id[p, s : s + dur] = np.where(touched, sc_idx + 1, 0)

    scenarios["combined"] = {
        "X": X_comb,
        "mask": mask_val.copy(),
        "deltas": deltas_val.copy(),
        "y_true": y_comb,
        "scenario_id": scenario_id,
    }
    return ValidationBenchmark(scenarios=scenarios)


def augment_batch_selfsup(
    X_win: np.ndarray,
    mask_win: np.ndarray,
    continuous_idx: List[int],
    binary_idx: List[int],
    anomaly_prob: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate on-the-fly self-supervised pseudo-anomalies for window batches [B, W, F].

    Uses varied durations/magnitudes (distinct from the validation benchmark templates)
    and modifies strictly ``mask_win == 1`` entries.
    """
    if rng is None:
        rng = np.random.default_rng()

    bsz, win_len, n_feat = X_win.shape
    X_aug = X_win.copy()
    y_aug = np.zeros((bsz, win_len), dtype=np.float32)
    step_has_obs = mask_win.sum(axis=-1) > 0.5

    for i in range(bsz):
        if rng.random() >= anomaly_prob:
            continue

        aug_type = int(rng.integers(0, 4))
        dur = int(rng.integers(2, min(11, win_len)))
        s = int(rng.integers(0, win_len - dur + 1))
        e = s + dur
        touched = np.zeros(dur, dtype=bool)

        if aug_type == 0:  # CutAddPaste + linear trend
            donor = int(rng.integers(0, bsz))
            d_s = int(rng.integers(0, win_len - dur + 1))
            n_ch = int(rng.integers(1, max(2, len(continuous_idx))))
            channels = rng.choice(continuous_idx, size=n_ch, replace=False)
            slope = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.8, 4.5))
            trend = np.linspace(0.0, slope, dur, dtype=np.float32)
            for j in channels:
                obs = mask_win[i, s:e, j] > 0.5
                if obs.any():
                    X_aug[i, s:e, j] = np.where(
                        obs, X_win[donor, d_s : d_s + dur, j] + trend, 0.0
                    )
                    touched |= obs

        elif aug_type == 1:  # Local burst / spike
            n_ch = int(rng.integers(1, min(4, len(continuous_idx)) + 1))
            channels = rng.choice(continuous_idx, size=n_ch, replace=False)
            mag = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.5, 5.5))
            for j in channels:
                obs = mask_win[i, s:e, j] > 0.5
                if obs.any():
                    noise = rng.normal(mag, 0.5, size=dur).astype(np.float32)
                    X_aug[i, s:e, j] = np.where(obs, X_aug[i, s:e, j] + noise, 0.0)
                    touched |= obs

        elif aug_type == 2:  # Local freeze / flatline
            for j in continuous_idx:
                obs = mask_win[i, s:e, j] > 0.5
                if obs.any():
                    val = float(rng.uniform(-1.5, 2.5))
                    X_aug[i, s:e, j] = np.where(obs, val, 0.0)
                    touched |= obs

        else:  # Binary channel flip / cross-patient binary swap
            if binary_idx:
                donor = int(rng.integers(0, bsz))
                n_b = int(rng.integers(1, min(4, len(binary_idx)) + 1))
                b_chs = rng.choice(binary_idx, size=n_b, replace=False)
                for j in b_chs:
                    obs = mask_win[i, s:e, j] > 0.5
                    if obs.any():
                        if rng.random() < 0.5:
                            flipped = 1.0 - X_aug[i, s:e, j]
                        else:
                            flipped = X_win[donor, s:e, j]
                        X_aug[i, s:e, j] = np.where(obs, flipped, 0.0)
                        touched |= obs

        y_aug[i, s:e] = np.where(touched & step_has_obs[i, s:e], 1.0, 0.0)

    # Guarantee zero leakage into missing positions
    X_aug = np.where(mask_win > 0.5, X_aug, 0.0).astype(np.float32)
    return X_aug, mask_win.astype(np.float32), y_aug
