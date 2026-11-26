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
    allowed_types: Optional[Tuple[int, ...]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate on-the-fly self-supervised pseudo-anomalies for window batches [B, W, F].

    Uses varied durations/magnitudes (distinct from the validation benchmark templates)
    and modifies strictly ``mask_win == 1`` entries.
    """
    if rng is None:
        rng = np.random.default_rng()

    allowed = tuple(range(4)) if allowed_types is None else tuple(int(t) for t in allowed_types)
    bsz, win_len, n_feat = X_win.shape
    X_aug = X_win.copy()
    y_aug = np.zeros((bsz, win_len), dtype=np.float32)
    step_has_obs = mask_win.sum(axis=-1) > 0.5

    for i in range(bsz):
        if rng.random() >= anomaly_prob:
            continue

        aug_type = int(rng.choice(allowed))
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


OOD_SCENARIO_NAMES: Tuple[str, ...] = (
    "ood_oscillation",
    "ood_step_shift",
    "ood_intermittent_chaos",
)


def augment_batch_selfsup_v2(
    X_win: np.ndarray,
    mask_win: np.ndarray,
    continuous_idx: List[int],
    binary_idx: List[int],
    anomaly_prob: float = 0.55,
    allowed_types: Optional[Tuple[int, ...]] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate multi-segment, channel-labeled pseudo-anomalies for [B, W, F] windows.

    Supports 6 perturbation families (0..5) filterable via ``allowed_types`` for strict
    Leave-One-Family-Out (LOFO) validation, returning ``(X_aug, mask_win, Y_step, Y_ch)``.
    Strictly modifies only entries where ``mask_win == 1``.
    """
    if rng is None:
        rng = np.random.default_rng()

    allowed = tuple(range(6)) if allowed_types is None else tuple(int(t) for t in allowed_types)
    if not allowed:
        raise ValueError("allowed_types must contain at least one perturbation type.")

    bsz, win_len, n_feat = X_win.shape
    X_aug = X_win.copy()
    Y_ch = np.zeros((bsz, win_len, n_feat), dtype=np.float32)
    step_has_obs = mask_win.sum(axis=-1) > 0.5

    dur_bounds = {
        0: (3, max(4, min(22, win_len // 2) + 1)),
        1: (2, max(3, min(10, win_len // 3) + 1)),
        2: (5, max(6, min(26, win_len // 2) + 1)),
        3: (3, max(4, min(16, win_len // 2) + 1)),
        4: (4, max(5, min(18, win_len // 2) + 1)),
        5: (6, max(7, min(20, win_len // 2) + 1)),
    }

    for i in range(bsz):
        if rng.random() >= anomaly_prob:
            continue

        n_segs = 1 if rng.random() < 0.75 else 2
        occupied = np.zeros(win_len, dtype=bool)

        for _seg in range(n_segs):
            aug_type = int(rng.choice(allowed))
            lo, hi = dur_bounds.get(aug_type, (3, max(4, win_len // 2)))
            dur = int(rng.integers(lo, hi))
            if dur > win_len:
                dur = win_len

            placed = False
            s = 0
            e = dur
            for _attempt in range(8):
                cand_s = int(rng.integers(0, win_len - dur + 1))
                cand_e = cand_s + dur
                if not occupied[max(0, cand_s - 2) : min(win_len, cand_e + 2)].any():
                    s, e = cand_s, cand_e
                    occupied[s:e] = True
                    placed = True
                    break
            if not placed:
                continue

            touched_ch = np.zeros((dur, n_feat), dtype=bool)

            if aug_type == 0 and continuous_idx:  # CutAddPaste + linear trend
                donor = int(rng.integers(0, bsz))
                d_s = int(rng.integers(0, win_len - dur + 1))
                n_ch = int(rng.integers(1, max(2, len(continuous_idx) + 1)))
                channels = rng.choice(continuous_idx, size=min(n_ch, len(continuous_idx)), replace=False)
                slope = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.6, 4.5))
                trend = np.linspace(0.0, slope, dur, dtype=np.float32)
                for j in channels:
                    obs = mask_win[i, s:e, j] > 0.5
                    if obs.any():
                        X_aug[i, s:e, j] = np.where(
                            obs, X_win[donor, d_s : d_s + dur, j] + trend, 0.0
                        )
                        touched_ch[:, j] |= obs

            elif aug_type == 1 and continuous_idx:  # Signed local burst / spike
                n_ch = int(rng.integers(1, min(5, len(continuous_idx)) + 1))
                channels = rng.choice(continuous_idx, size=n_ch, replace=False)
                mag = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.2, 5.5))
                for j in channels:
                    obs = mask_win[i, s:e, j] > 0.5
                    if obs.any():
                        noise = rng.normal(mag, 0.45, size=dur).astype(np.float32)
                        X_aug[i, s:e, j] = np.where(obs, X_aug[i, s:e, j] + noise, 0.0)
                        touched_ch[:, j] |= obs

            elif aug_type == 2 and continuous_idx:  # Local freeze + monotonic ramp channel
                ramp_ch = int(rng.choice(continuous_idx))
                for j in continuous_idx:
                    obs = mask_win[i, s:e, j] > 0.5
                    if not obs.any():
                        continue
                    if j == ramp_ch and len(continuous_idx) > 1:
                        ramp = np.linspace(2.0, float(rng.uniform(3.2, 5.0)), dur, dtype=np.float32)
                        X_aug[i, s:e, j] = np.where(obs, ramp, 0.0)
                    else:
                        val = float(rng.uniform(-1.5, 2.5))
                        X_aug[i, s:e, j] = np.where(obs, val, 0.0)
                    touched_ch[:, j] |= obs

            elif aug_type == 3:  # Binary flip / swap + optional low-motion contradiction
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
                            touched_ch[:, j] |= obs
                    if continuous_idx and rng.random() < 0.5:
                        j_c = int(continuous_idx[0])
                        obs_c = mask_win[i, s:e, j_c] > 0.5
                        if obs_c.any():
                            X_aug[i, s:e, j_c] = np.where(obs_c, float(rng.uniform(-1.2, -0.5)), 0.0)
                            touched_ch[:, j_c] |= obs_c
                elif continuous_idx:
                    j_c = int(rng.choice(continuous_idx))
                    obs_c = mask_win[i, s:e, j_c] > 0.5
                    if obs_c.any():
                        X_aug[i, s:e, j_c] = np.where(
                            obs_c, X_aug[i, s:e, j_c] + float(rng.uniform(2.5, 4.0)), 0.0
                        )
                        touched_ch[:, j_c] |= obs_c

            elif aug_type == 4 and continuous_idx:  # Local amplitude / variance warp
                lo_c = min(2, len(continuous_idx))
                hi_c = min(5, len(continuous_idx)) + 1
                n_ch = int(rng.integers(lo_c, hi_c))
                channels = rng.choice(continuous_idx, size=n_ch, replace=False)
                factor = (
                    float(rng.uniform(2.2, 4.0))
                    if rng.random() < 0.65
                    else float(rng.uniform(0.05, 0.20))
                )
                for j in channels:
                    obs = mask_win[i, s:e, j] > 0.5
                    if obs.any():
                        mu = float(np.mean(X_aug[i, s:e, j][obs]))
                        warped = mu + factor * (X_aug[i, s:e, j] - mu)
                        X_aug[i, s:e, j] = np.where(obs, warped, 0.0)
                        touched_ch[:, j] |= obs

            elif aug_type == 5 and continuous_idx:  # Cross-channel temporal desynchronization
                lo_c = min(2, len(continuous_idx))
                hi_c = min(4, len(continuous_idx)) + 1
                n_ch = int(rng.integers(lo_c, hi_c))
                channels = rng.choice(continuous_idx, size=n_ch, replace=False)
                shift = int(rng.choice([-1, 1])) * int(rng.integers(3, max(4, min(10, dur))))
                for j in channels:
                    obs = mask_win[i, s:e, j] > 0.5
                    if obs.any():
                        seg_vals = X_win[i, s:e, j]
                        loc_mean = float(np.mean(seg_vals[obs]))
                        filled = np.where(obs, seg_vals, loc_mean)
                        rolled = np.roll(filled, shift=shift)
                        X_aug[i, s:e, j] = np.where(obs, rolled, 0.0)
                        touched_ch[:, j] |= obs

            Y_ch[i, s:e, :] = np.where(
                touched_ch & (mask_win[i, s:e, :] > 0.5), 1.0, Y_ch[i, s:e, :]
            )

    X_aug = np.where(mask_win > 0.5, X_aug, 0.0).astype(np.float32)
    Y_ch = np.where(mask_win > 0.5, Y_ch, 0.0).astype(np.float32)
    Y_step = np.where((Y_ch.sum(axis=-1) > 0.5) & step_has_obs, 1.0, 0.0).astype(np.float32)
    return X_aug, mask_win.astype(np.float32), Y_step, Y_ch


def _apply_ood_scenario(
    X: np.ndarray,
    mask: np.ndarray,
    p: int,
    s: int,
    e: int,
    sc_name: str,
    continuous_idx: List[int],
    binary_idx: List[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject one unseen OOD anomaly family returning [dur, F] boolean channel mask."""
    dur = e - s
    n_feat = X.shape[-1]
    touched_ch = np.zeros((dur, n_feat), dtype=bool)
    lo_c = min(2, len(continuous_idx))
    hi_c = min(4, len(continuous_idx)) + 1

    if sc_name == "ood_oscillation" and continuous_idx:
        channels = rng.choice(continuous_idx, size=int(rng.integers(lo_c, hi_c)), replace=False)
        amp = float(rng.uniform(2.2, 3.8))
        period = float(rng.uniform(3.0, 6.0))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        t_arr = np.arange(dur, dtype=np.float32)
        wave = (amp * np.sin((2.0 * np.pi * t_arr) / period + phase)).astype(np.float32)
        for j in channels:
            obs = mask[p, s:e, j] > 0.5
            if obs.any():
                X[p, s:e, j] = np.where(obs, X[p, s:e, j] + wave, 0.0)
                touched_ch[:, j] = obs

    elif sc_name == "ood_step_shift" and continuous_idx:
        channels = rng.choice(continuous_idx, size=int(rng.integers(lo_c, hi_c)), replace=False)
        jump = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(2.2, 3.5))
        for j in channels:
            obs = mask[p, s:e, j] > 0.5
            if obs.any():
                X[p, s:e, j] = np.where(obs, X[p, s:e, j] + jump, 0.0)
                touched_ch[:, j] = obs

    else:  # ood_intermittent_chaos
        if continuous_idx:
            channels = rng.choice(continuous_idx, size=int(rng.integers(lo_c, hi_c)), replace=False)
            t_alt = (np.arange(dur) % 2) == 0
            for j in channels:
                obs = mask[p, s:e, j] > 0.5
                if obs.any():
                    burst = rng.choice([-1.0, 1.0], size=dur).astype(np.float32) * rng.uniform(
                        2.5, 4.0, size=dur
                    ).astype(np.float32)
                    delta_v = np.where(t_alt, burst, 0.0).astype(np.float32)
                    X[p, s:e, j] = np.where(obs, X[p, s:e, j] + delta_v, 0.0)
                    touched_ch[:, j] = obs & t_alt
        if binary_idx:
            b_chs = rng.choice(binary_idx, size=min(2, len(binary_idx)), replace=False)
            t_flip = (np.arange(dur) % 2) == 1
            for j in b_chs:
                obs = mask[p, s:e, j] > 0.5
                if obs.any():
                    flipped = np.where(t_flip, 1.0 - X[p, s:e, j], X[p, s:e, j])
                    X[p, s:e, j] = np.where(obs, flipped, 0.0)
                    touched_ch[:, j] |= obs & t_flip

    return touched_ch


def inject_unseen_ood_benchmark(
    X_clean: np.ndarray,
    mask_clean: np.ndarray,
    deltas_clean: np.ndarray,
    feature_names: List[str],
    continuous_idx: List[int],
    binary_idx: List[int],
    seed: int = 7777,
) -> ValidationBenchmark:
    """Create a strict unseen-OOD stress benchmark disjoint from self-supervised augmentations."""
    del feature_names  # interface parity with inject_validation_benchmark
    n_patients, seq_len, n_feat = X_clean.shape
    dur_ranges = {
        "ood_oscillation": (8, 19),
        "ood_step_shift": (15, 29),
        "ood_intermittent_chaos": (10, 21),
    }

    scenarios: Dict[str, Dict[str, np.ndarray]] = {}
    for offset, sc_name in enumerate(OOD_SCENARIO_NAMES):
        rng = np.random.default_rng(seed + offset * 131)
        X_mod = X_clean.copy()
        y_true = np.zeros((n_patients, seq_len), dtype=np.int32)
        y_ch_true = np.zeros((n_patients, seq_len, n_feat), dtype=np.int32)

        n_sel = max(1, int(round(n_patients * 0.40)))
        selected_patients = rng.choice(n_patients, size=n_sel, replace=False)
        lo, hi = dur_ranges[sc_name]

        for p in selected_patients:
            n_segs = int(rng.integers(1, 3))
            occupied = np.zeros(seq_len, dtype=bool)
            for _ in range(n_segs):
                dur = int(rng.integers(lo, hi))
                placed = False
                s, e = 0, dur
                for _attempt in range(10):
                    cand_s = int(rng.integers(5, seq_len - dur - 5))
                    cand_e = cand_s + dur
                    if not occupied[max(0, cand_s - 5) : min(seq_len, cand_e + 5)].any():
                        s, e = cand_s, cand_e
                        occupied[s:e] = True
                        placed = True
                        break
                if not placed:
                    continue
                touched_ch = _apply_ood_scenario(
                    X_mod, mask_clean, int(p), s, e, sc_name, continuous_idx, binary_idx, rng
                )
                y_ch_true[p, s:e, :] = np.where(touched_ch, 1, y_ch_true[p, s:e, :])
                y_true[p, s:e] = np.where(touched_ch.any(axis=-1), 1, y_true[p, s:e])

        X_mod = np.where(mask_clean > 0.5, X_mod, 0.0).astype(np.float32)
        scenarios[sc_name] = {
            "X": X_mod,
            "mask": mask_clean.copy(),
            "deltas": deltas_clean.copy(),
            "y_true": y_true,
            "y_ch_true": y_ch_true,
        }

    # Combined OOD suite across 60% of patients
    rng = np.random.default_rng(seed + 999)
    X_comb = X_clean.copy()
    y_comb = np.zeros((n_patients, seq_len), dtype=np.int32)
    y_ch_comb = np.zeros((n_patients, seq_len, n_feat), dtype=np.int32)
    sc_id = np.zeros((n_patients, seq_len), dtype=np.int32)

    n_sel = max(1, int(round(n_patients * 0.60)))
    chosen = rng.choice(n_patients, size=n_sel, replace=False)
    for idx_p, p in enumerate(chosen):
        sc_idx = idx_p % len(OOD_SCENARIO_NAMES)
        sc_name = OOD_SCENARIO_NAMES[sc_idx]
        lo, hi = dur_ranges[sc_name]
        dur = int(rng.integers(lo, hi))
        s = int(rng.integers(10, seq_len - dur - 10))
        e = s + dur
        touched_ch = _apply_ood_scenario(
            X_comb, mask_clean, int(p), s, e, sc_name, continuous_idx, binary_idx, rng
        )
        touched_step = touched_ch.any(axis=-1)
        y_ch_comb[p, s:e, :] = np.where(touched_ch, 1, y_ch_comb[p, s:e, :])
        y_comb[p, s:e] = np.where(touched_step, 1, 0)
        sc_id[p, s:e] = np.where(touched_step, sc_idx + 1, 0)

    X_comb = np.where(mask_clean > 0.5, X_comb, 0.0).astype(np.float32)
    scenarios["combined_ood"] = {
        "X": X_comb,
        "mask": mask_clean.copy(),
        "deltas": deltas_clean.copy(),
        "y_true": y_comb,
        "y_ch_true": y_ch_comb,
        "scenario_id": sc_id,
    }
    return ValidationBenchmark(scenarios=scenarios)
