from pathlib import Path
import hashlib
import json
import random
import sys

import joblib
import numpy as np
import pandas as pd
import optuna
from sklearn.neighbors import LocalOutlierFactor

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent
ROOT = MODEL.parents[1]
sys.path.insert(0, str(MODEL / "lof_refinement/src"))
from refinement_core import SelectedFeatures, quality_gate
from core import Dataset, policies, evaluation

SEEDS = (7, 17, 37)
TYPES = ("isolated_spike", "level_shift")
BUDGETS = ("alarm_01", "alarm_05", "alarm_10", "alarm_20")
BASE = (75, "manhattan")
OUT = HERE / "results"


def save(name, obj):
    (OUT / name).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def group_key(group):
    return hashlib.sha256(f"20261123/{group}".encode()).digest()


def mask_copies(train, seed):
    rng = np.random.default_rng(seed)
    target = int(len(train["motion"]) * 0.05)
    rows, masks = [], []
    for i in rng.permutation(len(train["motion"])):
        mask = train["mask"][i]
        if mask.sum() < 25:
            continue
        for j in rng.permutation(np.flatnonzero(mask)):
            candidate = mask.copy()
            candidate[j] = False
            if quality_gate(train["motion"][i : i + 1], candidate[None])[0]:
                rows.append(i)
                masks.append(candidate)
                break
        if len(rows) == target:
            break
    idx = np.asarray(rows)
    assert len(idx) == target and len(np.unique(idx)) == target
    masked = np.stack(masks)
    assert np.all((train["mask"][idx] != masked).sum(axis=1) == 1)
    return idx, dict(motion=train["motion"][idx], mask=masked, past=train["past"][idx])


def main():
    OUT.mkdir(exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    protocol = json.loads((MODEL / "lof_refinement/results/protocol.json").read_text())
    for item in protocol["inputs"]:
        if not Path(item["path"]).name.startswith("test_"):
            assert (
                hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest()
                == item["sha256"]
            )
    source = Dataset(ROOT)
    train = source.original("train")
    valid = source.evaluation("validation")
    originals = source.original("validation")
    groups = sorted(set(originals["meta"].split_group_id), key=group_key)
    tune_groups = set(groups[: round(len(groups) * 0.6)])
    scope = {}
    split_info = []
    for side, selected in [
        ("search", tune_groups),
        ("check", set(groups) - tune_groups),
    ]:
        ev = valid["meta"].split_group_id.isin(selected) & valid[
            "meta"
        ].evaluation_role.eq("primary")
        orig = originals["meta"].split_group_id.isin(selected)
        idx, oi = np.flatnonzero(ev), np.flatnonzero(orig)
        m = valid["meta"].iloc[idx].reset_index(drop=True)
        y = valid["y"][idx]
        scope[side] = (idx, oi, m, y)
        split_info.append(
            dict(
                side=side,
                groups=len(selected),
                original_windows=len(oi),
                pairs=int(y.sum()),
                spike_pairs=int(
                    ((y == 1) & m.paired_transformation_type.eq(TYPES[0])).sum()
                ),
            )
        )
    assert set(train["meta"].split_group_id).isdisjoint(groups)
    assert set(scope["search"][2].pair_id).isdisjoint(scope["check"][2].pair_id)
    save(
        "design.json",
        dict(
            seeds=SEEDS,
            split=split_info,
            train_windows=len(train["mask"]),
            baseline=BASE,
            trials_per_seed=16,
            k="25 to 150 by 5",
            metrics=["euclidean", "manhattan"],
            test_scored=False,
            objective="mean of two type recalls across four alarm budgets",
            augmentation_rule="accept only if each training seed beats both clean and matched duplicates on search; fixed seed 7 for confirmation",
            confirmation_rule="promote only if paired group bootstrap lower 95% bound for recall gain exceeds zero",
        ),
    )
    processor = SelectedFeatures("full", "mean60").fit(train)
    x, v, o = [processor.transform(b) for b in (train, valid, originals)]
    xcheck = np.r_[v, o]

    def predict(k, metric, fit_x):
        mdl = LocalOutlierFactor(
            n_neighbors=k, metric=metric, novelty=True, n_jobs=1
        ).fit(fit_x)
        scores = -mdl.score_samples(xcheck)
        return mdl, scores[: len(v)], scores[len(v) :]

    def fit_threshold(sc):
        idx, oi, m, y = scope["search"]
        return policies(m, y, sc[0][idx], sc[1][oi])

    def objective(sc, thresholds):
        idx, _, m, y = scope["search"]
        hit = np.stack([sc[0][idx] >= thresholds[t] for t in BUDGETS])
        return float(
            np.mean(
                [
                    hit[
                        :, (y == 1) & m.paired_transformation_type.eq(t).to_numpy()
                    ].mean()
                    for t in TYPES
                ]
            )
        )

    repeat_scores = []
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        _, ev, orig = predict(*BASE, x)
        repeat_scores.append((ev, orig))
    assert all(
        np.array_equal(pair[j], repeat_scores[0][j])
        for pair in repeat_scores
        for j in (0, 1)
    )
    prior = joblib.load(MODEL / "lof_refinement/models/selected_model.joblib")[
        "model"
    ].score(valid)
    np.testing.assert_allclose(prior, repeat_scores[0][0], rtol=0, atol=1e-12)
    cache = {}

    def score_config(key):
        if key not in cache:
            _, e, o2 = predict(*key, x)
            cache[key] = objective((e, o2), fit_threshold((e, o2)))
        return cache[key]

    trials = []
    for seed in SEEDS:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=6),
        )
        study.enqueue_trial(dict(k=75, metric="manhattan"))

        def trial_score(trial):
            key = (
                trial.suggest_int("k", 25, 150, step=5),
                trial.suggest_categorical("metric", ["manhattan", "euclidean"]),
            )
            return score_config(key)

        study.optimize(trial_score, n_trials=16, n_jobs=1)
        trials.extend(
            dict(seed=seed, trial=t.number, **t.params, objective=t.value)
            for t in study.trials
        )
    pd.DataFrame(trials).to_csv(OUT / "trials.csv", index=False)
    sampled = set(cache)
    for neighbors in range(25, 151, 5):
        for metric in ("manhattan", "euclidean"):
            score_config((neighbors, metric))
    pd.DataFrame(
        [
            dict(
                k=k,
                metric=metric,
                objective=value,
                sampled_by_optuna=(k, metric) in sampled,
            )
            for (k, metric), value in sorted(cache.items())
        ]
    ).to_csv(OUT / "search_space.csv", index=False)
    best = max(
        cache, key=lambda k: (cache[k], k == BASE, -abs(k[0] - 75), k[1] == "manhattan")
    )
    tuned, e, o2 = predict(*best, x)
    candidate = tuned
    tuned_sc = (e, o2)
    final_sc = tuned_sc
    aug = []
    for seed in SEEDS:
        ids, copies = mask_copies(train, seed)
        for name, extra in [
            ("duplicate", x[ids]),
            ("masked", processor.transform(copies)),
        ]:
            fitted, e, o2 = predict(*best, np.vstack((x, extra)))
            sc = (e, o2)
            aug.append(
                dict(
                    seed=seed,
                    mode=name,
                    extra=len(ids),
                    objective=objective(sc, fit_threshold(sc)),
                )
            )
            if seed == SEEDS[0] and name == "masked":
                mask_model, mask_sc = fitted, sc
    a = pd.DataFrame(aug)
    a.to_csv(OUT / "augmentation.csv", index=False)
    pivot = a.pivot(index="seed", columns="mode", values="objective")
    use_aug = bool(
        ((pivot.masked > pivot.duplicate) & (pivot.masked > cache[best])).all()
    )
    if use_aug:
        candidate, final_sc = mask_model, mask_sc
    base_sc = repeat_scores[0]
    t_base = fit_threshold(base_sc)
    t_can = fit_threshold(final_sc)
    save(
        "frozen.json",
        dict(
            k=best[0],
            metric=best[1],
            augmentation=use_aug,
            thresholds=t_can,
            baseline_thresholds=t_base,
        ),
    )
    frames = []
    idx, _, m, y = scope["check"]
    for name, sc, th in [("previous", base_sc, t_base), ("candidate", final_sc, t_can)]:
        frames.append(evaluation(m, y, sc[0][idx], th).assign(model=name))
    metrics = pd.concat(frames, ignore_index=True)
    metrics.to_csv(OUT / "confirmation.csv", index=False)
    # The two models share each group and the thresholds stay frozen across draws.
    group_codes, unique = pd.factorize(m.split_group_id)
    counts = np.zeros((len(unique), 2))
    diffs = np.zeros_like(counts)
    for ti, typ in enumerate(TYPES):
        take = (y == 1) & m.paired_transformation_type.eq(typ).to_numpy()
        gc = group_codes[take]
        counts[:, ti] = np.bincount(gc, minlength=len(unique))
        for t in BUDGETS:
            diff = (final_sc[0][idx][take] >= t_can[t]).astype(float) - (
                base_sc[0][idx][take] >= t_base[t]
            ).astype(float)
            diffs[:, ti] += np.bincount(gc, weights=diff, minlength=len(unique)) / len(
                BUDGETS
            )
    draw = np.random.default_rng(20261123).integers(
        len(unique), size=(2000, len(unique))
    )
    den = counts[draw].sum(1)
    ok = (den > 0).all(1)
    gains = (diffs[draw].sum(1)[ok] / den[ok]).mean(1)
    low, high = np.quantile(gains, [0.025, 0.975])
    summary = dict(
        seed_max_score_difference=0,
        base_search=score_config(BASE),
        best_search=cache[best],
        unique_settings=len(sampled),
        exhaustive_settings=len(cache),
        best_was_sampled_by_optuna=best in sampled,
        seeds_best=pd.DataFrame(trials)
        .sort_values(["objective", "trial"], ascending=[False, True])
        .drop_duplicates("seed")
        .sort_values("seed")
        .to_dict("records"),
        confirmation_gain=float((diffs.sum(0) / counts.sum(0)).mean()),
        confirmation_ci95=[float(low), float(high)],
        bootstrap_valid=len(gains),
        promotion=bool(low > 0),
        test_scored=False,
    )
    save("summary.json", summary)
    joblib.dump(
        dict(
            processor=processor,
            model=candidate,
            thresholds=t_can,
            augmentation=use_aug,
            score_sign=-1,
        ),
        OUT / "candidate.joblib",
        compress=3,
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
