import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch

from core import (BUDGETS, FEATURE_SETS, SEEDS, TYPES, Dataset, Features, MaskedModel,
                  TabularModel, audit_data, evaluation, policies, quality_gate,
                  score_bundle, sha, subset, write_json)


def configurations():
    output = []
    for features in FEATURE_SETS:
        for family in ["knn", "lof", "iforest"]:
            for parameter in ([128, 256, 512] if family == "iforest" else [10, 30, 50]):
                output.append(dict(id=f"{family}_{features}_{parameter}", family=family,
                                   features=features, parameter=parameter))
    for personal in [False, True]:
        for aggregation in ["mean", "top20"]:
            output.append(dict(id=f"masked_mlp_{'personal' if personal else 'raw'}_{aggregation}",
                               family="masked_mlp", features="personal" if personal else "raw",
                               personal=personal, aggregation=aggregation))
    return output


def protocol(source):
    return dict(version="20261117-v1", source_commit=subprocess.check_output(
        ["git", "-C", str(source.root), "rev-parse", "HEAD"], text=True).strip(),
        code_sha256={p.name: sha(p) for p in [Path(__file__), Path(__file__).with_name("core.py")]},
        inputs=source.manifest(), configurations=configurations(), seeds=SEEDS,
        selection="maximum_mean_type_macro_recall_across_validation_alarm_01_05_10_20_then_macro_auroc_then_id",
        selection_types=TYPES, alarm_budgets=BUDGETS,
        alarm_calibration="maximum_conservative_threshold_across_all_original_validation_and_each_primary_paired_original",
        evaluation_unit="30_minute_window_score_at_window_end",
        fit_population="unmodified_training_records_not_confirmed_normal",
        preprocessing="train_only_median_imputation_and_median_IQR_scaling",
        history="same_patient_and_known_device_actual_previous_60_minutes_excluding_current_window_unknown_device_uses_train_fallback",
        feature_steps=["base16", "personal20", "personal_plus_trend24", "personal_plus_persistence24", "combined28", "train_correlation_pruned"],
        self_supervised=dict(architecture="masked_MLP_64_16_64", current_input="raw_motion_and_observed_mask",
                             optional_context="past_mean_std_and_availability_only",
                             masking="50_percent_random_20_percent_points_and_50_percent_contiguous_6_points",
                             score="hide_each_of_five_disjoint_6_minute_blocks_and_reconstruct_observed_positions",
                             max_epochs=50, patience=8, optimizer="AdamW_lr0.001_weight_decay0.0001"),
        statistical_scope="exploratory_existing_validation_and_test_reuse_no_new_independent_holdout",
        clinical_risk_metrics="not_evaluated", selected_operational_alarm_policy=None)


def main_score(metrics):
    part = metrics[metrics.type.isin(TYPES) & metrics.policy.str.startswith("alarm_")]
    return float(part.recall.mean())


def validation_stage(source, output, originals, ev):
    model_dir, cache = output / "models", output / "cache"
    model_dir.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    validation, train = originals["validation"], originals["train"]
    rankings, all_metrics, seed_metrics, histories = [], [], [], []
    for feature_set in FEATURE_SETS:
        processor = Features(feature_set).fit(train)
        write_json(output / "features" / f"{feature_set}.json", dict(names=processor.names, removed=processor.removed,
                   count=len(processor.names), low_cut=processor.low_cut, high_cut=processor.high_cut,
                   median=processor.median.tolist(), center=processor.center.tolist(), scale=processor.scale.tolist()))
    for number, config in enumerate(configurations(), 1):
        identifier = config["id"]
        path = model_dir / f"{identifier}.joblib"
        score_path = cache / f"{identifier}.npz"
        seeds = SEEDS if config["family"] in {"iforest", "masked_mlp"} else [7]
        started = time.monotonic()
        if path.exists() and score_path.exists():
            bundle = joblib.load(path)
            z = np.load(score_path)
            scores, original_scores = z["scores"].astype(float), z["original_scores"].astype(float)
            seed_scores, seed_original = z["seed_scores"].astype(float), z["seed_original"].astype(float)
            fitting_seconds = bundle["fit_seconds"]
            print(f"resume {number}/{len(configurations())} {identifier}", flush=True)
        else:
            models, seed_scores, seed_original = [], [], []
            for seed in seeds:
                if config["family"] == "masked_mlp":
                    network_path = model_dir / f"network_{config['features']}_seed{seed}.joblib"
                    if network_path.exists():
                        model = joblib.load(network_path)
                    else:
                        model = MaskedModel(config["personal"], seed).fit(train, validation)
                        joblib.dump(model, network_path, compress=3)
                    scorer = lambda b: model.score(b, config["aggregation"])
                else:
                    model = TabularModel(config["family"], config["features"], config["parameter"], seed).fit(train)
                    scorer = model.score
                seed_scores.append(np.asarray(scorer(ev), dtype=float))
                seed_original.append(np.asarray(scorer(validation), dtype=float))
                models.append(model)
            scores, original_scores = np.mean(seed_scores, axis=0), np.mean(seed_original, axis=0)
            fitting_seconds = time.monotonic() - started
            bundle = dict(config=config, models=models, family=config["family"],
                          aggregation=config.get("aggregation"), fit_seconds=fitting_seconds)
            joblib.dump(bundle, path, compress=3)
            np.savez_compressed(score_path, scores=scores, original_scores=original_scores,
                                seed_scores=np.asarray(seed_scores), seed_original=np.asarray(seed_original))
        if not (np.isfinite(scores).all() and np.isfinite(original_scores).all()):
            raise AssertionError("non-finite validation scores")
        cutoffs = policies(ev["meta"], ev["y"], scores, original_scores)
        metrics = evaluation(ev["meta"], ev["y"], scores, cutoffs)
        metrics["configuration"], metrics["family"], metrics["features"] = identifier, config["family"], config["features"]
        metrics["original_alarm_rate"] = metrics.policy.map({k: float(np.mean(original_scores >= t)) for k, t in cutoffs.items()})
        for budget in BUDGETS:
            p = f"alarm_{int(100 * budget):02d}"
            assert np.mean(original_scores >= cutoffs[p]) <= budget + 1e-12
            assert (metrics.loc[(metrics.policy == p) & metrics.type.isin(TYPES), "background_alarm_rate"] <= budget + 1e-12).all()
        all_metrics.append(metrics)
        for seed, single, original in zip(seeds, seed_scores, seed_original):
            sm = evaluation(ev["meta"], ev["y"], single, policies(ev["meta"], ev["y"], single, original))
            sm["configuration"], sm["seed"] = identifier, seed
            seed_metrics.append(sm)
        n_features = len(bundle["models"][0].processor.names) if config["family"] != "masked_mlp" else None
        rank = dict(configuration=identifier, family=config["family"], features=config["features"],
                    feature_count=n_features, mean_macro_recall=main_score(metrics),
                    macro_auroc=float(metrics[metrics.type.isin(TYPES)].auroc.mean()),
                    macro_ap=float(metrics[metrics.type.isin(TYPES)].average_precision.mean()),
                    fit_seconds=fitting_seconds, thresholds=cutoffs)
        rankings.append(rank)
        if config["family"] == "masked_mlp":
            for seed, model in zip(seeds, bundle["models"]):
                for row in model.history:
                    histories.append(dict(configuration=identifier, seed=seed, **row))
        pd.concat(all_metrics, ignore_index=True).to_csv(output / "validation_metrics.csv", index=False)
        pd.concat(seed_metrics, ignore_index=True).to_csv(output / "seed_validation_metrics.csv", index=False)
        write_json(output / "run_status.json", dict(stage="validation", completed=number, total=len(configurations()), latest=identifier))
        print(f"validation {number}/{len(configurations())} {identifier}: mean_recall={rank['mean_macro_recall']:.4f}, seconds={fitting_seconds:.1f}", flush=True)
    ordered = sorted(rankings, key=lambda x: (-x["mean_macro_recall"], -x["macro_auroc"], x["configuration"]))
    champions = {}
    ablations = {}
    for row in ordered:
        champions.setdefault(row["family"], row)
        ablations.setdefault(f"{row['family']}/{row['features']}", row)
    pd.DataFrame([{k: v for k, v in row.items() if k != "thresholds"} for row in ordered]).to_csv(output / "validation_ranking.csv", index=False)
    if histories:
        pd.DataFrame(histories).to_csv(output / "training_history.csv", index=False)
    freeze = dict(selected=ordered[0], family_champions=champions, feature_champions=ablations,
                  ranking=ordered, test_used_for_selection=False,
                  protocol_sha256=sha(output / "protocol.json"), operating_policy=None)
    write_json(output / "selection_frozen.json", freeze)
    return freeze


def paired_bootstrap(ev, predictions, freeze, repetitions=1000):
    selected = freeze["selected"]["configuration"]
    primary = ev["meta"].evaluation_role.eq("primary").to_numpy()
    positive = primary & (ev["y"] == 1)
    group_values = ev["meta"].split_group_id.to_numpy()
    groups = np.unique(group_values[primary])
    group_index = {g: i for i, g in enumerate(groups)}
    count = np.zeros((len(groups), 2))
    hits = {name: np.zeros((len(groups), 2, 4)) for name in predictions}
    thresholds = {r["configuration"]: r["thresholds"] for r in freeze["family_champions"].values()}
    for row in np.flatnonzero(positive):
        gi = group_index[group_values[row]]
        ti = TYPES.index(ev["meta"].paired_transformation_type.iloc[row])
        count[gi, ti] += 1
        for name, scores in predictions.items():
            for bi, budget in enumerate(BUDGETS):
                hits[name][gi, ti, bi] += scores[row] >= thresholds[name][f"alarm_{int(budget * 100):02d}"]
    rng = np.random.default_rng(20261117)
    draws = rng.integers(0, len(groups), (repetitions, len(groups)))
    denominator = count[draws].sum(1)
    metrics = {name: (h[draws].sum(1) / denominator[:, :, None]).mean((1, 2)) for name, h in hits.items()}
    rows = []
    for name in hits:
        if name == selected:
            continue
        difference = metrics[selected] - metrics[name]
        point = float((hits[selected].sum(0) / count.sum(0)[:, None]).mean() -
                      (hits[name].sum(0) / count.sum(0)[:, None]).mean())
        lo, hi = np.quantile(difference, [.025, .975])
        rows.append(dict(selected=selected, comparator=name, statistic="mean_macro_recall_across_four_alarm_policies",
                         difference=point, ci95_low=float(lo), ci95_high=float(hi), groups=len(groups), bootstrap_repetitions=repetitions))
    return pd.DataFrame(rows)


def missingness_check(ev, bundle, thresholds):
    output = []
    pairs = list(ev["meta"].groupby("pair_id", sort=False).indices.values())
    for rate in [0, .05, .10, .20]:
        changed = {**ev, "mask": ev["mask"].copy()}
        rng = np.random.default_rng(20261118)
        for indices in pairs:
            hidden = rng.random(30) < rate
            changed["mask"][indices] &= ~hidden
        good = quality_gate(changed["motion"], changed["mask"])
        primary = ev["meta"].evaluation_role.eq("primary").to_numpy()
        keep = np.flatnonzero(good)
        if len(keep):
            filtered = subset(changed, keep)
            scores = score_bundle(bundle, filtered)
            frame = evaluation(filtered["meta"], filtered["y"], scores, thresholds)
            frame = frame[frame.type == "primary"].copy()
            frame["additional_missing_probability"] = rate
            frame["scoreable_fraction"] = float(good[primary].mean())
            frame["scoreable_primary_samples"] = int((good & primary).sum())
            for _, row in frame.iterrows():
                row = row.to_dict()
                row["detected_fraction_of_all_primary_positives"] = row["tp"] / int((primary & (ev["y"] == 1)).sum())
                output.append(row)
    return pd.DataFrame(output)


def auxiliary_check(original, bundle, thresholds):
    records = []
    logs = []
    rng = np.random.default_rng(20261119)
    for typ in ["activity_drop", "constant_segment"]:
        chosen, changed = [], []
        no_run, unchanged = 0, 0
        for i, (x, mask) in enumerate(zip(original["motion"], original["mask"])):
            starts = [s for s in range(21) if mask[s:s + 10].all()]
            if not starts:
                no_run += 1
                continue
            start = int(rng.choice(starts))
            altered = x.copy()
            if typ == "activity_drop":
                altered[start:start + 10] *= .1
            else:
                altered[start:start + 10] = np.median(x[start:start + 10])
            if np.nanmax(np.abs(altered - x)) <= 1e-7:
                unchanged += 1
                continue
            chosen.append(i)
            changed.append(altered)
        b = subset(original, np.asarray(chosen))
        scores0 = score_bundle(bundle, b)
        scores1 = score_bundle(bundle, {**b, "motion": np.asarray(changed)})
        from core import measure
        for policy, threshold in thresholds.items():
            metric = measure(np.r_[np.zeros(len(b["mask"])), np.ones(len(b["mask"]))], np.r_[scores0, scores1], threshold)
            records.append(dict(type=typ, policy=policy, pairs=len(chosen), **metric))
        logs.append(dict(type=typ, attempted=len(original["motion"]), generated=len(chosen), no_valid_run=no_run, unchanged=unchanged))
    return pd.DataFrame(records), pd.DataFrame(logs)


def test_stage(source, output, originals, ev, freeze):
    if sha(output / "protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("protocol changed after validation selection")
    rows, original_rows, prediction_cache = [], [], {}
    champion_ids = {r["configuration"] for r in freeze["family_champions"].values()}
    for rank in freeze["ranking"]:
        identifier = rank["configuration"]
        bundle = joblib.load(output / "models" / f"{identifier}.joblib")
        started = time.monotonic()
        scores = score_bundle(bundle, ev)
        elapsed = time.monotonic() - started
        original_scores = score_bundle(bundle, originals["test"])
        np.savez_compressed(output / "cache" / f"test_{identifier}.npz", scores=scores, original_scores=original_scores)
        metrics = evaluation(ev["meta"], ev["y"], scores, rank["thresholds"])
        metrics["configuration"], metrics["family"], metrics["features"] = identifier, rank["family"], rank["features"]
        metrics["original_alarm_rate"] = metrics.policy.map({k: float(np.mean(original_scores >= t)) for k, t in rank["thresholds"].items()})
        metrics["score_ms_per_window"] = elapsed / len(scores) * 1000
        rows.append(metrics)
        if identifier in champion_ids:
            prediction_cache[identifier] = scores
            for policy, threshold in rank["thresholds"].items():
                original_rows.append(dict(configuration=identifier, policy=policy, windows=len(original_scores),
                                          alarms=int(np.sum(original_scores >= threshold)), alarm_rate=float(np.mean(original_scores >= threshold))))
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(output / "test_metrics.csv", index=False)
    pd.DataFrame(original_rows).to_csv(output / "test_original_alarm_rates.csv", index=False)
    paired_bootstrap(ev, prediction_cache, freeze).to_csv(output / "paired_bootstrap.csv", index=False)
    selected = freeze["selected"]
    bundle = joblib.load(output / "models" / f"{selected['configuration']}.joblib")
    bundle["thresholds"] = selected["thresholds"]
    bundle["selection_protocol_sha256"] = freeze["protocol_sha256"]
    bundle["operating_policy"] = None
    joblib.dump(bundle, output / "selected_model.joblib", compress=3)
    missingness_check(ev, bundle, selected["thresholds"]).to_csv(output / "missingness_metrics.csv", index=False)
    aux, log = auxiliary_check(originals["test"], bundle, selected["thresholds"])
    aux.to_csv(output / "auxiliary_metrics.csv", index=False)
    log.to_csv(output / "auxiliary_generation.csv", index=False)
    scores = prediction_cache[selected["configuration"]]
    details = []
    for field in ["planned_magnitude", "planned_length", "paired_transformation_type"]:
        meta = ev["meta"]
        positive = (ev["y"] == 1) & meta.evaluation_role.eq("primary").to_numpy()
        for value in meta.loc[positive, field].dropna().unique():
            indices = positive & meta[field].eq(value).to_numpy()
            for policy, threshold in selected["thresholds"].items():
                details.append(dict(field=field, value=str(value), policy=policy, n=int(indices.sum()),
                                    detected=int(np.sum(scores[indices] >= threshold)), recall=float(np.mean(scores[indices] >= threshold))))
    pd.DataFrame(details).to_csv(output / "detection_by_condition.csv", index=False)
    ready = (ev["past"][:, 2] >= 24) & np.isfinite(ev["past"][:, :2]).all(1)
    strata = []
    for available in [False, True]:
        indices = np.flatnonzero(ready == available)
        if len(indices):
            m = evaluation(ev["meta"].iloc[indices].reset_index(drop=True), ev["y"][indices], scores[indices], selected["thresholds"])
            m["personal_history_available"] = available
            strata.append(m)
    pd.concat(strata, ignore_index=True).to_csv(output / "history_strata.csv", index=False)
    single = np.array([score_bundle(bundle, subset(ev, np.array([i])))[0] for i in range(min(12, len(scores)))])
    assert np.allclose(scores[:len(single)], single, atol=1e-7, rtol=1e-6), "batch-dependent inference"
    reloaded = joblib.load(output / "selected_model.joblib")
    assert np.allclose(scores, score_bundle(reloaded, ev), atol=1e-7, rtol=1e-6)
    write_json(output / "inference_checks.json", dict(save_reload_match=True, single_batch_match=True,
               patients_not_used_as_features=True, risk_classification_evaluated=False,
               original_inputs_unchanged=source.manifest() == json.loads((output / "protocol.json").read_text())["inputs"]))
    write_json(output / "run_status.json", dict(stage="completed", selected=selected["configuration"], clinical_evaluation=False))
    print(f"completed: {selected['configuration']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=["validation", "test", "all"], default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Dataset(args.repository.resolve())
    registered = protocol(source)
    path = output / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        # A documentation-only commit may change HEAD without changing any experiment inputs.
        registered["source_commit"] = previous["source_commit"]
        if previous != registered:
            raise ValueError("protocol/input/code mismatch: choose a new output directory")
    else:
        write_json(path, registered)
    write_json(output / "environment.json", dict(python=platform.python_version(), platform=platform.platform(),
               numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, torch=torch.__version__))
    originals = {s: source.original(s) for s in ["train", "validation", "test"]}
    ev = {s: source.evaluation(s) for s in ["validation", "test"]}
    checks, summary = audit_data(source, originals, ev)
    checks.to_csv(output / "data_checks.csv", index=False)
    summary.to_csv(output / "data_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    if args.stage in {"validation", "all"}:
        freeze = validation_stage(source, output, originals, ev["validation"])
    else:
        freeze = json.loads((output / "selection_frozen.json").read_text())
    if args.stage in {"test", "all"}:
        test_stage(source, output, originals, ev["test"], freeze)


if __name__ == "__main__":
    main()
