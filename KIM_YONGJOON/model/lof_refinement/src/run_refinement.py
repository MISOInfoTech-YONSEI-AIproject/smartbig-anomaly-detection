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

from refinement_core import (BASELINE, TYPES, BUDGETS, Detector, Fusion, HistoryDataset,
                             configurations, audit_data, evaluation, policies, ranking_value,
                             quality_gate, subset, sha, write_json)


def protocol(source):
    here = Path(__file__).parent
    prior = here.parents[1] / "feature_comparison/src/core.py"
    common = here.parents[1] / "anomaly_detection/src"
    code = [here / "refinement_core.py", Path(__file__), prior,
            *[common / f"{name}.py" for name in ["data", "features", "metrics"]]]
    return dict(version="20261118-1", source_commit=subprocess.check_output(
        ["git", "-C", str(source.root), "rev-parse", "HEAD"], text=True).strip(),
        code={str(p.relative_to(source.root)): sha(p) for p in code}, inputs=source.manifest(),
        configurations=configurations(), baseline=BASELINE,
        fusion_candidates=[dict(mode="max", weight=w) for w in [.5, 1., 2.]] + [dict(mode="mean", weight=1.)],
        selection="validation average recall over two primary types and four alarm budgets; then macro AUROC, smaller feature count, ID",
        expert_selection="acute: validation spike recall; sustained: validation level-shift recall; four alarm budgets averaged",
        fusion_calibration="median and IQR of log scores on unmodified validation, independently per expert; recalibrate combined-score thresholds",
        budgets=BUDGETS, calibration="conservative threshold on all unmodified validation and each primary paired-original subset",
        history="same patient and known device; previous actual 30 or 60 minutes excluding current window; minimum 24 valid past observations",
        robust_history="60 minute median and IQR/1.349; same minimum count, scale floor 25% of training global scale",
        original_training_confirmed_normal=False, current_window_end_scoring=True,
        clinical_metrics="not_evaluated", operational_policy=None,
        evaluation_scope="existing validation and test reused for further development; no new independent holdout",
        test_policy="freeze selected model and ablation candidates before test; no reselection from test",
        source_data_mutation=False)


def rank_row(identifier, model, metrics, thresholds, config, seconds):
    count = len(model.processor.names) if isinstance(model, Detector) else len(model.acute.processor.names) + len(model.sustained.processor.names)
    primary_types = metrics[metrics.type.isin(TYPES)]
    return dict(configuration=identifier, **config, feature_count=count,
                validation_score=ranking_value(metrics), spike_score=ranking_value(metrics, TYPES[0]),
                level_score=ranking_value(metrics, TYPES[1]), macro_auroc=float(primary_types.auroc.mean()),
                fit_seconds=seconds, thresholds=thresholds)


def order(rows, target="validation_score"):
    return sorted(rows, key=lambda r: (-r[target], -r["macro_auroc"], r["feature_count"], r["configuration"]))


def validation_stage(source, originals, ev, output):
    for name in ["models", "cache", "features"]:
        (output / name).mkdir(exist_ok=True)
    rows, frames = [], []
    for i, config in enumerate(configurations(), 1):
        name = config["id"]
        model_path, cache_path = output / "models" / f"{name}.joblib", output / "cache" / f"{name}.npz"
        started = time.monotonic()
        if model_path.exists() and cache_path.exists():
            model = joblib.load(model_path)
            z = np.load(cache_path)
            scores, original_scores = z["evaluation"], z["original"]
        else:
            model = Detector(config).fit(originals["train"])
            scores, original_scores = model.score(ev), model.score(originals["validation"])
            joblib.dump(model, model_path, compress=3)
            np.savez_compressed(cache_path, evaluation=scores, original=original_scores)
        thresholds = policies(ev["meta"], ev["y"], scores, original_scores)
        metrics = evaluation(ev["meta"], ev["y"], scores, thresholds)
        frames.append(metrics.assign(configuration=name))
        row = rank_row(name, model, metrics, thresholds, {k: v for k, v in config.items() if k != "id"}, time.monotonic() - started)
        rows.append(row)
        p = model.processor
        write_json(output / "features" / f"{config['group']}_{config['context']}.json",
                   dict(names=p.names, median=p.median.tolist(), center=p.center.tolist(), scale=p.scale.tolist(),
                        low_cut=p.low_cut, high_cut=p.high_cut, global_mean=p.global_mean, global_std=p.global_std,
                        robust_center=p.robust_center, robust_scale=p.robust_scale))
        pd.concat(frames, ignore_index=True).to_csv(output / "validation_metrics.csv", index=False)
        write_json(output / "run_status.json", dict(stage="validation", completed=i, total=100, latest=name))
        print(f"validation {i}/100 {name} score={row['validation_score']:.5f}", flush=True)
    acute = order([r for r in rows if r["group"] == "acute"], "spike_score")[0]
    sustained = order([r for r in rows if r["group"] == "sustained"], "level_score")[0]
    a = joblib.load(output / "models" / f"{acute['configuration']}.joblib")
    b = joblib.load(output / "models" / f"{sustained['configuration']}.joblib")
    az, bz = [np.load(output / "cache" / f"{r['configuration']}.npz") for r in [acute, sustained]]
    for mode, weight in [("max", .5), ("max", 1.), ("max", 2.), ("mean", 1.)]:
        name = f"fusion_{mode}_w{int(weight * 100):03d}"
        model = Fusion(a, b, mode, weight).fit_calibration([az["original"], bz["original"]])
        scores = model.combine([az["evaluation"], bz["evaluation"]])
        original_scores = model.combine([az["original"], bz["original"]])
        thresholds = policies(ev["meta"], ev["y"], scores, original_scores)
        metrics = evaluation(ev["meta"], ev["y"], scores, thresholds)
        frames.append(metrics.assign(configuration=name))
        config = dict(group="fusion", context="mixed", neighbors=None, metric="expert_specific", mode=mode,
                      weight=weight, acute=acute["configuration"], sustained=sustained["configuration"])
        rows.append(rank_row(name, model, metrics, thresholds, config, 0.))
        joblib.dump(model, output / "models" / f"{name}.joblib", compress=3)
        np.savez_compressed(output / "cache" / f"{name}.npz", evaluation=scores, original=original_scores)
        print(f"validation {len(rows)}/100 {name} score={rows[-1]['validation_score']:.5f}", flush=True)
    ranked = order(rows)
    champions = {}
    for row in ranked:
        champions.setdefault(row["group"], row)
    selected = ranked[0]
    baseline = next(r for r in rows if r["configuration"] == BASELINE)
    chosen = {r["configuration"] for r in [selected, baseline, *champions.values(), acute, sustained]}
    selected_contexts = {}
    for row in ranked:
        if row["group"] == "small":
            selected_contexts.setdefault(row["context"], row)
    chosen.update(r["configuration"] for r in selected_contexts.values())
    freeze = dict(selected=selected, baseline=baseline, experts=dict(acute=acute, sustained=sustained),
                  group_champions=champions, context_champions=selected_contexts,
                  test_candidates=[r for r in ranked if r["configuration"] in chosen],
                  protocol_sha256=sha(output / "protocol.json"), test_used_for_selection=False,
                  operational_policy=None, clinical_performance=False)
    pd.concat(frames, ignore_index=True).to_csv(output / "validation_metrics.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k != "thresholds"} for r in ranked]).to_csv(output / "validation_ranking.csv", index=False)
    write_json(output / "selection_frozen.json", freeze)
    write_json(output / "run_status.json", dict(stage="selection_frozen", selected=selected["configuration"]))
    return freeze


def bootstrap(ev, scores, freeze):
    selected, baseline = freeze["selected"], freeze["baseline"]
    meta, y = ev["meta"], ev["y"]
    primary = meta.evaluation_role.eq("primary").to_numpy()
    groups = np.unique(meta.loc[primary, "split_group_id"])
    counts, hits = np.zeros((len(groups), 2)), np.zeros((2, len(groups), 2, 4))
    for gi, g in enumerate(groups):
        for ti, typ in enumerate(TYPES):
            use = (meta.split_group_id.eq(g) & meta.paired_transformation_type.eq(typ)).to_numpy() & (y == 1)
            counts[gi, ti] = use.sum()
            for mi, row in enumerate([selected, baseline]):
                for bi, budget in enumerate(BUDGETS):
                    hits[mi, gi, ti, bi] = (scores[row["configuration"]][use] >= row["thresholds"][f"alarm_{int(budget*100):02d}"]).sum()
    draw = np.random.default_rng(20261118).integers(0, len(groups), (1000, len(groups)))
    den = counts[draw].sum(1)
    sampled = [(h[draw].sum(1) / den[:, :, None]).mean((1, 2)) for h in hits]
    point = [(h.sum(0) / counts.sum(0)[:, None]).mean() for h in hits]
    return dict(selected=selected["configuration"], baseline=BASELINE, difference=float(point[0]-point[1]),
                ci95=np.quantile(sampled[0]-sampled[1], [.025, .975]).tolist(), groups=len(groups), repeats=1000,
                statistic="mean recall over four budgets and two types", exploratory=True)


def missingness(ev, models, freeze):
    result = []
    for rate in [0., .05, .10, .20]:
        b = {**ev, "mask": ev["mask"].copy()}
        rng = np.random.default_rng(20261118)
        for idx in ev["meta"].groupby("pair_id", sort=False).indices.values():
            b["mask"][idx] &= ~(rng.random(30) < rate)
        good = quality_gate(b["motion"], b["mask"])
        primary = b["meta"].evaluation_role.eq("primary").to_numpy()
        keep = np.flatnonzero(good)
        valid = subset(b, keep)
        for name, model in models.items():
            row = next(r for r in freeze["test_candidates"] if r["configuration"] == name)
            metrics = evaluation(valid["meta"], valid["y"], model.score(valid), row["thresholds"])
            metrics = metrics[metrics.type == "primary"].copy()
            metrics["configuration"], metrics["additional_missing_probability"] = name, rate
            metrics["scoreable_fraction"] = good[primary].mean()
            metrics["detected_fraction_of_all_positives"] = metrics.tp / ((ev["y"] == 1) & primary).sum()
            result.append(metrics)
    return pd.concat(result, ignore_index=True)


def test_stage(source, originals, ev, output, freeze):
    if sha(output / "protocol.json") != freeze["protocol_sha256"]:
        raise ValueError("protocol changed after selection")
    frames, original_rows, scores, model_cache = [], [], {}, {}
    for row in freeze["test_candidates"]:
        name = row["configuration"]
        model = joblib.load(output / "models" / f"{name}.joblib")
        s, original = model.score(ev), model.score(originals["test"])
        metrics = evaluation(ev["meta"], ev["y"], s, row["thresholds"])
        frames.append(metrics.assign(configuration=name))
        for policy, cut in row["thresholds"].items():
            original_rows.append(dict(configuration=name, policy=policy, windows=len(original),
                                      alerts=int((original >= cut).sum()), alert_rate=float((original >= cut).mean())))
        np.savez_compressed(output / "cache" / f"test_{name}.npz", evaluation=s, original=original)
        scores[name] = s
        if name in {freeze["selected"]["configuration"], BASELINE}:
            model_cache[name] = model
        print(f"test {name}", flush=True)
    pd.concat(frames, ignore_index=True).to_csv(output / "test_metrics.csv", index=False)
    pd.DataFrame(original_rows).to_csv(output / "test_original_alerts.csv", index=False)
    write_json(output / "paired_bootstrap.json", bootstrap(ev, scores, freeze))
    missingness(ev, model_cache, freeze).to_csv(output / "missingness_metrics.csv", index=False)
    chosen = freeze["selected"]
    bundle = dict(model=model_cache[chosen["configuration"]], thresholds=chosen["thresholds"],
                  configuration=chosen, protocol_sha256=freeze["protocol_sha256"], score_at_window_end=True)
    joblib.dump(bundle, output / "selected_model.joblib", compress=3)
    loaded = joblib.load(output / "selected_model.joblib")
    assert np.allclose(loaded["model"].score(ev), scores[chosen["configuration"]], atol=1e-10)
    first = np.array([loaded["model"].score(subset(ev, np.array([i])))[0] for i in range(16)])
    assert np.allclose(first, scores[chosen["configuration"]][:16], atol=1e-10)
    assert source.manifest() == json.loads((output / "protocol.json").read_text())["inputs"]
    write_json(output / "inference_checks.json", dict(reload_match=True, single_batch_match=True, inputs_unchanged=True))
    write_json(output / "run_status.json", dict(stage="completed", selected=chosen["configuration"], clinical_evaluation=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["validation", "test", "all"], default="all")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = HistoryDataset(args.repository.resolve())
    registered = protocol(source)
    path = output / "protocol.json"
    if path.exists():
        old = json.loads(path.read_text())
        registered["source_commit"] = old["source_commit"]
        if old != registered:
            raise ValueError("changed code or inputs; use a new output directory")
    else:
        write_json(path, registered)
    write_json(output / "environment.json", dict(python=platform.python_version(), numpy=np.__version__,
               pandas=pd.__version__, sklearn=sklearn.__version__, platform=platform.platform()))
    originals = {s: source.original(s) for s in ["train", "validation", "test"]}
    ev = {s: source.evaluation(s) for s in ["validation", "test"]}
    checks, summary = audit_data(source, originals, ev)
    for split in ev:
        for idx in ev[split]["meta"].groupby("pair_id", sort=False).indices.values():
            for key in ["past30", "past60_robust"]:
                assert np.allclose(ev[split][key][idx[0]], ev[split][key][idx[1]], equal_nan=True)
    history_rows = []
    for split, b in originals.items():
        for key in ["past", "past30", "past60_robust"]:
            h = b[key]
            history_rows.append(dict(split=split, history=key, windows=len(h),
                                     available=int(((h[:, 2] >= 24) & np.isfinite(h[:, :2]).all(1)).sum())))
    pd.DataFrame(history_rows).to_csv(output / "history_coverage.csv", index=False)
    checks.to_csv(output / "data_checks.csv", index=False)
    summary.to_csv(output / "data_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    freeze = validation_stage(source, originals, ev["validation"], output) if args.stage in {"validation", "all"} else json.loads((output / "selection_frozen.json").read_text())
    if args.stage in {"test", "all"}:
        test_stage(source, originals, ev["test"], output, freeze)


if __name__ == "__main__":
    main()
