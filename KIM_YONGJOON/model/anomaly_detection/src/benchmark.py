import argparse
import json
import platform
import subprocess
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from data import Sources, subset, digest
from models import Detector
from metrics import evaluate, thresholds


def configurations():
    configs = [{"id": "rule_original", "model": "rule", "features": "legacy28", "param": 0}]
    for family, values in {"iforest": [128, 256], "lof": [20, 50], "knn": [10, 30],
                           "ocsvm": ["scale", .01], "pca": [.7, .9], "dif": [20, 50],
                           "masked_mlp": ["mean", "top20"], "masked_conv": ["mean", "top20"]}.items():
        for value in values:
            configs.append({"id": f"{family}_{value}", "model": family, "features": "temporal", "param": value})
    for feat in ["distribution", "quality", "context", "legacy28", "personal"]:
        configs.append({"id": f"iforest_{feat}", "model": "iforest", "features": feat, "param": 256})
    configs.append({"id": "knn_personal", "model": "knn", "features": "personal", "param": 10})
    return configs


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def stage_validation(source, out):
    train, original, ev = source.original("train"), source.original("validation"), source.evaluation("validation")
    for name, batch in [("train", train), ("validation", original)]:
        assert len(np.unique(batch["row_ids"])) == batch["row_ids"].size
        assert batch["motion"].shape == batch["mask"].shape
        assert np.isfinite(batch["motion"][batch["mask"]]).all()
    assert not set(train["meta"].patient_id) & set(original["meta"].patient_id)
    configs = configurations()
    protocol = {
        "created_on": "2026-11-14", "source_commit": subprocess.check_output(
            ["git", "-C", str(source.root), "rev-parse", "HEAD"], text=True).strip(),
        "fit": "unmodified_train_only_not_confirmed_normal",
        "evaluation": "existing_Juyeon_paired_controlled_transformations",
        "primary_types": ["isolated_spike", "level_shift"],
        "selection": ["maximum_macro_recall_at_validation_background_05", "maximum_macro_AUROC", "configuration_id"],
        "threshold": "validation_original_and_each_primary_background_alarm_rate_at_most_0.05",
        "secondary_threshold": "validation_minimum_max_background_alarm_rate_and_miss_rate",
        "seeds": [7, 17, 37], "ensemble": "mean_native_anomaly_score_across_seeds",
        "clinical_evaluation": False, "test_reuse": "existing_test_previously_reported_by_team_not_new_external_holdout",
        "time_unit": "30_one_minute_observations_end_of_window_score",
        "feature_fit": "train_only", "configurations": configs,
    }
    write_json(out / "protocol.json", protocol)
    write_json(out / "source_manifest.json", source.manifest())
    (out / "models").mkdir(exist_ok=True)
    (out / "validation_scores").mkdir(exist_ok=True)
    metrics, ranking, histories = [], [], []
    network_cache = {}
    for config in configs:
        name, family = config["id"], config["model"]
        seeds = [7, 17, 37] if family in {"iforest", "dif", "masked_mlp", "masked_conv"} else [7]
        vs, os, fitting_seconds = [], [], []
        for seed in seeds:
            start = time.perf_counter()
            cache_key = (family, seed)
            if family.startswith("masked") and cache_key in network_cache:
                detector = joblib.load(network_cache[cache_key])
                detector.config = dict(config)
            else:
                detector = Detector(config, seed).fit(train, original)
            fitting_seconds.append(time.perf_counter() - start)
            path = out / "models" / f"{name}_seed{seed}.joblib"
            joblib.dump(detector, path, compress=3)
            if family.startswith("masked"):
                network_cache.setdefault(cache_key, path)
            scores, original_scores = detector.score(ev), detector.score(original)
            assert np.isfinite(scores).all() and np.isfinite(original_scores).all()
            vs.append(scores)
            os.append(original_scores)
            cutoffs = thresholds(ev["meta"], ev["y"], scores, original_scores)
            m = evaluate(ev["meta"], ev["y"], scores, cutoffs)
            m["configuration"], m["seed"], m["model"] = name, seed, family
            metrics.append(m)
            if detector.history:
                h = pd.DataFrame(detector.history)
                h["configuration"], h["seed"] = name, seed
                histories.append(h)
            print(f"fit {name} seed={seed} seconds={fitting_seconds[-1]:.1f}", flush=True)
        scores, original_scores = np.mean(vs, 0), np.mean(os, 0)
        cutoffs = thresholds(ev["meta"], ev["y"], scores, original_scores)
        m = evaluate(ev["meta"], ev["y"], scores, cutoffs)
        m["configuration"], m["seed"], m["model"] = name, "ensemble", family
        metrics.append(m)
        main = m[(m.policy == "background_05") & m.type.isin(protocol["primary_types"])]
        ranking.append(dict(configuration=name, model=family, features=config["features"],
                            macro_recall_05=float(main.recall.mean()), macro_auroc=float(main.auroc.mean()),
                            macro_ap=float(main.average_precision.mean()),
                            original_validation_alarm_rate=float(np.mean(original_scores >= cutoffs["background_05"])),
                            fit_seconds=float(sum(fitting_seconds)), seeds=seeds, thresholds=cutoffs))
        np.savez_compressed(out / "validation_scores" / f"{name}.npz", scores=scores,
                            original_scores=original_scores, per_seed=np.asarray(vs), seeds=seeds)
        pd.concat(metrics, ignore_index=True).to_csv(out / "validation_metrics.csv", index=False)
    rank = sorted(ranking, key=lambda r: (-r["macro_recall_05"], -r["macro_auroc"], r["configuration"]))
    winners = []
    for row in rank:
        if row["model"] not in {r["model"] for r in winners}:
            winners.append(row)
    freeze = {"chosen": rank[0], "best_ai": next(r for r in rank if r["model"] not in {"rule", "pca"}),
              "family_winners": winners, "ranking": rank,
              "protocol_sha256": digest(out / "protocol.json"),
              "selection_complete_before_test_scoring": True}
    write_json(out / "selection_frozen.json", freeze)
    pd.DataFrame([{k:v for k,v in r.items() if k not in {"seeds", "thresholds"}} for r in rank]).to_csv(out / "validation_ranking.csv", index=False)
    if histories:
        pd.concat(histories, ignore_index=True).to_csv(out / "training_history.csv", index=False)
    print("FROZEN", freeze["chosen"], flush=True)


def stage_test(source, out):
    frozen = json.loads((out / "selection_frozen.json").read_text())
    assert frozen["protocol_sha256"] == digest(out / "protocol.json")
    ev, original = source.evaluation("test"), source.original("test")
    (out / "test_scores").mkdir(exist_ok=True)
    metrics, stability = [], []
    for row in frozen["family_winners"]:
        name = row["configuration"]
        scores, original_scores = [], []
        for seed in row["seeds"]:
            detector = joblib.load(out / "models" / f"{name}_seed{seed}.joblib")
            start = time.perf_counter()
            s = detector.score(ev)
            elapsed = time.perf_counter() - start
            scores.append(s)
            original_scores.append(detector.score(original))
            small = subset(ev, np.arange(8))
            combined = detector.score(small)
            separate = np.concatenate([detector.score(subset(small, [i])) for i in range(8)])
            if not np.allclose(combined, separate, rtol=1e-5, atol=1e-6):
                raise AssertionError(f"batch-dependent scoring: {name}")
            stability.append({"configuration": name, "seed": seed, "batch_max_difference": float(np.abs(combined-separate).max()),
                              "milliseconds_per_window": elapsed/len(s)*1000})
        s, os = np.mean(scores, 0), np.mean(original_scores, 0)
        m = evaluate(ev["meta"], ev["y"], s, row["thresholds"])
        m["configuration"], m["model"] = name, row["model"]
        m["unmodified_test_alarm_rate"] = [float(np.mean(os >= threshold)) for threshold in m.threshold]
        metrics.append(m)
        np.savez_compressed(out / "test_scores" / f"{name}.npz", scores=s, original_scores=os,
                            per_seed=np.asarray(scores), seeds=row["seeds"])
        print("test", name, m[(m.type == "primary") & (m.policy == "background_05")].to_dict("records"), flush=True)
    pd.concat(metrics, ignore_index=True).to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(stability).to_csv(out / "inference_stability.csv", index=False)
    write_json(out / "test_receipt.json", {"selection_sha256": digest(out/"selection_frozen.json"),
                                         "test_tuning": False, "python": platform.python_version(),
                                         "platform": platform.platform()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=["validation", "test"], required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = Sources(args.repository)
    if args.stage == "validation":
        if (args.output / "selection_frozen.json").exists():
            raise FileExistsError("use a fresh output directory for a new experiment")
        stage_validation(source, args.output)
    else:
        stage_test(source, args.output)


if __name__ == "__main__":
    main()
