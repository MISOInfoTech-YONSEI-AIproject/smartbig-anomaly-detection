import argparse
import copy
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from data import Sources, subset
from features import quality_gate
from metrics import measure


def bootstrap(meta, y, scores, threshold, n_boot=1000):
    rng = np.random.default_rng(20261114)
    ids = meta.split_group_id.to_numpy()
    patients = np.unique(ids)
    groups = {p:np.flatnonzero(ids == p) for p in patients}
    results = []
    for _ in range(n_boot):
        take = np.concatenate([groups[p] for p in rng.choice(patients, len(patients), replace=True)])
        m = measure(y[take], scores[take], threshold)
        results.append([m[k] for k in ["precision", "recall", "f1", "auroc", "background_alarm_rate"]])
    values = np.asarray(results)
    return [{"metric": metric, "lower_95":float(np.quantile(values[:,i],.025)),
             "upper_95":float(np.quantile(values[:,i],.975)), "resampling_unit":"patient_device_group", "iterations":n_boot}
            for i,metric in enumerate(["precision", "recall", "f1", "auroc", "background_alarm_rate"])]


def run(repository, out):
    source = Sources(repository)
    frozen = json.loads((out / "selection_frozen.json").read_text())
    ev, original = source.evaluation("test"), source.original("test")
    mapping = source.df[["patient_id", "split_group_id"]].drop_duplicates().set_index("patient_id").split_group_id
    ev["meta"]["split_group_id"] = ev["meta"].patient_id.map(mapping)
    chosen = frozen["chosen"]
    models = [joblib.load(out / "models" / f"{chosen['configuration']}_seed{s}.joblib") for s in chosen["seeds"]]
    primary = ev["meta"].evaluation_role.eq("primary").to_numpy()
    score = np.load(out / "test_scores" / f"{chosen['configuration']}.npz")["scores"]
    ci = bootstrap(ev["meta"][primary], ev["y"][primary], score[primary], chosen["thresholds"]["background_05"])
    pd.DataFrame(ci).to_csv(out / "selected_model_confidence.csv", index=False)
    rng_comparison = np.random.default_rng(119)
    ids = ev["meta"].loc[primary, "split_group_id"].to_numpy()
    groups = {g:np.flatnonzero(ids == g) for g in np.unique(ids)}
    comparisons = []
    for other in frozen["family_winners"]:
        if other["model"] not in {"lof", "iforest"}:
            continue
        other_scores = np.load(out / "test_scores" / f"{other['configuration']}.npz")["scores"][primary]
        differences = []
        sy, ss = ev["y"][primary], score[primary]
        for _ in range(1000):
            idx = np.concatenate([groups[g] for g in rng_comparison.choice(list(groups),len(groups),replace=True)])
            a = measure(sy[idx], ss[idx], chosen["thresholds"]["background_05"])
            b = measure(sy[idx], other_scores[idx], other["thresholds"]["background_05"])
            differences.append([a["recall"]-b["recall"], a["auroc"]-b["auroc"]])
        delta = np.asarray(differences)
        for j, metric in enumerate(["recall", "auroc"]):
            comparisons.append(dict(comparison=f"{chosen['configuration']}_minus_{other['configuration']}", metric=metric,
                                    lower_95=float(np.quantile(delta[:,j],.025)),upper_95=float(np.quantile(delta[:,j],.975)),
                                    resampling_unit="patient_device_group",iterations=1000))
    pd.DataFrame(comparisons).to_csv(out / "paired_model_comparison.csv", index=False)
    rng = np.random.default_rng(414)
    missing_rows = []
    for rate in [0, .05, .10, .20]:
        noisy = copy.deepcopy(ev)
        # Pair members share dropout locations; score never sees injected labels.
        for _, idx in ev["meta"].groupby("pair_id", sort=False).indices.items():
            drop = rng.random(30) < rate
            noisy["mask"][idx] &= ~drop
        eligible = quality_gate(noisy["motion"], noisy["mask"])
        s = np.mean([m.score(noisy) for m in models], axis=0)
        subset_primary = primary & eligible
        labels = noisy["y"][subset_primary]
        m = measure(labels, s[subset_primary], chosen["thresholds"]["background_05"])
        m.update(additional_dropout=rate, retained_windows=int(subset_primary.sum()),
                 original_primary_windows=int(primary.sum()), coverage=float(subset_primary.sum()/primary.sum()),
                 withheld_windows=int(primary.sum()-subset_primary.sum()))
        missing_rows.append(m)
    pd.DataFrame(missing_rows).to_csv(out / "missingness_stress.csv", index=False)
    pattern_rows = []
    for name in ["low_motion_10", "constant_10"]:
        original_copy = copy.deepcopy(original)
        transformed = copy.deepcopy(original)
        valid_indices = []
        for i, x in enumerate(transformed["motion"]):
            starts = [a for a in range(21) if transformed["mask"][i,a:a+10].all()]
            if not starts:
                continue
            a = starts[rng.integers(len(starts))]
            before = x[a:a+10].copy()
            x[a:a+10] = before*.1 if name == "low_motion_10" else np.median(before)
            if np.any(np.abs(x[a:a+10]-before) > 1e-6):
                valid_indices.append(i)
        a, b = subset(original_copy, valid_indices), subset(transformed, valid_indices)
        sa, sb = [np.mean([m.score(batch) for m in models], axis=0) for batch in [a,b]]
        y, s = np.r_[np.zeros(len(sa)),np.ones(len(sb))], np.r_[sa,sb]
        result = measure(y,s,chosen["thresholds"]["background_05"])
        result.update(pattern=name, pairs=len(sa), evaluation="additional_controlled_test_no_clinical_labels")
        pattern_rows.append(result)
    pd.DataFrame(pattern_rows).to_csv(out / "additional_pattern_stress.csv", index=False)
    selected = pd.DataFrame(ev["meta"])
    selected["score"] = score
    selected["alarm"] = score >= chosen["thresholds"]["background_05"]
    selected["error"] = np.select([
        (ev["y"] == 1) & ~selected.alarm, (ev["y"] == 0) & selected.alarm],
        ["missed_injection", "alarm_on_unmodified"], default="correct_experimental_label")
    selected.to_csv(out / "selected_errors_private.csv", index=False)
    selected.groupby(["evaluation_role", "paired_transformation_type", "error"]).size().reset_index(name="windows").to_csv(
        out / "error_summary.csv", index=False)
    print(pd.DataFrame(missing_rows)[["additional_dropout", "coverage", "recall", "background_alarm_rate"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repository", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    run(a.repository, a.output)
