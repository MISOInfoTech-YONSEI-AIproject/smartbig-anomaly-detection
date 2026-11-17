import copy
import hashlib
import json
import random
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from torch import nn

BASE = Path(__file__).resolve().parents[2] / "anomaly_detection/src"
sys.path.append(str(BASE))
from data import Sources, subset
from features import FeatureProcessor, longest_run, motion_features, quality_gate
from metrics import conservative_threshold, measure

FEATURE_SETS = ["base", "personal", "trend", "persistence", "combined", "compact"]
BUDGETS = [.01, .05, .10, .20]
SEEDS = [7, 17, 37]
TYPES = ["isolated_spike", "level_shift"]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Dataset(Sources):
    def __init__(self, repository):
        super().__init__(repository)
        ordered = self.df.sort_values(["patient_id", "device_id", "timestamp"]).copy()
        if ordered.duplicated(["patient_id", "timestamp"]).any():
            raise ValueError("patient timestamp must be unique")
        for name in ["mean", "std", "count"]:
            ordered[f"past_{name}"] = np.nan
        for _, group in ordered.groupby(["patient_id", "device_id"], dropna=True, sort=False):
            series = pd.Series(group.motion_index.where(group.motion_index_mask.eq(1)).to_numpy(),
                               index=pd.DatetimeIndex(group.timestamp))
            rolling = series.rolling("60min", closed="left", min_periods=1)
            for name in ["mean", "std", "count"]:
                ordered.loc[group.index, f"past_{name}"] = getattr(rolling, name)().to_numpy()
        self.history = ordered.set_index("row_id")[["past_mean", "past_std", "past_count"]]

    def augment(self, batch, row_ids):
        batch = super().augment(batch, row_ids)
        rows = self.rows(row_ids)
        n, length = row_ids.shape
        times = pd.DatetimeIndex(rows.timestamp).asi8.reshape(n, length)
        if not np.all(np.diff(times, axis=1) == 60 * 10**9):
            raise ValueError("window timestamps must be consecutive minutes")
        if not np.all(rows.patient_id.to_numpy().reshape(n, length) == batch["meta"].patient_id.to_numpy()[:, None]):
            raise ValueError("patient mismatch")
        batch["meta"] = batch["meta"].copy()
        batch["meta"]["split_group_id"] = rows.split_group_id.to_numpy().reshape(n, length)[:, 0]
        batch["meta"]["device_id"] = rows.device_id.to_numpy().reshape(n, length)[:, 0]
        batch["past"] = self.history.loc[row_ids[:, 0]].to_numpy(float)
        return batch


def audit_data(source, originals, evaluations):
    checks, summary = [], []

    def check(name, value):
        checks.append({"check": name, "passed": bool(value)})
        if not value:
            raise AssertionError(name)

    for split, batch in originals.items():
        m = batch["mask"] & np.isfinite(batch["motion"])
        check(f"{split}_quality", quality_gate(batch["motion"], m).all())
        check(f"{split}_no_repeated_rows", np.unique(batch["row_ids"]).size == batch["row_ids"].size)
        check(f"{split}_range", ((batch["motion"][m] >= 0) & (batch["motion"][m] <= 1)).all())
        for field in ["patient_id", "split_group_id"]:
            check(f"{split}_{field}_present", batch["meta"][field].notna().all())
        ready = (batch["past"][:, 2] >= 24) & np.isfinite(batch["past"][:, :2]).all(1)
        summary.append(dict(split=split, windows=len(m), patients=batch["meta"].patient_id.nunique(),
                            groups=batch["meta"].split_group_id.nunique(), baseline_available=int(ready.sum()),
                            observed_fraction=float(m.mean()),
                            start_device_unknown=int(batch["meta"].device_id.isna().sum())))
    splits = list(originals)
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            for field in ["patient_id", "device_id", "split_group_id"]:
                left = set(source.df.loc[source.df.split.eq(a), field].dropna())
                right = set(source.df.loc[source.df.split.eq(b), field].dropna())
                check(f"{a}_{b}_{field}_disjoint", not left & right)
            check(f"{a}_{b}_rows_disjoint", not set(originals[a]["row_ids"].ravel()) & set(originals[b]["row_ids"].ravel()))
    for split, batch in evaluations.items():
        check(f"{split}_evaluation_quality", quality_gate(batch["motion"], batch["mask"]).all())
        check(f"{split}_evaluation_subset", set(batch["meta"].window_id) <= set(originals[split]["meta"].window_id))
        for _, indices in batch["meta"].groupby("pair_id", sort=False).indices.items():
            a, b = sorted(indices, key=lambda j: batch["y"][j])
            check_name = f"{split}_pair_invariants"
            if not (np.array_equal(batch["row_ids"][a], batch["row_ids"][b]) and
                    np.array_equal(batch["mask"][a], batch["mask"][b]) and
                    np.allclose(batch["past"][a], batch["past"][b], equal_nan=True)):
                raise AssertionError(check_name)
            raw = source.rows(batch["row_ids"][[a]]).motion_index.to_numpy(float)
            check_mask = batch["mask"][a]
            if not np.allclose(batch["motion"][a][check_mask], raw[check_mask], atol=5e-8, rtol=0):
                raise AssertionError("paired original differs from integrated source")
            if not np.any(np.abs(batch["motion"][a][check_mask] - batch["motion"][b][check_mask]) > 1e-7):
                raise AssertionError("unchanged synthetic sample")
        check(f"{split}_pair_invariants", True)
    return pd.DataFrame(checks), pd.DataFrame(summary)


class Features(FeatureProcessor):
    def __init__(self, feature_set="base"):
        super().__init__("temporal")
        self.feature_set = feature_set

    def fit(self, batch):
        valid = batch["mask"] & np.isfinite(batch["motion"])
        self.low_cut = float(np.quantile(batch["motion"][valid], .25))
        self.selected = None
        super().fit(batch)
        full = self.frame(batch)
        self.all_names = full.columns.tolist()
        if self.feature_set == "compact":
            filled = full.fillna(full.median()).fillna(0)
            correlation = filled.corr().abs()
            selected = []
            self.removed = []
            for name in full:
                if filled[name].std() <= 1e-9:
                    self.removed.append({"feature": name, "reason": "constant", "related": ""})
                elif any(correlation.loc[name, prior] > .95 for prior in selected):
                    prior = next(p for p in selected if correlation.loc[name, p] > .95)
                    self.removed.append({"feature": name, "reason": "train_abs_correlation_gt_0.95", "related": prior})
                else:
                    selected.append(name)
            self.selected = selected
            super().fit(batch)
        else:
            self.removed = []
        return self

    def frame(self, batch):
        f = motion_features(batch["motion"], batch["mask"], self.high_cut)
        x = np.where(batch["mask"] & np.isfinite(batch["motion"]), batch["motion"], np.nan)
        valid = np.isfinite(x)
        if self.feature_set != "base":
            past = batch["past"]
            ready = (past[:, 2] >= 24) & np.isfinite(past[:, :2]).all(1)
            mean = np.where(ready, past[:, 0], self.global_mean)
            std = np.where(ready, np.maximum(past[:, 1], self.global_std * .25), self.global_std)
            std = np.maximum(std, 1e-6)
            f["mean_relative_to_past"] = (f.motion_mean - mean) / std
            f["q90_relative_to_past"] = (f.motion_q90 - mean) / std
            f["max_relative_to_past"] = (f.motion_max - mean) / std
            f["std_relative_to_past"] = f.motion_std / std
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if self.feature_set in {"trend", "combined", "compact"}:
                times = np.where(valid, np.arange(30)[None, :], np.nan)
                centered_t = times - np.nanmean(times, axis=1, keepdims=True)
                centered_x = x - np.nanmean(x, axis=1, keepdims=True)
                denom = np.nansum(centered_t**2, axis=1)
                f["linear_change"] = np.divide(np.nansum(centered_t * centered_x, axis=1), denom,
                                                out=np.zeros(len(x)), where=denom > 0) * 29
                delta = np.diff(x, axis=1)
                f["curvature_abs_mean"] = np.nanmean(np.abs(np.diff(delta, axis=1)), axis=1)
                turns_valid = np.isfinite(delta[:, :-1]) & np.isfinite(delta[:, 1:])
                f["turn_fraction"] = ((delta[:, :-1] * delta[:, 1:] < 0) & turns_valid).sum(1) / np.maximum(turns_valid.sum(1), 1)
                deviations = []
                for position in range(30):
                    neighbors = [j for j in range(max(0, position - 2), min(30, position + 3)) if j != position]
                    neighbor_values = x[:, neighbors]
                    enough = np.isfinite(neighbor_values).sum(1) >= 2
                    deviations.append(np.where(enough, np.abs(x[:, position] - np.nanmedian(neighbor_values, axis=1)), np.nan))
                f["local_deviation_max"] = np.nanmax(deviations, axis=0)
            if self.feature_set in {"persistence", "combined", "compact"}:
                low = valid & (x <= self.low_cut)
                f["low_fraction"] = low.sum(1) / np.maximum(valid.sum(1), 1)
                f["low_run_fraction"] = longest_run(low) / 30
                f["high_run_fraction"] = longest_run(valid & (x > self.high_cut)) / 30
                delta = np.diff(x, axis=1)
                f["flat_run_fraction"] = longest_run(np.isfinite(delta) & (delta == 0)) / 29
        if getattr(self, "selected", None) is not None:
            f = f[self.selected]
        return f


class Reconstructor(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.context = context
        self.layers = nn.Sequential(nn.Linear(60 + (3 if context else 0), 64), nn.GELU(),
                                    nn.Linear(64, 16), nn.GELU(), nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 30))

    def forward(self, x, observed, context):
        inputs = torch.cat([torch.where(observed, x, 0), observed.float()], dim=1)
        if self.context:
            inputs = torch.cat([inputs, context], dim=1)
        return self.layers(inputs)


class MaskedModel:
    def __init__(self, personal=False, seed=7):
        self.personal, self.seed = personal, seed

    def tensors(self, batch):
        mask = batch["mask"] & np.isfinite(batch["motion"])
        x = np.where(mask, (batch["motion"] - self.mean) / self.std, 0)
        past = batch["past"]
        ready = (past[:, 2] >= 24) & np.isfinite(past[:, :2]).all(1)
        context = np.column_stack([np.where(ready, (past[:, 0] - self.mean) / self.std, 0),
                                   np.where(ready, np.maximum(past[:, 1], self.std * .25) / self.std, 1), ready.astype(float)])
        return torch.tensor(x, dtype=torch.float32), torch.tensor(mask), torch.tensor(context, dtype=torch.float32)

    def predict_hidden(self, x, mask, context):
        self.model.eval()
        result = torch.zeros_like(x)
        with torch.no_grad():
            for start in range(0, 30, 6):
                hide = torch.zeros_like(mask)
                hide[:, start:start + 6] = mask[:, start:start + 6]
                prediction = self.model(x, mask & ~hide, context)
                result = torch.where(hide, prediction, result)
        return result

    def fit(self, train, validation):
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        values = train["motion"][train["mask"] & np.isfinite(train["motion"])]
        self.mean, self.std = float(values.mean()), max(float(values.std()), 1e-6)
        x, m, context = self.tensors(train)
        vx, vm, vc = self.tensors(validation)
        self.model = Reconstructor(self.personal)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001, weight_decay=1e-4)
        best, wait = float("inf"), 0
        state = copy.deepcopy(self.model.state_dict())
        self.history = []
        for epoch in range(1, 51):
            self.model.train()
            total, count = 0., 0
            for indices in torch.randperm(len(x)).split(128):
                xb, mb, cb = x[indices], m[indices], context[indices]
                hidden = (torch.rand_like(xb) < .2) & mb
                block_rows = torch.rand(len(indices)) < .5
                starts = torch.randint(0, 25, (len(indices), 1))
                positions = torch.arange(30)[None, :]
                block = (positions >= starts) & (positions < starts + 6) & mb
                hidden = torch.where(block_rows[:, None], block, hidden)
                pred = self.model(xb, mb & ~hidden, cb)
                loss = ((pred - xb).square() * hidden).sum() / hidden.sum().clamp_min(1)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5)
                optimizer.step()
                total += float(loss.detach()) * int(hidden.sum())
                count += int(hidden.sum())
            pred = self.predict_hidden(vx, vm, vc)
            value = float(((pred - vx).square() * vm).sum() / vm.sum())
            self.history.append(dict(epoch=epoch, train_hidden_mse=total / count, validation_hidden_mse=value))
            if value < best - 1e-5:
                best, wait, self.best_epoch = value, 0, epoch
                state = copy.deepcopy(self.model.state_dict())
            else:
                wait += 1
            if wait >= 8:
                break
        self.model.load_state_dict(state)
        self.model.eval()
        return self

    def score(self, batch, aggregation="mean"):
        x, mask, context = self.tensors(batch)
        pred = self.predict_hidden(x, mask, context)
        errors = (pred - x).square().numpy()
        errors[~mask.numpy()] = np.nan
        if aggregation == "mean":
            return np.nanmean(errors, axis=1)
        return np.array([np.sort(row[np.isfinite(row)])[-max(1, int(np.ceil(np.isfinite(row).sum() * .2))):].mean()
                         for row in errors])


class TabularModel:
    def __init__(self, family, feature_set, parameter, seed=7):
        self.family, self.feature_set, self.parameter, self.seed = family, feature_set, parameter, seed

    def fit(self, train, validation=None):
        self.processor = Features(self.feature_set).fit(train)
        x = self.processor.transform(train)
        if self.family == "knn":
            self.estimator = NearestNeighbors(n_neighbors=self.parameter, n_jobs=1).fit(x)
        elif self.family == "lof":
            self.estimator = LocalOutlierFactor(n_neighbors=self.parameter, novelty=True, n_jobs=1).fit(x)
        elif self.family == "iforest":
            self.estimator = IsolationForest(n_estimators=300, max_samples=self.parameter, random_state=self.seed, n_jobs=1).fit(x)
        else:
            raise ValueError(self.family)
        return self

    def score(self, batch):
        x = self.processor.transform(batch)
        if self.family == "knn":
            return self.estimator.kneighbors(x)[0][:, -1]
        return -self.estimator.score_samples(x)


def score_bundle(bundle, batch):
    if bundle["family"] == "masked_mlp":
        scores = [model.score(batch, bundle["aggregation"]) for model in bundle["models"]]
    else:
        scores = [model.score(batch) for model in bundle["models"]]
    output = np.mean(np.asarray(scores, dtype=np.float64), axis=0)
    if not np.isfinite(output).all():
        raise ValueError("non-finite anomaly score")
    return output


def policies(meta, y, scores, original):
    scores, original = np.asarray(scores, dtype=float), np.asarray(original, dtype=float)
    result = {}
    for budget in BUDGETS:
        threshold = conservative_threshold(original, budget)
        for typ in TYPES:
            indices = meta.paired_transformation_type.eq(typ).to_numpy() & (y == 0)
            threshold = max(threshold, conservative_threshold(scores[indices], budget))
        result[f"alarm_{int(budget * 100):02d}"] = threshold
    primary = meta.evaluation_role.eq("primary").to_numpy()
    candidates = np.r_[np.unique(scores[primary]), np.nextafter(scores[primary].max(), np.inf)]
    results = []
    for threshold in candidates:
        p = scores[primary] >= threshold
        target = y[primary]
        fpr, fnr = p[target == 0].mean(), (~p[target == 1]).mean()
        results.append((max(fpr, fnr), fnr, -threshold, threshold))
    result["balanced"] = float(min(results)[-1])
    return result


def evaluation(meta, y, scores, thresholds):
    scores = np.asarray(scores, dtype=float)
    records = []
    for policy, threshold in thresholds.items():
        for typ in ["primary", *TYPES, "variability_increase"]:
            indices = (meta.evaluation_role.eq("primary") if typ == "primary" else meta.paired_transformation_type.eq(typ)).to_numpy()
            if indices.any():
                row = measure(y[indices], scores[indices], threshold)
                row.update(policy=policy, type=typ, n=int(indices.sum()))
                records.append(row)
    return pd.DataFrame(records)
