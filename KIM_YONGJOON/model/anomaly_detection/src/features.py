from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd


def longest_run(flags):
    flags = np.asarray(flags, bool)
    out = np.zeros(len(flags), int)
    run = np.zeros(len(flags), int)
    for col in flags.T:
        run = np.where(col, run + 1, 0)
        out = np.maximum(out, run)
    return out


def quality_gate(values, mask):
    valid = np.asarray(mask, bool) & np.isfinite(values)
    return (valid.sum(1) >= 24) & (longest_run(~valid) <= 2)


def motion_features(values, mask, high_cut, family="temporal"):
    valid = np.asarray(mask, bool) & np.isfinite(values)
    x = np.where(valid, values, np.nan).astype(float)
    count = valid.sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q = np.nanquantile(x, [.25, .5, .75, .9], axis=1)
        f = {
            "motion_mean": np.nanmean(x, axis=1),
            "motion_std": np.nanstd(x, axis=1),
            "motion_median": q[1],
            "motion_iqr": q[2] - q[0],
            "motion_q90": q[3],
            "motion_max": np.nanmax(x, axis=1),
            "zero_fraction": np.sum(valid & (x == 0), axis=1) / np.maximum(count, 1),
            "high_fraction": np.sum(valid & (x > high_cut), axis=1) / np.maximum(count, 1),
            "positive_mean": np.nanmean(np.where(x > 0, x, np.nan), axis=1),
        }
        f["positive_mean"] = np.where(count > 0, np.nan_to_num(f["positive_mean"]), np.nan)
        if family != "distribution":
            delta = np.diff(x, axis=1)
            ad = np.abs(delta)
            a, b = x[:, :-1].copy(), x[:, 1:].copy()
            pair_valid = np.isfinite(a) & np.isfinite(b)
            a[~pair_valid], b[~pair_valid] = np.nan, np.nan
            a -= np.nanmean(a, axis=1, keepdims=True)
            b -= np.nanmean(b, axis=1, keepdims=True)
            den = np.sqrt(np.nansum(a*a, axis=1) * np.nansum(b*b, axis=1))
            corr = np.divide(np.nansum(a*b, axis=1), den,
                             out=np.zeros(len(x)), where=den > 1e-12)
            corr[pair_valid.sum(1) < 3] = np.nan
            f.update({
                "delta_abs_mean": np.nanmean(ad, axis=1),
                "delta_abs_q90": np.nanquantile(ad, .9, axis=1),
                "delta_abs_max": np.nanmax(ad, axis=1),
                "zero_run_fraction": longest_run(valid & (x == 0)) / x.shape[1],
                "lag1_correlation": corr,
                "half_mean_change": np.nanmean(x[:, 15:], axis=1) - np.nanmean(x[:, :15], axis=1),
            })
            changes = []
            for cut in [5, 10, 15, 20, 25]:
                left, right = x[:, :cut], x[:, cut:]
                change = np.abs(np.nanmean(right, 1) - np.nanmean(left, 1))
                ok = (np.isfinite(left).sum(1) >= 4) & (np.isfinite(right).sum(1) >= 4)
                changes.append(np.where(ok, change, np.nan))
            f["max_split_mean_change"] = np.nanmax(changes, axis=0)
        if family == "quality":
            f["motion_missing_fraction"] = 1 - count / x.shape[1]
            f["motion_missing_run_fraction"] = longest_run(~valid) / x.shape[1]
    out = pd.DataFrame(f)
    out.loc[count == 0, :] = np.nan
    return out


@dataclass
class FeatureProcessor:
    family: str = "temporal"
    high_cut: float = 0.0

    def fit(self, batch):
        valid = batch["mask"] & np.isfinite(batch["motion"])
        self.high_cut = float(np.quantile(batch["motion"][valid], .9))
        self.global_mean = float(batch["motion"][valid].mean())
        self.global_std = float(batch["motion"][valid].std())
        frame = self.frame(batch)
        self.names = frame.columns.tolist()
        self.median = frame.median().fillna(0).to_numpy()
        filled = np.where(np.isfinite(frame), frame, self.median)
        self.center = np.median(filled, axis=0)
        q = np.quantile(filled, [.25, .75], axis=0)
        self.scale = q[1] - q[0]
        fallback = np.std(filled, axis=0)
        self.scale = np.where(self.scale > 1e-9, self.scale, np.where(fallback > 1e-9, fallback, 1))
        return self

    def frame(self, batch):
        if self.family == "legacy28":
            out = {}
            for j, name in enumerate(["motion", "ma3", "residual", "delta"]):
                x = np.where(batch["legacy_mask"][:, :, j], batch["legacy"][:, :, j], np.nan)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for stat, val in {
                        "mean": np.nanmean(x, 1), "std": np.nanstd(x, 1),
                        "min": np.nanmin(x, 1), "max": np.nanmax(x, 1),
                        "mean_abs": np.nanmean(np.abs(x), 1), "max_abs": np.nanmax(np.abs(x), 1),
                        "valid_fraction": np.isfinite(x).mean(1),
                    }.items():
                        out[f"{name}_{stat}"] = val
            return pd.DataFrame(out)
        f = motion_features(batch["motion"], batch["mask"], self.high_cut, self.family)
        if self.family == "quality":
            f["motion_conflict_fraction"] = batch["conflict"].mean(1)
        elif self.family == "context":
            valid = batch["context_mask"]
            x = np.where(valid, batch["context"], np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for i, name in enumerate(["presence_fraction", "exit_fraction", "supine_fraction"]):
                    f[name] = np.nanmean(x[:, :, i], 1)
                    f[name + "_coverage"] = valid[:, :, i].mean(1)
        elif self.family == "personal":
            past = batch["past"]
            ready = (past[:, 2] >= 24) & np.isfinite(past[:, :2]).all(1)
            mean = np.where(ready, past[:, 0], self.global_mean)
            std = np.where(ready, np.maximum(past[:, 1], self.global_std*.25), self.global_std)
            f["mean_relative_to_past"] = (f.motion_mean - mean) / std
            f["q90_relative_to_past"] = (f.motion_q90 - mean) / std
            f["max_relative_to_past"] = (f.motion_max - mean) / std
            f["std_relative_to_past"] = f.motion_std / std
        return f

    def transform(self, batch):
        frame = self.frame(batch)
        if frame.columns.tolist() != self.names:
            raise ValueError("feature order mismatch")
        x = frame.to_numpy(float)
        x = np.where(np.isfinite(x), x, self.median)
        return (x - self.center) / self.scale
