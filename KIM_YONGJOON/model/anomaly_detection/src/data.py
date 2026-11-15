import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def subset(batch, indices):
    return {k: (v.iloc[indices].reset_index(drop=True) if isinstance(v, pd.DataFrame) else v[indices])
            for k, v in batch.items()}


class Sources:
    def __init__(self, repository):
        self.root = Path(repository)
        self.prep = self.root / "KIM_JUYEON/sensor_preprocessing/results"
        self.anomaly = self.root / "KIM_JUYEON/anomaly_detection/results"
        self.dataset_path = self.prep / "sequence_input_checks/latest/sequence_checked_dataset.parquet"
        self.df = pd.read_parquet(self.dataset_path)
        if self.df.row_id.duplicated().any():
            raise ValueError("duplicate row IDs")
        self.indexed = self.df.set_index("row_id", drop=False)
        ordered = self.df.sort_values(["patient_id", "timestamp"]).copy()
        observed = ordered.motion_index.where(ordered.motion_index_mask.eq(1))
        history = observed.groupby(ordered.patient_id)
        for stat in ["mean", "std", "count"]:
            calc = history.transform(lambda s: getattr(s.shift(1).rolling(60, min_periods=1), stat)())
            ordered[f"past_{stat}"] = calc
        self.history = ordered.set_index("row_id")[["past_mean", "past_std", "past_count"]]
        self.params = json.loads((self.anomaly / "evaluation_dataset/latest/normalization_config.json").read_text())

    def rows(self, row_ids):
        return self.indexed.loc[row_ids.ravel()]

    def augment(self, batch, row_ids):
        rows = self.rows(row_ids)
        shape = row_ids.shape
        batch["row_ids"] = row_ids
        batch["conflict"] = rows.motion_conflict_motion_index.to_numpy().reshape(shape).astype(bool)
        context = ["presence", "exit_flag", "posture_supine"]
        batch["context"] = rows[context].to_numpy(float).reshape(*shape, 3)
        batch["context_mask"] = rows[[f"{c}_mask" for c in context]].to_numpy(bool).reshape(*shape, 3)
        batch["past"] = self.history.loc[row_ids[:, 0]].to_numpy(float)
        return batch

    def original(self, split):
        p = self.prep / "model_input_preparation/latest"
        z = np.load(p / f"{split}_arrays.npz", allow_pickle=False)
        meta = pd.read_csv(p / f"{split}_windows.csv")
        if not np.array_equal(z["window_ids"], meta.window_id.to_numpy()):
            raise ValueError("window metadata order mismatch")
        rows = self.rows(z["row_ids"])
        raw = rows.motion_index.to_numpy(float).reshape(-1, 30)
        batch = {"motion": raw, "mask": z["feature_mask"][:, :, 0].astype(bool),
                 "legacy": z["X"][:, :, :4].astype(float),
                 "legacy_mask": z["feature_mask"][:, :, :4].astype(bool), "meta": meta}
        return self.augment(batch, z["row_ids"])

    def evaluation(self, split):
        p = self.anomaly / "evaluation_dataset/latest"
        z = np.load(p / f"{split}_evaluation.npz", allow_pickle=False)
        meta = pd.read_csv(p / f"{split}_metadata.csv")
        if not np.array_equal(z["sample_ids"], meta.sample_id.to_numpy()):
            raise ValueError("evaluation metadata order mismatch")
        if not np.array_equal(z["y_experiment"], meta.experiment_label.to_numpy()):
            raise ValueError("experimental labels mismatch")
        batch = {"motion": z["X_raw"][:, :, 0].astype(float),
                 "mask": z["feature_mask"][:, :, 0].astype(bool),
                 "legacy": z["X"].astype(float), "legacy_mask": z["feature_mask"].astype(bool),
                 "meta": meta, "y": z["y_experiment"]}
        batch = self.augment(batch, z["row_ids"])
        for _, idx in meta.groupby("pair_id", sort=False).indices.items():
            if len(idx) != 2 or set(batch["y"][idx]) != {0, 1}:
                raise ValueError("invalid evaluation pair")
            if not np.array_equal(batch["mask"][idx[0]], batch["mask"][idx[1]]):
                raise ValueError("pair mask changed")
        return batch

    def manifest(self):
        files = [self.dataset_path]
        for split in ["train", "validation", "test"]:
            files.extend((self.prep / "model_input_preparation/latest" / f"{split}_{s}")
                         for s in ["arrays.npz", "windows.csv"])
        for split in ["validation", "test"]:
            files.extend((self.anomaly / "evaluation_dataset/latest" / f"{split}_{s}")
                         for s in ["evaluation.npz", "metadata.csv"])
        return [{"path": str(p.relative_to(self.root)), "sha256": digest(p)} for p in files]
