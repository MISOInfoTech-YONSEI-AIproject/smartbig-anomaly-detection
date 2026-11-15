import copy
import random
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from pyod.models.dif import DIF
from features import FeatureProcessor


class TrainScaledDIF(DIF):
    """Freeze representation scaling on train; upstream refits it per query batch."""

    def _deep_representation(self, net, x):
        with torch.no_grad():
            z = np.concatenate([net(torch.as_tensor(a, dtype=torch.float32, device=self.device)).cpu().numpy()
                                for a in np.array_split(x, max(1, int(np.ceil(len(x) / self.batch_size))))])
        if not hasattr(net, "train_scaler"):
            net.train_scaler = StandardScaler().fit(z)
        return np.tanh(net.train_scaler.transform(z))


class RawReconstructor(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        self.architecture = architecture
        if architecture == "masked_mlp":
            self.layers = nn.Sequential(nn.Linear(60, 64), nn.GELU(), nn.Linear(64, 16), nn.GELU(),
                                        nn.Linear(16, 64), nn.GELU(), nn.Linear(64, 30))
        else:
            self.layers = nn.Sequential(nn.Conv1d(2, 24, 3, padding=1), nn.GELU(),
                                        nn.Conv1d(24, 24, 3, padding=2, dilation=2), nn.GELU(),
                                        nn.Conv1d(24, 24, 3, padding=4, dilation=4), nn.GELU(),
                                        nn.Conv1d(24, 1, 3, padding=8, dilation=8))

    def forward(self, values, mask):
        inp = torch.stack([torch.where(mask, values, 0), mask.float()], dim=1)
        if self.architecture == "masked_mlp":
            return self.layers(inp.flatten(1))
        return self.layers(inp)[:, 0]


class Detector:
    def __init__(self, config, seed):
        self.config = dict(config)
        self.seed = seed
        self.history = []

    def fit(self, train, validation):
        seed = self.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(2)
        family = self.config["model"]
        self.processor = FeatureProcessor(self.config.get("features", "temporal")).fit(train)
        x = self.processor.transform(train)
        if family == "rule":
            self.estimator = None
        elif family == "iforest":
            self.estimator = IsolationForest(n_estimators=300, max_samples=self.config["param"],
                                            n_jobs=1, random_state=seed).fit(x)
        elif family == "lof":
            self.estimator = LocalOutlierFactor(n_neighbors=self.config["param"], novelty=True, n_jobs=1).fit(x)
        elif family == "knn":
            self.estimator = NearestNeighbors(n_neighbors=self.config["param"], n_jobs=1).fit(x)
        elif family == "ocsvm":
            self.estimator = OneClassSVM(nu=.05, gamma=self.config["param"]).fit(x)
        elif family == "pca":
            self.estimator = PCA(n_components=self.config["param"], svd_solver="full").fit(x)
        elif family == "dif":
            self.estimator = TrainScaledDIF(n_ensemble=self.config["param"], n_estimators=6,
                                           hidden_neurons=[64, 32], representation_dim=16,
                                           max_samples=256, random_state=seed, device="cpu").fit(x)
        elif family in {"masked_mlp", "masked_conv"}:
            self._fit_self_supervised(train, validation)
        else:
            raise ValueError(family)
        return self

    def _raw(self, batch):
        m = np.asarray(batch["mask"], bool) & np.isfinite(batch["motion"])
        x = np.where(m, (batch["motion"] - self.raw_mean) / self.raw_std, 0)
        return torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(m)

    def _masked_predictions(self, x, mask):
        self.estimator.eval()
        out = torch.zeros_like(x)
        with torch.no_grad():
            for phase in range(5):
                hidden = (torch.arange(30)[None, :] % 5 == phase) & mask
                prediction = self.estimator(x, mask & ~hidden)
                out = torch.where(hidden, prediction, out)
        return out

    def _fit_self_supervised(self, train, validation):
        valid = train["motion"][train["mask"] & np.isfinite(train["motion"])]
        self.raw_mean, self.raw_std = float(valid.mean()), max(float(valid.std()), 1e-6)
        x, mask = self._raw(train)
        vx, vm = self._raw(validation)
        self.estimator = RawReconstructor(self.config["model"])
        optimizer = torch.optim.AdamW(self.estimator.parameters(), lr=.001, weight_decay=1e-4)
        best, wait = float("inf"), 0
        state = copy.deepcopy(self.estimator.state_dict())
        for epoch in range(1, 51):
            self.estimator.train()
            total, count = 0.0, 0
            for indices in torch.randperm(len(x)).split(128):
                xb, mb = x[indices], mask[indices]
                hidden = (torch.rand_like(xb) < .2) & mb
                prediction = self.estimator(xb, mb & ~hidden)
                loss = ((prediction - xb).square() * hidden).sum() / hidden.sum().clamp_min(1)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.estimator.parameters(), 5)
                optimizer.step()
                total += float(loss.detach()) * len(indices)
                count += len(indices)
            pred = self._masked_predictions(vx, vm)
            vloss = float(((pred - vx).square() * vm).sum() / vm.sum())
            self.history.append({"epoch": epoch, "train_hidden_mse": total/count, "validation_hidden_mse": vloss})
            if vloss < best - 1e-5:
                best, wait = vloss, 0
                state = copy.deepcopy(self.estimator.state_dict())
                self.best_epoch = epoch
            else:
                wait += 1
            if wait >= 8:
                break
        self.estimator.load_state_dict(state)
        self.estimator.eval()

    def score(self, batch):
        family = self.config["model"]
        if family == "rule":
            x = np.where(batch["legacy_mask"], np.abs(batch["legacy"]), -np.inf)
            return x.max(axis=(1, 2))
        if family in {"masked_mlp", "masked_conv"}:
            x, mask = self._raw(batch)
            pred = self._masked_predictions(x, mask)
            e = (pred - x).square().numpy()
            e[~mask.numpy()] = np.nan
            if self.config["param"] == "mean":
                return np.nanmean(e, axis=1)
            result = []
            for row in e:
                valid = np.sort(row[np.isfinite(row)])
                result.append(valid[-max(1, int(np.ceil(len(valid)*.2))):].mean())
            return np.asarray(result)
        x = self.processor.transform(batch)
        if family in {"iforest", "lof", "ocsvm"}:
            return -self.estimator.score_samples(x)
        if family == "knn":
            return self.estimator.kneighbors(x, return_distance=True)[0][:, -1]
        if family == "pca":
            return np.mean((x - self.estimator.inverse_transform(self.estimator.transform(x)))**2, axis=1)
        if family == "dif":
            return self.estimator.decision_function(x)
        raise ValueError(family)
