"""Independent offline and legacy replay, in an isolated upstream import environment."""
import argparse, hashlib, json, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch, joblib

parser = argparse.ArgumentParser(description=__doc__)
for key in ("realtime-pack", "audit-pack", "legacy-dir", "integrated-csv", "output"):
    parser.add_argument("--" + key, type=Path, required=True)
args = parser.parse_args()
r = args.realtime_pack.resolve()
audit = args.audit_pack.resolve()
legacy = args.legacy_dir.resolve()
m = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(r), str(legacy)]
import ast
from configs.default import PATIENT_CENTER_FEATURES

path = audit / "scripts/13_comprehensive_validation_audit.py"
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "337d2db69a773109585ccbfa5dfff6dd0228d0098f581bf8fb63eaefe14f7736"
)
# Extract the four reference calculations without triggering graphing or training entry points.
tree = ast.parse(path.read_text(encoding="utf-8-sig"))
names = {
    "score_strict_causal",
    "transform_causal_hybrid_instance",
    "make_injected_batch_from_raw",
    "recompute_motion_derived_in_df",
}
tree.body = [
    n
    for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name in names
    or isinstance(n, ast.ImportFrom)
    and n.module == "__future__"
]
a = dict(globals())
exec(compile(tree, str(path), "exec"), a)
from causal_mga import scaled
from src.data.model_input import *

a["transform_sequences"] = transform_sequences
from src.eval.metrics import find_best_f1_threshold
from src.data.synthetic_anomalies import inject_validation_benchmark
from src.models import MTSelfSupAD

torch.set_num_threads(2)
pth = m / "weights/mt_selfsup_ad_v2_final.pt"
det, sc, _ = MTSelfSupAD.load_bundle(pth, device=torch.device("cpu"))
full = args.integrated_csv
tbl = load_table(full, track="track_b_gw16")
f = tbl["feature_names"]
c = tbl["continuous_idx"]
b = tbl["binary_idx"]
train = fit_scaler(tbl["values"], tbl["masks"], tbl["splits"], f, c)
sr = {
    k: float(abs(getattr(train, k) - getattr(sc, k)).max())
    for k in ["mean", "std", "median", "iqr", "train_obs_counts"]
}
assert max(sr.values()) == 0
meta = tbl["meta_df"]
for k in ["patient_id", "device_id", "split_group_id", "sequence_id"]:
    assert (meta.groupby(k).split.nunique() == 1).all()
assert tbl["timestamps"].shape == (180000,)
out = {
    "train_scaler_max_abs_difference": sr,
    "rows": len(meta),
    "split_patients": meta.groupby("split").patient_id.nunique().to_dict(),
    "segments": int(meta.sequence_id.nunique()),
    "nonpositive_or_irregular_within_segment_minutes": int(
        (
            pd.to_datetime(meta.timestamp).groupby(meta.sequence_id).diff().dropna()
            != pd.Timedelta(minutes=1)
        ).sum()
    ),
    "observed_negative_poor_gateway_masked": int(tbl["poor_negative_masked_count"]),
    "weight_bytes": pth.stat().st_size,
    "parameters": sum(p.numel() for p in det.model.parameters()),
}
with tempfile.TemporaryDirectory() as directory:
    data = audit / "test_dataset/patient_test_synthetic_anomalies.csv"
    table0 = pd.read_csv(data, low_memory=False)
    recomputed, diag = a["recompute_motion_derived_in_df"](table0)
    tmp = Path(directory) / "recomputed.csv"
    recomputed.to_csv(tmp, index=False)
    labels = pd.read_csv(
        audit / "test_dataset/patient_test_anomaly_labels_per_minute.csv"
    )
    assert labels.row_id.is_unique and all(
        table0[k].equals(labels[k])
        for k in ["row_id", "patient_id", "sequence_id", "timestamp"]
    )
    assert set(table0.patient_id) == set(meta.loc[meta.split == "test", "patient_id"])
    for k in ["row_id", "timestamp", "patient_id", "device_id", "sequence_id"]:
        np.testing.assert_array_equal(table0[k], meta.loc[meta.split == "test", k])
    y = labels.is_anomaly.to_numpy(bool).reshape(-1, 180)
    artifact = legacy / "causal_mga.joblib"
    assert (
        hashlib.sha256(artifact.read_bytes()).hexdigest()
        == "5a3db11d0640cd1942c78b3d4e82f6ac9616c6c097fe2e07ef4842c933947707"
    )
    mga = joblib.load(artifact)
    vb = load_patient_sequences(tbl, mga["scaler"], "validation")
    vr = tbl["values"][tbl["splits"] == "validation"].reshape(vb.X.shape)
    clean = mga["net"].score_sequences(
        scaled(vr, vb, mga["scaler"], True), vb.mask, vb.deltas
    )[0]

    def metrics(scores, cut):
        pred = scores >= cut
        tp, fp, fn, tn = map(
            int,
            [
                (pred & y).sum(),
                (pred & ~y).sum(),
                (~pred & y).sum(),
                (~pred & ~y).sum(),
            ],
        )
        return dict(
            threshold=float(cut),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=tp / (tp + fp),
            recall=tp / (tp + fn),
            f1=2 * tp / (2 * tp + fp + fn),
        )

    for cond, path in [("as_supplied", data), ("recomputed", tmp)]:
        t = load_table(path, track="track_b_gw16")
        batch = load_patient_sequences(t, mga["scaler"], "test")
        raw = t["values"].reshape(batch.X.shape)
        s = mga["net"].score_sequences(
            scaled(raw, batch, mga["scaler"], True), batch.mask, batch.deltas
        )[0]
        offline = load_patient_sequences(t, sc, "test", norm_mode="hybrid_instance")
        so = det.score_sequences(offline.X, offline.mask, offline.deltas)[0]
        out[cond] = {
            "Causal-MGA": {
                p: metrics(s, cut)
                for p, cut in [
                    ("Val-p98", np.percentile(clean, 98)),
                    ("Val-Best-F1", mga["thresholds"]["validation_f1"]),
                ]
            },
            "offline_MT": {
                p: metrics(so, cut)
                for p, cut in [
                    ("Val-p98", 1.3298749923706055),
                    ("Val-Best-F1", 8.38282299041748),
                ]
            },
        }
out_path = args.output
v = load_patient_sequences(tbl, sc, "validation", norm_mode="hybrid_instance")
vr = tbl["values"][tbl["splits"] == "validation"].reshape(v.X.shape)


def strict(raw):
    x, mask = a["transform_causal_hybrid_instance"](raw, v.mask, sc, f, c)
    return a["score_strict_causal"](det, x, mask, v.deltas, batch_size=50)["scores"]


clean_strict = strict(vr)
val = inject_validation_benchmark(v.X, v.mask, v.deltas, f, c, b, seed=2026).scenarios[
    "combined"
]
raw_inj = a["make_injected_batch_from_raw"](vr, v.mask, sc, f, c, b, val["X"])
sv = strict(raw_inj)
out["replayed_validation_cpu"] = {
    "Val-p98": float(np.quantile(clean_strict, 0.98)),
    "Val-Best-F1": float(find_best_f1_threshold(val["y_true"], sv)),
    "validation_patients": len(v.patient_ids),
    "injection_seed": 2026,
}
out_path.write_text(json.dumps(out, indent=2) + "\n")
print(out["replayed_validation_cpu"])
