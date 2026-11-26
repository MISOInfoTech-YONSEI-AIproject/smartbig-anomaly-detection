"""Evaluate frozen policies on two input conditions. Supply the private CSVs locally."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from inference import CausalMTAD


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def recompute(frame):
    out = frame.copy()
    keys = ["patient_id", "device_id", "sequence_id"]
    movement = out.motion_index.where(out.motion_index_mask.eq(1))
    groups = movement.groupby([out[k] for k in keys], sort=False)
    mean = groups.transform(lambda values: values.rolling(3, min_periods=3).mean())
    changes = {}
    for col, values in {
        "motion_ma3": mean,
        "motion_residual_ma3": movement - mean,
        "motion_delta1": groups.diff(),
    }.items():
        observed = out[col + "_mask"].eq(1)
        valid = observed & values.notna()
        changes[col] = {
            "replaced_with_distinct_value": int(
                (valid & (out[col] - values).abs().gt(1e-7)).sum()
            ),
            "original_used_for_missing_context": int((observed & values.isna()).sum()),
        }
        out[col] = out[col].where(~valid, values).where(observed)
    return out, changes


def confusion(y, score, cut):
    valid = np.isfinite(score)
    positive, pred = y[valid], score[valid] >= cut
    tp, fp = int((pred & positive).sum()), int((pred & ~positive).sum())
    fn, tn = int((~pred & positive).sum()), int((~pred & ~positive).sum())
    return dict(
        threshold=cut,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        held=int((~valid).sum()),
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "labels", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    df = pd.read_csv(args.data, low_memory=False)
    labels = pd.read_csv(args.labels)
    keys = ["row_id", "patient_id", "sequence_id", "timestamp"]
    assert df.row_id.is_unique and labels.row_id.is_unique
    aligned = df[keys].merge(
        labels[keys + ["is_anomaly"]],
        how="left",
        on=keys,
        sort=False,
        validate="one_to_one",
    )
    assert len(aligned) == len(labels) and aligned.is_anomaly.isin([0, 1]).all()
    y = aligned.is_anomaly.to_numpy(bool)
    rebuilt, changes = recompute(df)
    results = dict(
        data_sha256=digest(args.data),
        labels_sha256=digest(args.labels),
        rows=len(y),
        positive_minutes=int(y.sum()),
        patients=int(df.patient_id.nunique()),
        derived_changes=changes,
    )
    for case, table in [("as_supplied", df), ("recomputed", rebuilt)]:
        model = CausalMTAD()
        scores = np.full(len(df), np.nan)
        for key, part in table.groupby(
            ["patient_id", "device_id", "sequence_id"], sort=False
        ):
            for idx, outcome in zip(
                part.index, model.sequence(part.to_dict("records")), strict=True
            ):
                if outcome["score"] is not None:
                    scores[idx] = outcome["score"]
            model.close_segment(*key)
        results[case] = {
            p: confusion(y, scores, t)
            for p, t in model.config["thresholds"].items()
            if p in ("Val-p98", "Val-Best-F1")
        }
        print(case, results[case], flush=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
