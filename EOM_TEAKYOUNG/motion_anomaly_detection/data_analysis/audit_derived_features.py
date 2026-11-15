"""Compare source feature calculations with CSV values and boundary scenarios."""
from pathlib import Path
import argparse
import ast
import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "data"
FEATURES = ["motion_ma3", "motion_residual_ma3", "motion_delta1"]


def load_feature_prefix(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        raw = archive.read("code/build_dataset.py")
    source = raw.decode("utf-8-sig")
    tree = ast.parse(source)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    sequence = copy.deepcopy(functions["sequence_boundaries"])
    feature = copy.deepcopy(functions["add_features"])
    end = next(i for i, n in enumerate(feature.body)
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Subscript)
                  and isinstance(t.slice, ast.Constant) and t.slice.value == "motion_delta1"
                  for t in n.targets))
    last_line = feature.body[end].end_lineno
    feature.body = feature.body[:end+1] + [ast.Return(value=ast.Name(id="out", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[sequence, feature], type_ignores=[]))
    namespace = {"pd": pd, "np": np}
    # Only the reviewed pure boundary/feature prefix runs on an in-memory copy.
    exec(compile(module, "audited_feature_prefix", "exec"), namespace)
    evidence = {"archive_file": archive_path.name,
                "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                "member": "code/build_dataset.py", "member_sha256": hashlib.sha256(raw).hexdigest(),
                "sequence_boundary_lines": [sequence.lineno, sequence.end_lineno],
                "feature_prefix_lines": [feature.lineno, last_line],
                "execution_scope": "Only sequence_boundaries and add_features through motion_delta1; no full build, label processing or file writes"}
    excerpt = "\n".join(source.splitlines()[sequence.lineno-1:sequence.end_lineno])
    excerpt += "\n\n" + "\n".join(source.splitlines()[feature.lineno-1:last_line]) + "\n"
    return namespace["add_features"], evidence, excerpt


def mismatch(a, b, atol=1e-9):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    finite_a, finite_b = np.isfinite(a), np.isfinite(b)
    both = finite_a & finite_b
    return {"validity_mismatches": int((finite_a != finite_b).sum()),
            "value_mismatches_above_1e_9": int((np.abs(a[both]-b[both]) > atol).sum()),
            "common_valid_rows": int(both.sum()),
            "max_absolute_error": float(np.max(np.abs(a[both]-b[both]))) if both.any() else None}


def reconstruct(d):
    groups = d.groupby(["patient_id", "split", "sequence_id"], sort=False)
    raw, conflict = d.motion_index, d.motion_conflict.eq(1)
    p1, p2 = groups.motion_index.shift(1), groups.motion_index.shift(2)
    c1 = groups.motion_conflict.shift(1).eq(1)
    c2 = groups.motion_conflict.shift(2).eq(1)
    t1 = groups.timestamp.shift(1)
    t2 = groups.timestamp.shift(2)
    adjacent = (d.timestamp-t1).dt.total_seconds().eq(60)
    third = (t1-t2).dt.total_seconds().eq(60)
    good2 = raw.notna() & p1.notna() & adjacent & ~conflict & ~c1
    good3 = good2 & p2.notna() & third & ~c2
    ma = ((raw+p1+p2)/3).where(good3)
    return {"motion_ma3": ma, "motion_residual_ma3": (raw-ma).where(good3),
            "motion_delta1": (raw-p1).where(good2)}, groups.cumcount(), (p1, p2, c1, c2)


def synthetic_probes(calculate):
    def case():
        return pd.DataFrame({"patient_id": ["synthetic"]*8,
                             "device_id": pd.Series(["A"]*8, dtype="string"),
                             "timestamp": pd.date_range("2026-01-01", periods=8, freq="min", tz="UTC"),
                             "motion_index": [.1,.2,.4,.3,.6,.2,.5,.1], "motion_conflict": 0})
    checks = []
    def check(name, condition):
        checks.append({"case": name, "passed": bool(condition), "input_type": "synthetic_boundary_check_not_risk_evaluation"})
    base = calculate(case())
    check("startup_requires_3_values_for_ma3", base.motion_ma3.iloc[:2].isna().all() and np.isclose(base.motion_ma3.iloc[2], .7/3))
    check("startup_requires_2_values_for_delta", pd.isna(base.motion_delta1.iloc[0]) and np.isclose(base.motion_delta1.iloc[1], .1))
    d = case(); d.loc[3,"motion_index"] = np.nan; r = calculate(d)
    check("missing_resets_ma3_without_skipping", r.motion_ma3.iloc[3:6].isna().all() and np.isfinite(r.motion_ma3.iloc[6]))
    check("missing_resets_delta_without_skipping", r.motion_delta1.iloc[3:5].isna().all() and np.isfinite(r.motion_delta1.iloc[5]))
    d = case(); d.loc[3,"motion_conflict"] = 1; r = calculate(d)
    check("other_field_conflict_resets_even_when_motion_is_finite", np.isfinite(r.motion_index.iloc[3]) and r.motion_ma3.iloc[3:6].isna().all() and np.isfinite(r.motion_ma3.iloc[6]))
    check("conflict_resets_delta_current_and_next", r.motion_delta1.iloc[3:5].isna().all() and np.isfinite(r.motion_delta1.iloc[5]))
    d = case(); d.loc[3:,"timestamp"] += pd.Timedelta(minutes=1); r = calculate(d)
    check("time_gap_resets_features", r.motion_ma3.iloc[3:5].isna().all() and pd.isna(r.motion_delta1.iloc[3]) and np.isfinite(r.motion_delta1.iloc[4]))
    d = case(); d.loc[3:,"patient_id"] = "synthetic_other"; r = calculate(d)
    check("patient_boundary_resets_features", r.motion_ma3.iloc[3:5].isna().all() and pd.isna(r.motion_delta1.iloc[3]))
    d = case(); d.loc[2,"device_id"] = pd.NA; r = calculate(d)
    check("A_missing_A_keeps_sequence", r.sequence_id.nunique() == 1 and np.allclose(r.motion_ma3.iloc[2:], base.motion_ma3.iloc[2:]))
    d = case(); d.loc[2,"device_id"] = pd.NA; d.loc[3:,"device_id"] = "B"; r = calculate(d)
    check("A_missing_B_resets_at_B", r.sequence_id.nunique() == 2 and r.motion_ma3.iloc[3:5].isna().all())
    d = case(); d["posture_raw"] = ["SUPINE"]*3+["SITTING"]*5
    d["presence"] = [1]*3+[0]*5; d["exit_flag"] = [0]*3+[1]*5; r = calculate(d)
    check("state_value_change_alone_does_not_reset", all(np.allclose(r[f],base[f],equal_nan=True) for f in FEATURES))
    for cutoff in [2,3,5]:
        d = case(); d.loc[cutoff+1:,"motion_index"] = .99
        d.loc[cutoff+1:,"motion_conflict"] = 1
        d.loc[cutoff+1:,"device_id"] = "B"
        r = calculate(d)
        check(f"future_changes_leave_prefix_unchanged_cutoff_{cutoff}", all(np.allclose(r[f].iloc[:cutoff+1],base[f].iloc[:cutoff+1],equal_nan=True) for f in FEATURES))
    return pd.DataFrame(checks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=SOURCE/"patient_model_dataset.csv")
    p.add_argument("--code-zip", type=Path, default=SOURCE/"code.zip")
    p.add_argument("--data-zip", type=Path, default=SOURCE/"smartbig-anomaly-detection-main.zip")
    p.add_argument("--output", type=Path, default=ROOT/"derived_feature_audit")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    calculate, evidence, excerpt = load_feature_prefix(args.code_zip)
    columns = ["row_id","patient_id","device_id","timestamp","sequence_id","sequence_start_reason","split",
               "motion_index","motion_index_mask","motion_conflict","motion_conflict_motion_index",
               *FEATURES, *(f+"_mask" for f in FEATURES)]
    d = pd.read_csv(args.csv, usecols=columns, dtype={"device_id":"string"})
    d.timestamp = pd.to_datetime(d.timestamp, utc=True)
    d = d.sort_values(["patient_id","timestamp"]).reset_index(drop=True)
    calculated = calculate(d.copy())
    independent, position, prior = reconstruct(d)
    comparisons = []
    for name, predictions in [("reviewed_source_prefix", calculated), ("independent_3_or_2_point_formula", independent)]:
        for feature in FEATURES:
            record = {"method": name, "feature": feature, **mismatch(d[feature], predictions[feature])}
            record["csv_mask_mismatches"] = int((d[feature+"_mask"].eq(1) != np.isfinite(predictions[feature])).sum())
            comparisons.append(record)
    reason_rows = []
    reason_masks = {}
    p1, p2, c1, c2 = prior
    for feature in FEATURES:
        need = 1 if feature == "motion_delta1" else 2
        reason = pd.Series("available", index=d.index)
        invalid = d[feature+"_mask"].ne(1)
        conditions = [("current_motion_missing", d.motion_index.isna()),
                      ("insufficient_sequence_history", position.lt(need)),
                      ("previous_motion_missing", p1.isna() | (p2.isna() if need == 2 else False)),
                      ("conflict_in_required_points", d.motion_conflict.eq(1) | c1 | (c2 if need == 2 else False))]
        remaining = invalid.copy()
        for label, condition in conditions:
            hit = remaining & condition
            reason.loc[hit] = label; remaining &= ~hit
        reason.loc[remaining] = "unexplained"
        reason_masks[feature] = reason
        for scope in ["all", "train", "validation", "test"]:
            sub = reason if scope == "all" else reason[d.split.eq(scope)]
            for label, count in sub.value_counts().items():
                reason_rows.append({"feature": feature,"split": scope,"reason": label,"rows": int(count),"fraction": float(count/len(sub))})
    window_context = []
    index = d.set_index("row_id")
    with zipfile.ZipFile(args.data_zip) as archive:
        root = next(n[:-len("array_config.json")] for n in archive.namelist() if n.endswith("KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/array_config.json"))
        for split in ["train","validation","test"]:
            with np.load(io.BytesIO(archive.read(root+split+"_arrays.npz")),allow_pickle=False) as a:
                starts = index.loc[a["row_ids"][:,0].astype(str)]
                for feature in FEATURES:
                    valid = starts[feature+"_mask"].eq(1)
                    window_context.append({"split":split,"feature":feature,"windows":len(starts),
                                           "valid_first_step_using_pre_window_history":int(valid.sum())})
    probes = synthetic_probes(calculate)
    report = {"source_csv_sha256": hashlib.sha256(args.csv.read_bytes()).hexdigest(),
              "source_code": evidence, "rows":len(d),
              "source_sequence_id_mismatches":int(d.sequence_id.ne(calculated.sequence_id).sum()),
              "source_sequence_reason_mismatches":int(d.sequence_start_reason.ne(calculated.sequence_start_reason).sum()),
              "comparison":comparisons,
              "unexplained_invalid_counts":{f:int(r.eq("unexplained").sum()) for f,r in reason_masks.items()},
              "boundary_probe_count":len(probes),"boundary_probes_passed":int(probes.passed.sum()),
              "scope":"Feature calculations only; no raw-source normalization audit, full pipeline replay or risk model evaluation",
              "causality_scope":"Inspected code and prefix perturbations establish past/current-only behavior for these feature functions; not end-to-end streaming readiness",
              "source_split_note":"Original feature prefix precedes split assignment; CSV check confirms groups do not cross splits"}
    report["source_filter_groups_crossing_splits"] = int(calculated.assign(_run=(
        calculated.sequence_id.ne(calculated.sequence_id.shift()) | calculated.motion_index.isna()
        | calculated.motion_index.shift().isna() | calculated.motion_conflict.eq(1)
        | calculated.motion_conflict.shift().eq(1)).cumsum()).groupby("_run").split.nunique().gt(1).sum())
    (args.output/"calculation_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    (args.output/"reviewed_source_excerpt.txt").write_text(excerpt,encoding="utf-8")
    pd.DataFrame(comparisons).to_csv(args.output/"recalculation_checks.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(reason_rows).to_csv(args.output/"invalid_reason_summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(window_context).to_csv(args.output/"window_history_summary.csv",index=False,encoding="utf-8-sig")
    probes.to_csv(args.output/"boundary_probes.csv",index=False,encoding="utf-8-sig")
    make_figures(d,reason_masks,args.output)
    print(json.dumps(report,ensure_ascii=False,indent=2))


def make_figures(d,reasons,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    train=d[d.split.eq("train")]
    chosen=None
    for _,part in train.groupby(["patient_id","sequence_id"],sort=True):
        other=part.motion_conflict.eq(1)&part.motion_index.notna()
        if other.any() and part.motion_index.isna().any():
            location=int(np.flatnonzero(other.to_numpy())[0]);start=max(0,min(location-20,len(part)-60))
            chosen=part.iloc[start:start+60].copy();break
    if chosen is None:
        raise ValueError("No Train waveform meets the documented selection rule")
    t=(chosen.timestamp-chosen.timestamp.iloc[0]).dt.total_seconds()/60
    fig,axes=plt.subplots(3,1,figsize=(12,8),sharex=True)
    axes[0].plot(t,chosen.motion_index,".-",label="Motion index",color="#8c8c8c")
    axes[0].plot(t,chosen.motion_ma3,".-",label="Existing trailing MA3",color="#1f77b4")
    axes[1].plot(t,chosen.motion_residual_ma3,".-",label="Motion minus MA3",color="#9467bd")
    axes[2].plot(t,chosen.motion_delta1,".-",label="Difference from previous observation",color="#2ca02c")
    conflict=chosen.motion_conflict.eq(1)&chosen.motion_index.notna()
    missing=chosen.motion_index.isna()
    for ax in axes:
        for value in t[conflict]:ax.axvspan(value-.25,value+.25,color="orange",alpha=.25)
        for value in t[missing]:ax.axvspan(value-.25,value+.25,color="gray",alpha=.2)
        ax.legend(loc="upper right");ax.set_ylabel("CSV value");ax.grid(alpha=.2)
    axes[2].set_xlabel("Minutes since displayed interval start (relative time)")
    axes[0].set_title("Train example: orange = record conflict with valid motion, gray = missing motion")
    fig.tight_layout();fig.savefig(output/"derived_waveform.png",dpi=170);plt.close(fig)
    counts=reasons["motion_ma3"].value_counts().drop("available",errors="ignore")
    fig,ax=plt.subplots(figsize=(10,4))
    ax.barh(counts.index,counts.values);ax.invert_yaxis()
    ax.set_xlabel("Rows (all splits, exclusive priority classification)")
    ax.set_title("Why existing MA3 is unavailable")
    fig.tight_layout();fig.savefig(output/"ma3_invalid_reasons.png",dpi=170);plt.close(fig)


if __name__=="__main__":main()
