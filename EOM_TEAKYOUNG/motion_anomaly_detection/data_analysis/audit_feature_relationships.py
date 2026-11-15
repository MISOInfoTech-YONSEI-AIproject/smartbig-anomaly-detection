"""Describe Train feature redundancy and observation coverage without model fitting."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "data"
sys.path.insert(0, str(ROOT.parent / "feature_extraction"))
from comparison_features import extract_window_features

CORE_STATS = ["mean", "std", "min", "max", "median", "iqr", "adjacent_abs_mean", "adjacent_abs_max"]


def longest_missing(m):
    current = longest = 0
    for valid in m:
        current = 0 if valid else current + 1
        longest = max(longest, current)
    return longest


def core_summary(x, m):
    valid = x[m]
    pairs = m[1:] & m[:-1]
    changes = np.abs(np.diff(x))[pairs]
    if not len(valid):
        return [np.nan]*8
    q = np.quantile(valid, [.25, .5, .75])
    return [valid.mean(), valid.std(ddof=0), valid.min(), valid.max(), q[1], q[2]-q[0],
            changes.mean() if len(changes) else np.nan,
            changes.max() if len(changes) else np.nan]


def describe_columns(values, names, view):
    rows = []
    for j, name in enumerate(names):
        x = values[:, j]; v = x[np.isfinite(x)]
        rows.append({"view": view, "feature": name, "windows": len(x), "finite_windows": len(v),
                     "missing_windows": int((~np.isfinite(x)).sum()), "unique_finite_values": len(np.unique(v)),
                     "min": float(v.min()) if len(v) else None, "max": float(v.max()) if len(v) else None,
                     "mean": float(v.mean()) if len(v) else None,
                     "std_population": float(v.std(ddof=0)) if len(v) else None,
                     "finite_zero_fraction": float((v == 0).mean()) if len(v) else None,
                     "constant_over_windows": bool(len(v) == len(x) and len(np.unique(v)) == 1)})
    return rows


def duplicate_groups(values, names):
    used = set(); groups = []
    for i in range(len(names)):
        if i in used:
            continue
        group = [i]
        for j in range(i+1, len(names)):
            if j not in used and np.array_equal(values[:,i], values[:,j], equal_nan=True):
                group.append(j); used.add(j)
        if len(group) > 1:
            groups.append([names[j] for j in group])
    return groups


def safe_correlation(a, b):
    if len(a) < 2 or a.nunique() < 2 or b.nunique() < 2:
        return np.nan
    return float(a.corr(b))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, default=SOURCE/"patient_model_dataset.csv")
    p.add_argument("--source-zip", type=Path, default=SOURCE/"smartbig-anomaly-detection-main.zip")
    p.add_argument("--output", type=Path, default=ROOT/"feature_relationship_audit")
    args = p.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.source_zip) as archive:
        root = next(n[:-len("array_config.json")] for n in archive.namelist()
                    if n.endswith("KIM_JUYEON/sensor_preprocessing/results/model_input_preparation/latest/array_config.json"))
        raw = archive.read(root+"train_arrays.npz")
        with np.load(io.BytesIO(raw), allow_pickle=False) as a:
            names = a["feature_names"].astype(str).tolist()
            row_ids = a["row_ids"].astype(str)
            mask = a["feature_mask"].copy()
            shape = a["X"].shape
    cols = ["row_id", "split", "patient_id", "sequence_id", *names, *(n+"_mask" for n in names)]
    d = pd.read_csv(args.csv, usecols=cols)
    d = d[d.split.eq("train")].set_index("row_id")
    chosen = d.loc[row_ids.ravel()].copy()
    expected_mask = chosen[[n+"_mask" for n in names]].eq(1).to_numpy().reshape(shape)
    if not np.array_equal(mask, expected_mask) or not np.isfinite(chosen[names].to_numpy()[mask.reshape(-1,13)]).all():
        raise ValueError("Train CSV and prepared masks are inconsistent")
    x = chosen[names].to_numpy(dtype=float).reshape(shape)
    visible = pd.DataFrame(np.where(mask.reshape(-1,13),x.reshape(-1,13),np.nan),columns=names)
    centered = visible - visible.groupby(chosen.sequence_id.to_numpy()).transform("mean")
    point_rows = []
    for i, first in enumerate(names):
        for second in names[i+1:]:
            pair=visible[[first,second]].dropna(); cp=centered[[first,second]].dropna()
            point_rows.append({"first":first,"second":second,"valid_pairs":len(pair),
                               "pearson":pair[first].corr(pair[second]),
                               "spearman":pair[first].rank().corr(pair[second].rank()),
                               "within_sequence_centered_pearson":cp[first].corr(cp[second])})
    point_df=pd.DataFrame(point_rows)
    point_df.to_csv(args.output/"point_correlations.csv",index=False,encoding="utf-8-sig")
    counts=(~visible.isna()).astype(np.int64).T.dot((~visible.isna()).astype(np.int64))
    counts.to_csv(args.output/"point_pair_counts.csv",encoding="utf-8-sig")
    visible.corr().to_csv(args.output/"point_pearson_matrix.csv",encoding="utf-8-sig")
    common=visible[names[:4]].dropna()
    identity_errors={"motion_equals_ma3_plus_residual_max_error":float(np.abs(common.motion_index-common.motion_ma3-common.motion_residual_ma3).max())}
    mask_duplicates=duplicate_groups(mask.reshape(-1,13).astype(float),names)

    full156, full_names = extract_window_features(x,mask,names)
    core8=np.array([core_summary(a[:,0],m[:,0]) for a,m in zip(x,mask)])
    core_names=["motion_index__"+s for s in CORE_STATS]
    core_indices=[0,1,3,5,6,7]
    core6=core8[:,core_indices]
    core6_names=[core_names[j] for j in core_indices]
    quality=np.array([[m[:,0].mean(),longest_missing(m[:,0])] for m in mask])
    full48=np.array([[v for j in range(5) for v in core_summary(a[:,j],m[:,j])]
                     +[a[m[:,j],j].mean() if m[:,j].any() else np.nan for j in range(5,13)]
                     for a,m in zip(x,mask)])
    names48=[f+"__"+s for f in names[:5] for s in CORE_STATS]+[f+"__valid_one_fraction" for f in names[5:]]
    views={"motion_core6":(core6,core6_names),
           "motion_core6_quality8":(np.column_stack([core6,quality]),core6_names+["motion_index__observed_fraction","motion_index__max_missing_run"]),
           "motion_extended8_diagnostic":(core8,core_names),
           "full13_semantic48":(full48,names48),"existing_full13_summary156":(full156,full_names)}
    binary_errors=[]
    for j in range(5,13):
        block=full156[:,j*12:(j+1)*12]
        binary_errors.append(float(np.nanmax(np.abs(block[:,1]-np.sqrt(block[:,0]*(1-block[:,0]))))))
    identity_errors["binary_std_equals_sqrt_p_times_1_minus_p_max_error"]=max(binary_errors)
    identity_errors["posture_valid_fractions_sum_to_one_max_error"]=float(np.max(np.abs(full48[:,-6:].sum(axis=1)-1)))
    feature_profiles=[]; redundancy={}; high_corr=[]
    for view,(values,features) in views.items():
        stats=describe_columns(values,features,view);feature_profiles.extend(stats)
        duplicates=duplicate_groups(values,features)
        corr=pd.DataFrame(values,columns=features).corr()
        for i,f in enumerate(features):
            for other in features[i+1:]:
                r=corr.loc[f,other]
                if np.isfinite(r) and abs(r)>=.95:
                    high_corr.append({"view":view,"first":f,"second":other,"pearson":float(r)})
        redundancy[view]={"features":len(features),"constant_features":[r["feature"] for r in stats if r["constant_over_windows"]],
                          "exact_duplicate_groups":duplicates,
                          "duplicate_excess_columns":sum(len(g)-1 for g in duplicates),
                          "features_with_missing_windows":[r["feature"] for r in stats if r["missing_windows"]]}
    pd.DataFrame(feature_profiles).to_csv(args.output/"window_feature_profiles.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(high_corr,columns=["view","first","second","pearson"]).to_csv(args.output/"high_window_correlations.csv",index=False,encoding="utf-8-sig")
    coverage=[]; relation=[]
    observed=mask[:,:,0].sum(axis=1)
    adjacent=(mask[:,1:,0]&mask[:,:-1,0]).sum(axis=1)
    for count in sorted(np.unique(observed)):
        rows=observed==count
        coverage.append({"motion_observed_count":int(count),"windows":int(rows.sum()),
                         "patients":int(len(np.unique(chosen.patient_id.to_numpy().reshape(-1,30)[rows,0]))),
                         "mean_adjacent_pairs":float(adjacent[rows].mean()),
                         **{f"{s}_mean":float(core8[rows,j].mean()) for j,s in enumerate(CORE_STATS)}})
    for view,(values,features) in views.items():
        for j,f in enumerate(features):
            for qname,q in [("motion_observed_count",observed),("motion_adjacent_pairs",adjacent),("posture_observed_count",mask[:,:,7].sum(axis=1))]:
                a=pd.DataFrame({"value":values[:,j],"quality":q}).dropna()
                relation.append({"view":view,"feature":f,"coverage":qname,"windows":len(a),
                                 "spearman":safe_correlation(a.value.rank(),a.quality.rank())})
    pd.DataFrame(coverage).to_csv(args.output/"motion_observation_groups.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(relation).to_csv(args.output/"coverage_associations.csv",index=False,encoding="utf-8-sig")
    raw_minmax=visible[names].agg(["min","max"]).T
    settings={"selection_status":"Input proposals; no validation/test model comparison performed in this audit",
              "source_features":names,"window_length":30,"training_windows":len(x),
              "views":{v:{"feature_names":features,"dimension":len(features)} for v,(_,features) in views.items()},
              "primary_proposal":"motion_core6",
              "comparison_roles":{"motion_core6_quality8":"Coverage-input control",
                                  "motion_extended8_diagnostic":"Mean/median redundancy and nearly constant raw minimum diagnostic; optional extension",
                                  "full13_semantic48":"Multivariate auxiliary comparison, not claimed fully independent or optimal",
                                  "existing_full13_summary156":"Preserved historical feature extraction reference"},
              "mask_policy":"Only mask=1 and finite observations enter summaries; empty value/pair sets remain NaN",
              "change_policy":"Adjacent original time positions only; never bridge masked gaps",
              "scale_policy":"Use CSV values before saved model-array standardization for these summaries; fit summary imputation/scaling on Train only in future model comparisons",
              "quality_policy":"Coverage is diagnostic; include it as predictive input only in a separate control comparison",
              "binary_policy":"Semantic48 uses fraction of 1 among valid values for binary channels; no binary standard deviation/slope added",
              "derived_context":"MA3 and delta are inherited and can use pre-window past observations",
              "physical_units":"motion and immobility source definitions remain unconfirmed; summaries are numeric descriptions, not physical activity or clinical labels"}
    (args.output/"input_proposals.json").write_text(json.dumps(settings,ensure_ascii=False,indent=2),encoding="utf-8")
    summary={"csv_sha256":hashlib.sha256(args.csv.read_bytes()).hexdigest(),
             "train_array_sha256":hashlib.sha256(raw).hexdigest(),"analyzed_split":"train",
             "selected_windows":len(x),"selected_rows":len(chosen),"patients":int(chosen.patient_id.nunique()),
             "risk_labels_used":False,"validation_or_test_scored":False,"models_trained":False,
             "point_identity_checks":identity_errors,"exact_mask_duplicate_groups":mask_duplicates,
             "redundancy":redundancy,
             "complete_motion_windows":int((observed==30).sum()),
             "motion_min_zero_windows":int((core8[:,2]==0).sum()),
             "motion_mean_median_pearson":float(pd.Series(core8[:,0]).corr(pd.Series(core8[:,4]))),
             "motion_observed_count_vs_mean_spearman":safe_correlation(pd.Series(observed).rank(),pd.Series(core8[:,0]).rank()),
             "motion_observed_count_vs_max_change_spearman":safe_correlation(pd.Series(observed).rank(),pd.Series(core8[:,7]).rank()),
             "minimum_valid_adjacent_motion_pairs":int(adjacent.min()),
             "valid_motion_range":raw_minmax.loc["motion_index"].to_dict(),
             "limitations":["Correlations are descriptive, not causal or independent patient-level inference.",
                            "Coverage association compares different existing windows; it is not a controlled missingness experiment.",
                            "No feature list is selected using clinical outcomes or new model performance."]}
    (args.output/"relationship_audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    make_figures(visible,point_df,core8,mask,observed,adjacent,args.output)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def make_figures(visible,correlations,core,mask,observed,adjacent,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names=visible.columns[:4].tolist()
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(a,b) in zip(axes,[(names[0],names[1]),(names[0],names[2]),(names[2],names[3])]):
        pair=visible[[a,b]].dropna()
        selected=pair.sample(n=min(2000,len(pair)),random_state=1112)
        ax.scatter(selected[a],selected[b],s=5,alpha=.2)
        ax.set_xlabel(a);ax.set_ylabel(b)
        ax.set_title(f"All valid pairs n={len(pair):,}\nPearson r={pair[a].corr(pair[b]):.3f}")
    fig.suptitle("Selected Train rows | 2,000 plotted pairs per panel | CSV values")
    fig.tight_layout();fig.savefig(output/"derived_scatter.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,6))
    corr=visible[names].corr();im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(4),names,rotation=25,ha="right");ax.set_yticks(range(4),names)
    for i in range(4):
        for j in range(4):ax.text(j,i,f"{corr.iloc[i,j]:.2f}",ha="center",va="center")
    ax.set_title("Train point correlations (pairwise valid rows)");fig.colorbar(im,ax=ax)
    fig.tight_layout();fig.savefig(output/"derived_correlations.png",dpi=170);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,j,label in [(axes[0,0],0,"Motion mean"),(axes[0,1],1,"Motion std")]:
        arrays=[core[observed==n,j] for n in range(24,31)]
        ax.boxplot(arrays,tick_labels=list(range(24,31)),showfliers=False)
        ax.set_xlabel("Valid motion observations / 30");ax.set_ylabel(label)
    axes[1,0].scatter(adjacent,core[:,6],s=6,alpha=.15)
    axes[1,0].set_xlabel("Valid adjacent motion pairs / 29");axes[1,0].set_ylabel("Mean absolute adjacent change")
    axes[1,1].hist(mask[:,:,7].sum(axis=1),bins=np.arange(4.5,30.6,1))
    axes[1,1].set_xlabel("Valid posture observations / 30");axes[1,1].set_ylabel("Train windows")
    fig.suptitle("Train windows n=4,106 | existing coverage groups, not a causal missingness experiment")
    fig.tight_layout();fig.savefig(output/"coverage_and_features.png",dpi=170);plt.close(fig)


if __name__=="__main__":main()
