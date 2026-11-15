import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd


def parse_dates(series):
    s = series.astype("string").str.strip().str.replace(r"\s+KST$", "", regex=True)
    result = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in ["%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y.%m.%d %H:%M", "%Y%m%d%H%M",
                "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%m/%d/%Y %H:%M", "%m/%d/%y", "%m/%d/%Y"]:
        missing = result.isna()
        result.loc[missing] = pd.to_datetime(s[missing], format=fmt, errors="coerce", exact=True)
    if result.isna().any():
        raise ValueError("unparsed label dates")
    return result.dt.tz_localize("Asia/Seoul")


def audit_labels(legacy, integrated, output):
    grid = pd.read_excel(legacy, sheet_name="판정이력", header=None, dtype=str, keep_default_na=False)
    header = [i for i, row in grid.iterrows() if "환자번호" in row.to_list()]
    if len(header) != 1:
        raise ValueError("ambiguous header")
    h = grid.iloc[header[0]+1:].copy()
    h.columns = grid.iloc[header[0]].to_list()
    h = h[h["환자번호"].str.strip().str.fullmatch(r"P\d+")].copy()
    h = h.apply(lambda s:s.astype("string").str.strip())
    h["항목"] = h["항목"].replace({"낙상·이탈":"낙상/이탈"})
    binary = {**{k:1 for k in ["1", "y", "true", "재실", "o", "양성"]},
              **{k:0 for k in ["0", "n", "false", "부재", "x", "음성"]}}
    h["risk"] = h["판정"].str.lower().map(binary)
    h["date"] = parse_dates(h["시작"]).dt.strftime("%Y-%m-%d")
    h = h.rename(columns={"환자번호":"patient_id", "항목":"risk_type", "판정출처":"label_source"})
    d = pd.read_csv(integrated, usecols=["patient_id", "timestamp", "split", "motion_index_mask"])
    d["date"] = pd.to_datetime(d.timestamp).dt.strftime("%Y-%m-%d")
    days = d.groupby(["patient_id", "date", "split"]).agg(
        measured_points=("timestamp", "size"), valid_motion_points=("motion_index_mask", "sum")).reset_index()
    matched = h.merge(days, on=["patient_id", "date"], how="inner", validate="many_to_one")
    confirmed = matched[matched["검토상태"].eq("확정") & matched.risk.isin([0, 1])].copy()
    key = ["patient_id", "date", "risk_type", "label_source"]
    conflicts = confirmed.groupby(key).risk.nunique().gt(1)
    if conflicts.any():
        raise ValueError("conflicting daily labels; review before deduplication")
    unique = confirmed.drop_duplicates(key)
    summary = unique.groupby(["split", "risk_type", "label_source", "risk"]).agg(
        judgments=("patient_id", "size"), patients=("patient_id", "nunique"),
        min_measured_points=("measured_points", "min"), max_measured_points=("measured_points", "max")).reset_index()
    summary.to_csv(output / "daily_label_support.csv", index=False)
    confirmed.to_csv(output / "daily_labels_private.csv", index=False)
    global_summary = h.groupby(["검토상태", "label_source", "risk"], dropna=False).size().reset_index(name="records")
    global_summary.to_csv(output / "label_source_counts.csv", index=False)
    receipt = dict(source_sha256=hashlib.sha256(legacy.read_bytes()).hexdigest(), source_records=len(h),
                   source_confirmed=int(h["검토상태"].eq("확정").sum()),
                   matched_confirmed_records=len(confirmed), matched_patients=int(confirmed.patient_id.nunique()),
                   matched_unique_item_judgments=len(unique),
                   date_semantics="same_patient_local_calendar_date_daily_label_assumption_from_user",
                   clinical_model_fitted=False, model_selection_uses_these_labels=False)
    (output / "label_audit.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2))
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--integrated", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit_labels(args.legacy, args.integrated, args.output)
