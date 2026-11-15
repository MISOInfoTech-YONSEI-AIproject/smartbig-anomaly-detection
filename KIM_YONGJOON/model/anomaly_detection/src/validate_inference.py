import argparse
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
from data import Sources, subset
from inference import MotionAnomalyDetector


def run(repository, model_directory, output):
    source = Sources(repository)
    batch = source.original("test")
    detector = MotionAnomalyDetector(model_directory)
    scores = np.mean([m.score(batch) for m in detector.models], axis=0)
    indices = [0, 1, 5, 17, 100, len(scores)-1]
    checks = []
    payload = None
    for i in indices:
        rows = source.rows(batch["row_ids"][i:i+1])
        patient = rows.patient_id.iloc[0]
        start = rows.timestamp.iloc[0]
        prior = source.df[(source.df.patient_id == patient) & (source.df.timestamp < start)
                          & (source.df.timestamp >= start-pd.Timedelta(minutes=60))].sort_values("timestamp")
        payload = dict(patient_id=patient, motion=np.nan_to_num(batch["motion"][i]).tolist(),
                       mask=batch["mask"][i].astype(int).tolist(), timestamps=[t.isoformat() for t in rows.timestamp])
        if len(prior):
            payload["history"] = dict(patient_id=patient, motion=prior.motion_index.fillna(0).tolist(),
                                      mask=prior.motion_index_mask.astype(int).tolist(),
                                      timestamps=[t.isoformat() for t in prior.timestamp])
        result = detector.predict(payload)
        assert np.isclose(result["anomaly_score"], scores[i], rtol=1e-8, atol=1e-8)
        assert result["clinical_risk"] is None
        checks.append({"check":f"batch_single_reproduction_{i}", "passed":True,
                       "score_difference":float(abs(result["anomaly_score"]-scores[i]))})
    empty = copy.deepcopy(payload)
    empty["mask"] = [0]*30
    assert detector.predict(empty)["anomaly_score"] is None
    checks.append({"check":"missing_window_abstention", "passed":True})
    few = copy.deepcopy(payload)
    few["mask"] = [1]*23+[0]*7
    assert detector.predict(few)["status"] == "insufficient_data"
    checks.append({"check":"sparse_window_abstention", "passed":True})
    for key, change in [
        ("irregular_time", lambda p:p["timestamps"].__setitem__(2, p["timestamps"][1])),
        ("invalid_mask", lambda p:p["mask"].__setitem__(0, 2)),
        ("nonfinite_observation", lambda p:(p["mask"].__setitem__(0,1),p["motion"].__setitem__(0,np.inf))),
        ("future_history", lambda p:p.update(history={"patient_id":p["patient_id"],"motion":[.1],"mask":[1],"timestamps":[p["timestamps"][0]]})),
        ("other_patient_history", lambda p:p.update(history={"patient_id":"other","motion":[.1],"mask":[1],"timestamps":[p["timestamps"][0]]})),
    ]:
        bad = copy.deepcopy(payload)
        change(bad)
        try:
            detector.predict(bad)
        except ValueError:
            checks.append({"check":key, "passed":True})
        else:
            raise AssertionError(key)
    example = dict(patient_id="synthetic_example", motion=[float(.15+.08*np.sin(i)) for i in range(30)],
                   mask=[1]*30, timestamps=pd.date_range("2026-01-01T00:00:00+09:00",periods=30,freq="min").astype(str).tolist())
    (model_directory.parent / "example_input.json").write_text(json.dumps(example, ensure_ascii=False,indent=2))
    receipt = {"checks":checks,"passed":len(checks),"synthetic_example":detector.predict(example),"risk_classification_tested":False}
    (output / "inference_validation.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False))
    print("inference checks passed",len(checks))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repository", required=True,type=Path)
    p.add_argument("--model-dir",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    run(a.repository,a.model_dir,a.output)
