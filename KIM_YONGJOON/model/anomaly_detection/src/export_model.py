import argparse
import json
import shutil
from pathlib import Path


def export(benchmark, destination):
    frozen = json.loads((benchmark / "selection_frozen.json").read_text())
    chosen = frozen["chosen"]
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    for seed in chosen["seeds"]:
        name = f"{chosen['configuration']}_seed{seed}.joblib"
        shutil.copy2(benchmark / "models" / name, destination / name)
        files.append(name)
    config = dict(model=chosen["model"], configuration=chosen["configuration"], features=chosen["features"],
                  threshold=chosen["thresholds"]["background_05"], threshold_operator=">=", model_files=files,
                  output="review_candidate_only", clinical_risk_probability=False, window_length=30,
                  interval_seconds=60, minimum_observed=24, maximum_missing_run=2,
                  personal_history_minutes=60, personal_history_minimum_observed=24,
                  threshold_role="experimental_background_alarm_budget_5pct_not_clinical", risk_categories="not_assessed")
    (destination / "inference_config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark",required=True,type=Path)
    p.add_argument("--destination",required=True,type=Path)
    a=p.parse_args();export(a.benchmark,a.destination)
