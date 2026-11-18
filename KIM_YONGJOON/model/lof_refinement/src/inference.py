import argparse
import json
from pathlib import Path

import joblib
from refinement_core import score_payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--policy", required=True, choices=["alarm_01", "alarm_05", "alarm_10", "alarm_20", "balanced"])
    args = parser.parse_args()
    result = score_payload(joblib.load(args.model), json.loads(args.input.read_text()), args.policy)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
