"""Stream a UTF-8 CSV or synthetic example as one JSON result per line."""
import argparse
import csv
import json
import sys
from pathlib import Path
import torch
from .engine import CausalMTAD, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "examples/minutes.csv")
    parser.add_argument(
        "--policy",
        choices=("Val-p95", "Val-p98", "Val-p99", "Val-p99.5", "Val-Best-F1"),
        default="Val-p98",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = CausalMTAD(args.policy)
    with args.csv.open(encoding="utf-8-sig", newline="") as fh:
        for result in model.sequence(csv.DictReader(fh)):
            print(json.dumps(result, allow_nan=False), file=sys.stdout)


if __name__ == "__main__":
    main()
