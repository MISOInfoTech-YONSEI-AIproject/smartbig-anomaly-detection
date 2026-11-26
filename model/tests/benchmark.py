"""Single-process CPU latency and peak resident memory on invented inputs."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch
from inference import CausalMTAD
from tests.fixtures import rows


def main():
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    detector = CausalMTAD()
    load_ms = (time.perf_counter() - start) * 1000
    latency = []
    for row in rows(detector.features, 600):
        start = time.perf_counter_ns()
        detector.step(row)
        latency.append((time.perf_counter_ns() - start) / 1e6)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    data = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        intraop_threads=1,
        timer="perf_counter_ns",
        unit="ms",
        model_load_ms=load_ms,
        first_step_ms=latency[0],
        stable_count=len(latency[60:]),
        stable_median_ms=statistics.median(latency[60:]),
        stable_p95_ms=float(np.percentile(latency[60:], 95)),
        peak_process_rss_mib=peak / (1024**2 if sys.platform == "darwin" else 1024),
    )
    serialized = json.dumps(data, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
