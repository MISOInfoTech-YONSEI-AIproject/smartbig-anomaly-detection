"""Invented single-minute observations for distribution-free checks."""
from datetime import datetime, timedelta, timezone
import math


def rows(features, count=75):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        item = dict(
            patient_id="DEMO",
            device_id="DEMO-A",
            sequence_id="S1",
            timestamp=(start + timedelta(minutes=i)).isoformat(),
            gateway_quality_raw="GOOD",
        )
        for j, n in enumerate(features):
            binary = n.startswith("posture") or n in ("presence", "exit_flag")
            item[n] = (
                int((i + j) % 4 == 0)
                if binary
                else round(math.sin(i * 0.2 + j) * 0.4 + 0.5, 4)
            )
            item[n + "_mask"] = int((i + j) % 17 != 0)
        if i == 12:
            item["gateway_quality_raw"] = "POOR"
            item["gateway_c05"] = -1
        if i == 21:
            for name in features:
                item[name + "_mask"] = 0
        yield item
