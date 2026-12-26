"""Summarize paired scene means. Each scene has the same weight, independent of its camera count."""

import csv
from collections import Counter
import math
from pathlib import Path
from statistics import mean


def summarize(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or len({r["scene"] for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty scene identifiers")
    for row in rows:
        if any(not math.isfinite(float(v)) for k, v in row.items() if k != "scene" and v != ""):
            raise ValueError(row["scene"])
    print("Scenes by split", Counter(row["scene"].rsplit("-", 1)[0] for row in rows))
    print("RGB-D views per method", 20 * sum(int(r["cameras"]) for r in rows))
    print("group n | native/t3/t4 ms | t3/t4 SSIM | t3/t4 depth mm | t3/t4 MAE | t3/t4 >10mm | native/t3/t4 first ms")
    for group in [*sorted({r["scene"].split("-")[0] for r in rows}), "all"]:
        subset = [r for r in rows if group == "all" or r["scene"].startswith(group + "-")]
        print(group, len(subset), end="")
        for metric in ("ms", "ssim", "depth_mm", "mae", "badz10mm", "first_ms"):
            modes = ("native", "t3", "t4") if metric.endswith("ms") else ("t3", "t4")
            values = [mean(float(r[f"{m}_{metric}"]) for r in subset) for m in modes]
            print(" |", "/".join(f"{v:.6f}" for v in values), end="")
        print()
    print("CPU warning counts", [sum(int(r[m + "_cpu_warning"]) for r in rows) for m in ("t3", "t4")])
    print("T4 mask agreement", mean(float(r["t4_seg"]) for r in rows if r["t4_seg"]))
    print("T4 faster than T3", sum(float(r["t4_ms"]) < float(r["t3_ms"]) for r in rows))
    print("SSIM losses > 0.001", [r["scene"] for r in rows if float(r["t4_ssim"]) < float(r["t3_ssim"]) - .001])
    print("Worst T4 depth MAE", max((float(r["t4_depth_mm"]), r["scene"]) for r in rows))


if __name__ == "__main__":
    summarize(Path(__file__).with_name("t4-gl8.csv"))
