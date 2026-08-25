#!/usr/bin/env python3
"""Summarize LiDAR-wall stop trials by reference epoch (read-only)."""

import argparse
import csv
import math
import re
from collections import defaultdict

import numpy as np


def f(row, key):
    try: return float(row.get(key, "nan"))
    except (TypeError, ValueError): return float("nan")


def summarize(rows, target=1.5, tolerance=0.15):
    groups = defaultdict(list)
    for r in rows:
        if r.get("fsm_state") == "SS_FORWARD" and r.get("ref_epoch", ""):
            groups[int(float(r["ref_epoch"]))].append(r)
    out = []
    for epoch, rr in sorted(groups.items()):
        valid = [r for r in rr if int(f(r, "valid")) == 1 and math.isfinite(f(r, "x"))]
        if not valid: continue
        x = np.array([f(r, "x") for r in valid]); d = np.array([f(r, "d_lat") for r in valid])
        travel = x[0] - x
        slope = float(np.polyfit(travel, d, 1)[0] * 100) if np.ptp(travel) > 0.2 else math.nan
        rms = [f(r, k) for r in valid for k in ("rms0", "rms1") if math.isfinite(f(r, k))]
        label = next((r.get("fsm_label", "") for r in valid if r.get("fsm_label")), "")
        m = re.search(r"조건\s*([ABC])", label)
        out.append(dict(epoch=epoch, condition=m.group(1) if m else "-",
                        n=len(rr), valid_rate=len(valid)/len(rr), start_x=x[0], stop_x=x[-1],
                        travel=travel[-1], overshoot=target-x[-1],
                        dlat_bias=float(np.mean(d)), dlat_max=float(np.max(np.abs(d))),
                        dlat_end=float(np.mean(d[-min(5, len(d)):])), drift_cm_per_m=slope,
                        rms_median=float(np.median(rms)) if rms else math.nan,
                        passed=(abs(x[-1]-target) <= tolerance and len(valid)/len(rr) >= .9
                                and rms and np.median(rms) <= .05)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lidar_csv")
    ap.add_argument("--target", type=float, default=1.5)
    ap.add_argument("--tolerance", type=float, default=0.15)
    a = ap.parse_args()
    with open(a.lidar_csv, newline="") as fp: rows = list(csv.DictReader(fp))
    got = summarize(rows, a.target, a.tolerance)
    if not got:
        raise SystemExit("분석 가능한 SS_FORWARD/ref_epoch 행이 없다")
    print("epoch cond valid  start→stop  travel  overshoot  bias  max|d|  drift  RMS  판정")
    for r in got:
        print(f"{r['epoch']:>5} {r['condition']:>4} {r['valid_rate']*100:5.1f}%  "
              f"{r['start_x']:5.2f}→{r['stop_x']:5.2f}  {r['travel']:5.2f}m "
              f"{r['overshoot']*100:+6.1f}cm {r['dlat_bias']*100:+6.1f} "
              f"{r['dlat_max']*100:6.1f} {r['drift_cm_per_m']:+6.2f}cm/m "
              f"{r['rms_median']*100:5.2f}cm  {'PASS' if r['passed'] else 'FAIL'}")


if __name__ == "__main__": main()
