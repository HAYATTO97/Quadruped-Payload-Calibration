#!/usr/bin/env python3
"""Block-aware statistics for the held-out melon A/P/O/C experiment.

Lower values of the selected metric are assumed to be better.  Metric contrasts
use only complete within-load blocks; failure rates always use every attempted
trial, including aborts and rows with missing/non-finite metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict
from typing import Iterable, Mapping, Optional


CONDITIONS = ("A", "P", "O", "C")


def _finite(value) -> Optional[float]:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _quantile(values, q: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def _bootstrap_mean_ci(values, samples: int, seed: int):
    if not values:
        return [None, None]
    if len(values) == 1 or samples <= 0:
        return [values[0], values[0]]
    rng = random.Random(seed)
    means = [statistics.fmean(rng.choice(values) for _ in values)
             for _ in range(samples)]
    return [_quantile(means, 0.025), _quantile(means, 0.975)]


def recovery_ratio(a: float, p: float, c: float) -> Optional[float]:
    """Return the A-to-C gap recovered by P, or None for invalid denominators."""
    denominator = float(a) - float(c)
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    value = (float(a) - float(p)) / denominator
    return value if math.isfinite(value) else None


def _effect_size_dz(differences):
    if len(differences) < 2:
        return None
    sd = statistics.stdev(differences)
    if sd == 0:
        mean = statistics.fmean(differences)
        return 0.0 if mean == 0 else math.copysign(math.inf, mean)
    return statistics.fmean(differences) / sd


def _linear_slope(xs, ys):
    if len(xs) < 2:
        return None
    xbar, ybar = statistics.fmean(xs), statistics.fmean(ys)
    denominator = sum((x - xbar) ** 2 for x in xs)
    if denominator <= 0:
        return None
    return sum((x - xbar) * (y - ybar) for x, y in zip(xs, ys)) / denominator


def analyze_trials(rows: Iterable[Mapping], *, metric: str = "d_lat_rms",
                   training_max_added_g: float, bootstrap_samples: int = 5000,
                   seed: int = 42):
    """Create a JSON-serializable A/P/O/C randomized-block report."""
    attempts = {condition: 0 for condition in CONDITIONS}
    failures = {condition: 0 for condition in CONDITIONS}
    successful = []
    load_added = {}

    for order, source in enumerate(rows):
        row = dict(source)
        condition = str(row.get("condition", "")).strip().upper()
        if condition not in CONDITIONS:
            continue
        attempts[condition] += 1
        value = _finite(row.get(metric))
        status = str(row.get("status", row.get("reason", "success"))).lower()
        ok = status in {"success", "ok", "completed", "lidar_stop_success"} and value is not None
        if not ok:
            failures[condition] += 1
            continue
        load_id = str(row.get("load_id", "")).strip()
        block_value = row.get("block", row.get("block_idx"))
        try:
            block = int(block_value)
        except (TypeError, ValueError):
            continue
        added_g = _finite(row.get("added_g"))
        if not load_id or added_g is None:
            continue
        if load_id in load_added and not math.isclose(load_added[load_id], added_g, abs_tol=1e-6):
            raise ValueError(f"inconsistent added_g for load {load_id}")
        load_added[load_id] = added_g
        successful.append((load_id, block, condition, value, added_g, order))

    cells = defaultdict(list)
    for load_id, block, condition, value, added_g, order in successful:
        cells[(load_id, block, condition)].append(value)
    cell_mean = {key: statistics.fmean(values) for key, values in cells.items()}
    block_keys = sorted({(load_id, block) for load_id, block, *_ in successful})

    def contrast(left, right, label, allowed_loads=None):
        paired = []
        for key in block_keys:
            if allowed_loads is not None and key[0] not in allowed_loads:
                continue
            lkey, rkey = (*key, left), (*key, right)
            if lkey in cell_mean and rkey in cell_mean:
                paired.append(cell_mean[lkey] - cell_mean[rkey])
        mean = statistics.fmean(paired) if paired else None
        return {
            "label": label,
            "n_pairs": len(paired),
            "mean_difference": mean,
            "ci95": _bootstrap_mean_ci(paired, bootstrap_samples, seed),
            "paired_effect_dz": _effect_size_dz(paired),
        }

    pc = contrast("P", "C", "primary pooled-minus-SAC contrast")
    po = contrast("P", "O", "privileged-oracle information value")

    interaction_x, interaction_y = [], []
    recovery = []
    for load_id, block in block_keys:
        pkey, ckey = (load_id, block, "P"), (load_id, block, "C")
        if pkey in cell_mean and ckey in cell_mean:
            interaction_x.append(load_added[load_id] / 1000.0)
            interaction_y.append(cell_mean[pkey] - cell_mean[ckey])
        akey, okey = (load_id, block, "A"), (load_id, block, "O")
        if akey in cell_mean and pkey in cell_mean and ckey in cell_mean:
            ratio = recovery_ratio(cell_mean[akey], cell_mean[pkey], cell_mean[ckey])
            if ratio is not None:
                recovery.append(ratio)

    per_load_condition = {}
    for load_id in sorted(load_added):
        per_load_condition[load_id] = {}
        for condition in CONDITIONS:
            values = [value for lid, _, cond, value, _, _ in successful
                      if lid == load_id and cond == condition]
            per_load_condition[load_id][condition] = {
                "n_success": len(values),
                "mean": statistics.fmean(values) if values else None,
            }

    interpolation = sorted(load_id for load_id, added in load_added.items()
                           if added <= training_max_added_g)
    extrapolation = sorted(load_id for load_id, added in load_added.items()
                           if added > training_max_added_g)
    failure_rates = {
        condition: {
            "failures": failures[condition],
            "attempts": attempts[condition],
            "rate": failures[condition] / attempts[condition] if attempts[condition] else None,
        }
        for condition in CONDITIONS
    }
    return {
        "metric": metric,
        "metric_direction": "lower_is_better",
        "tables": {"load_by_condition": per_load_condition},
        "contrasts": {"P-C": pc, "P-O": po},
        "interaction": {
            "definition": "slope of paired (P-C) difference over added payload kg",
            "n_pairs": len(interaction_y),
            "slope_per_kg": _linear_slope(interaction_x, interaction_y),
        },
        "regimes": {
            "interpolation": {
                "load_ids": interpolation,
                "P-C": contrast("P", "C", "interpolation P-C", set(interpolation)),
            },
            "extrapolation": {
                "load_ids": extrapolation,
                "P-C": contrast("P", "C", "extrapolation P-C", set(extrapolation)),
            },
        },
        "recovery_ratio": {
            "definition": "(A-P)/(A-C); omitted when A-C <= 0",
            "n_valid_blocks": len(recovery),
            "mean": statistics.fmean(recovery) if recovery else None,
            "ci95": _bootstrap_mean_ci(recovery, bootstrap_samples, seed + 1),
        },
        "failure_rates": failure_rates,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--metric", default="d_lat_rms")
    parser.add_argument("--training-max-added-g", required=True, type=float)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    with open(args.csv_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    report = analyze_trials(rows, metric=args.metric,
                            training_max_added_g=args.training_max_added_g,
                            bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
