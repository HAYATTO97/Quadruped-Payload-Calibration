#!/usr/bin/env python3
"""Grouped G2 gate: can physical proprioception identify added load?"""

from dataclasses import dataclass
import argparse
import itertools
import json
import math
from typing import Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class G2Report:
    passed: bool
    balanced_accuracy: float
    permutation_p: float
    feature_names: Tuple[str, ...]
    effects: Tuple[float, ...]
    stable_signs: Tuple[int, ...]


def _matrix(rows):
    if len(rows) != 16:
        raise ValueError("G2 requires two windows in each of 8 cycles")
    cycles = np.array([int(r["cycle"]) for r in rows])
    labels = np.array([int(r["label"]) for r in rows])
    x = np.stack([np.asarray(r["features"], dtype=float) for r in rows])
    if x.shape != (16, 29) or not np.all(np.isfinite(x)):
        raise ValueError("features must be finite 16x29 physical proprioception")
    for cycle in range(8):
        if sorted(labels[cycles == cycle].tolist()) != [0, 1]:
            raise ValueError(f"cycle {cycle} is not an empty/full pair")
    return x, labels, cycles


def _loco_accuracy(x, labels, cycles):
    predicted, truth = [], []
    for held in range(8):
        train = cycles != held
        test = ~train
        scaler = StandardScaler().fit(x[train])
        model = LogisticRegression(
            penalty="l2", C=1.0, solver="liblinear", random_state=42)
        model.fit(scaler.transform(x[train]), labels[train])
        predicted.extend(model.predict(scaler.transform(x[test])).tolist())
        truth.extend(labels[test].tolist())
    return float(balanced_accuracy_score(truth, predicted))


def analyze(rows: Sequence[dict]) -> G2Report:
    x, labels, cycles = _matrix(rows)
    accuracy = _loco_accuracy(x, labels, cycles)
    null = []
    for swaps in itertools.product((0, 1), repeat=8):
        permuted = labels.copy()
        for cycle, swap in enumerate(swaps):
            if swap:
                permuted[cycles == cycle] = 1 - permuted[cycles == cycle]
        null.append(_loco_accuracy(x, permuted, cycles))
    p_value = (sum(score >= accuracy - 1e-12 for score in null) + 1) / (len(null) + 1)

    differences = np.empty((8, 29))
    for cycle in range(8):
        pair = x[cycles == cycle]
        pair_labels = labels[cycles == cycle]
        differences[cycle] = pair[pair_labels == 1][0] - pair[pair_labels == 0][0]
    sd = np.std(differences, axis=0, ddof=1)
    effects = np.divide(np.mean(differences, axis=0), sd,
                        out=np.full(29, math.inf), where=sd > 1e-12)
    correction = 1.0 - 3.0 / (4.0 * 8.0 - 5.0)
    effects *= correction
    directions = np.sign(effects)
    stable = np.sum(np.sign(differences) == directions, axis=0)
    feature_gate = any(abs(g) >= .8 and n >= 6
                       for g, n in zip(effects, stable))
    passed = accuracy >= .70 and p_value <= .05 and feature_gate
    return G2Report(
        passed, accuracy, float(p_value), tuple(f"p{i}" for i in range(29)),
        tuple(map(float, effects)), tuple(map(int, stable)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = json.load(open(args.windows, encoding="utf-8"))["windows"]
    report = analyze(rows)
    out = {
        "schema": "payload_rl.g2_report.v1", "passed": report.passed,
        "balanced_accuracy": report.balanced_accuracy,
        "permutation_p": report.permutation_p,
        "feature_names": list(report.feature_names), "effects": list(report.effects),
        "stable_signs": list(report.stable_signs), "source_windows": args.windows,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
