#!/usr/bin/env python3
"""Synthetic contract tests for the melon randomized-complete-block report."""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from stats_melon_rcb import analyze_trials, recovery_ratio  # noqa: E402


def _rows():
    rows = []
    # P-C changes from -1 at the interpolation load to -3 at extrapolation.
    values = {
        "interp": {"added_g": 1000.0, "A": 10.0, "P": 7.0, "O": 6.0, "C": 8.0},
        "extra": {"added_g": 2500.0, "A": 14.0, "P": 8.0, "O": 7.0, "C": 11.0},
    }
    for load_id, spec in values.items():
        for block in (1, 2):
            block_shift = block * 100.0  # pairing must cancel this nuisance shift
            for condition in "APOC":
                rows.append({
                    "load_id": load_id,
                    "block": block,
                    "condition": condition,
                    "added_g": spec["added_g"],
                    "metric": spec[condition] + block_shift,
                    "status": "success",
                })
    # Failures must affect failure rates, but never successful metric contrasts.
    rows.extend([
        {"load_id": "interp", "block": 3, "condition": "P", "added_g": 1000,
         "metric": "", "status": "aborted"},
        {"load_id": "interp", "block": 3, "condition": "C", "added_g": 1000,
         "metric": "", "status": "success"},  # missing metric = failure
    ])
    return rows


def test_block_pairing_primary_information_value_and_interaction():
    report = analyze_trials(_rows(), metric="metric", training_max_added_g=2000.0,
                            bootstrap_samples=200, seed=7)

    assert report["contrasts"]["P-C"]["n_pairs"] == 4
    assert math.isclose(report["contrasts"]["P-C"]["mean_difference"], -2.0)
    assert math.isclose(report["contrasts"]["P-O"]["mean_difference"], 1.0)
    assert report["contrasts"]["P-O"]["label"] == "privileged-oracle information value"
    assert report["interaction"]["slope_per_kg"] < 0


def test_interpolation_extrapolation_and_aborted_failure_denominators():
    report = analyze_trials(_rows(), metric="metric", training_max_added_g=2000.0,
                            bootstrap_samples=50, seed=3)

    assert report["regimes"]["interpolation"]["load_ids"] == ["interp"]
    assert report["regimes"]["extrapolation"]["load_ids"] == ["extra"]
    assert report["regimes"]["interpolation"]["P-C"]["mean_difference"] == -1.0
    assert report["regimes"]["extrapolation"]["P-C"]["mean_difference"] == -3.0
    # P: four successful + one aborted. C: four successful + one metric-missing.
    assert report["failure_rates"]["P"] == {"failures": 1, "attempts": 5, "rate": 0.2}
    assert report["failure_rates"]["C"] == {"failures": 1, "attempts": 5, "rate": 0.2}


def test_recovery_ratio_rejects_zero_or_negative_baseline_denominator():
    assert math.isclose(recovery_ratio(a=10, p=7, c=5), 0.6)
    assert recovery_ratio(a=5, p=4, c=5) is None
    assert recovery_ratio(a=4, p=3, c=5) is None


if __name__ == "__main__":
    test_block_pairing_primary_information_value_and_interaction()
    test_interpolation_extrapolation_and_aborted_failure_denominators()
    test_recovery_ratio_rejects_zero_or_negative_baseline_denominator()
    print("PASS: melon RCB statistics")
