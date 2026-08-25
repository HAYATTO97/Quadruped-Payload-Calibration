#!/usr/bin/env python3
"""G2 uses independent load cycles and rejects frame/leakage shortcuts."""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from g2_analyze import analyze  # noqa: E402


def fixture(signal=2.0):
    rng = np.random.default_rng(7)
    rows = []
    for cycle in range(8):
        for label in (0, 1):
            x = rng.normal(0, .2, 29)
            x[10:16] += signal * label
            rows.append({"cycle": cycle, "label": label, "features": x,
                         "payload_mass": 100 * label, "trial_index": cycle})
    return rows


def main():
    good = analyze(fixture())
    assert good.passed, good
    assert good.balanced_accuracy >= .70 and good.permutation_p <= .05
    assert good.feature_names == tuple(f"p{i}" for i in range(29))
    assert abs(good.effects[10]) >= .8 and good.stable_signs[10] >= 6
    weak = analyze(fixture(signal=0.0))
    assert not weak.passed
    try:
        analyze(fixture()[:-1])
        raise AssertionError("incomplete paired cycle accepted")
    except ValueError as error:
        assert "cycle" in str(error)
    print("PASS: G2 observability gate")


if __name__ == "__main__":
    main()
