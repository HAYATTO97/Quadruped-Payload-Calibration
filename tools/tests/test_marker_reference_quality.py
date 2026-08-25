#!/usr/bin/env python3
"""Hardware-free contract tests for the Marker reference-quality gate."""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.marker_reference_quality import (  # noqa: E402
    build_quality_report,
    robust_reference,
)


def _heading(deg):
    rad = np.radians(deg)
    return np.column_stack((np.sin(rad), np.zeros(len(rad)), np.cos(rad)))


def main():
    # Stable 8 m pose: four independent five-frame windows stay well inside gate.
    jitter = np.tile(np.array([-0.0010, -0.0005, 0.0, 0.0005, 0.0010]), 4)
    pos = np.column_stack((jitter, np.zeros(20), -8.0 + 0.2 * jitter))
    hdg = _heading(jitter * 10.0)
    good = build_quality_report(
        pos, hdg, processed_frames=22, detected_frames=20)
    assert good["pass"], good["checks"]
    assert good["summary"]["n_windows"] == 4

    # Historical failure shape: alternating five-frame references disagree in
    # p0 and heading; the projected 6.5 m line and heading gates must both fail.
    pos_bad = np.vstack((
        np.tile([-0.2515, 0.0, -7.91], (5, 1)),
        np.tile([-0.0447, 0.0, -7.91], (5, 1)),
        np.tile([-0.2515, 0.0, -7.91], (5, 1)),
        np.tile([-0.0447, 0.0, -7.91], (5, 1)),
    ))
    hdg_bad = _heading(np.array([2.456] * 5 + [0.959] * 5
                                + [2.456] * 5 + [0.959] * 5))
    bad = build_quality_report(
        pos_bad, hdg_bad, processed_frames=20, detected_frames=20)
    assert not bad["pass"]
    assert not bad["checks"]["heading_repeatability"]
    assert not bad["checks"]["endpoint_repeatability"]

    # Detection-rate failure remains independent from geometric stability.
    low_detection = build_quality_report(
        pos, hdg, processed_frames=40, detected_frames=20)
    assert not low_detection["pass"]
    assert not low_detection["checks"]["detection_rate"]

    # A single gross position flip is removed by the same MAD rule as runtime.
    pos_flip = np.vstack((pos[:5], [[3.0, 0.0, -5.0]]))
    hdg_flip = np.vstack((hdg[:5], [[1.0, 0.0, 0.0]]))
    p0, _, used = robust_reference(pos_flip, hdg_flip)
    assert used == 5
    assert abs(float(p0[0])) < 0.002

    print("PASS: Marker reference quality stable/fail/detection/outlier contracts")


if __name__ == "__main__":
    main()
