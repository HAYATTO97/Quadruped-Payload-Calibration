#!/usr/bin/env python3
"""Marker 전진 안전 판정의 원자 스냅샷과 settle fallback 회귀 테스트."""

import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.marker_tracker import MarkerReferenceLineTracker  # noqa: E402
from payload_rl.stationary_fsm import SS_MEASURE, StationarySession  # noqa: E402


def _tracker_with_reference() -> MarkerReferenceLineTracker:
    tracker = MarkerReferenceLineTracker(detection_max_age_sec=1.0)
    with tracker._lock:
        tracker._ref_set = True
        tracker._ref_p0 = np.array([0.0, 0.0])
        tracker._ref_h0 = np.array([0.0, 1.0])
    return tracker


def test_motion_snapshot_returns_one_frame_values():
    tracker = _tracker_with_reference()
    det_t = time.time()
    with tracker._lock:
        tracker._last_detection_time = det_t
        tracker._last_pos_marker = np.array([-0.52, 0.0, 1.40])

    snap = tracker.get_current_motion_snapshot()

    assert snap["detection_time"] == det_t
    assert 0.0 <= snap["age_sec"] < 1.0
    assert np.isclose(snap["d_lateral"], 0.52)
    assert np.isclose(snap["forward_dist"], 1.40)
    assert np.isclose(snap["distance_m"], np.hypot(0.52, 1.40))


def test_forward_metrics_count_consecutive_frames_in_original_order():
    tracker = _tracker_with_reference()
    # d_lat = -x for h0=[0, 1]. A below-limit frame splits the two runs.
    d_lats = [0.51, 0.55, 0.20, -0.60, -0.70, -0.80]
    with tracker._lock:
        tracker._collecting = True
        tracker._collect_pos_list = [
            np.array([-d, 0.0, 0.2 * i]) for i, d in enumerate(d_lats)
        ]
        tracker._collect_heading_list = [
            np.array([0.0, 0.0, 1.0]) for _ in d_lats
        ]

    metrics = tracker.get_forward_phase_metrics(max_d_lateral_m=0.5)

    assert metrics["n_used"] == len(d_lats)
    assert metrics["max_consecutive_over_limit"] == 3


class _Logger:
    def __init__(self):
        self.lines = []

    def warn(self, message):
        self.lines.append(("warn", message))

    def info(self, message):
        self.lines.append(("info", message))

    def error(self, message):
        self.lines.append(("error", message))


class _MetricsTracker:
    def __init__(self, max_run):
        self.max_run = max_run
        self.limit_arg = None

    def get_forward_phase_metrics(self, max_d_lateral_m=None):
        self.limit_arg = max_d_lateral_m
        return {
            "n_used": 6,
            "mean_abs": 0.40,
            "rms": 0.45,
            "max_abs": 0.80,
            "bias": 0.10,
            "sd": 0.20,
            "fwd_mean": 0.50,
            "dist_mean": 1.50,
            "span_m": 1.00,
            "drift_cm_per_m": 1.0,
            "resid_sd": 0.02,
            "d_lat_end": 0.60,
            "max_consecutive_over_limit": self.max_run,
        }


class _Node:
    def __init__(self, max_run):
        self.marker_tracker = _MetricsTracker(max_run)
        self.logger = _Logger()
        self.events = []
        self.stop_calls = 0
        self.params = {
            "ss_post_forward_settle_sec": 0.0,
            "max_d_lateral_m": 0.5,
            "ss_dlat_limit_consec_frames": 3,
            "ss_min_frames_forward": 3,
        }

    def _p(self, name):
        return self.params[name]

    def _stop_twist(self):
        self.stop_calls += 1

    def get_logger(self):
        return self.logger

    def _log_event(self, event, message, **_kwargs):
        self.events.append((event, message))


def _session_for_finish(max_run):
    node = _Node(max_run)
    session = StationarySession.__new__(StationarySession)
    session.node = node
    session._forward_poll_timer = None
    session._trial_idx = 7
    session._fwd_metrics = None
    session.aborts = []
    session.measures = []
    session._abort_forward_with_penalty = lambda reason, d_lat, **kwargs: (
        session.aborts.append((reason, d_lat, kwargs)))
    session._do_measure = lambda *args: session.measures.append(args)
    return session, node


def test_settle_three_frame_limit_run_blocks_success_transition():
    session, node = _session_for_finish(max_run=3)

    session._forward_finish(traveled=1.0)

    assert node.stop_calls == 1
    assert node.marker_tracker.limit_arg == 0.5
    assert session.measures == []
    assert session.aborts == [
        ("d_lateral_limit", 0.80, {"twist_already_stopped": True})
    ]
    assert any(event == "SS_DLAT_SETTLE_ABORT" for event, _ in node.events)


def test_settle_two_frame_limit_run_keeps_normal_measure_path():
    session, _node = _session_for_finish(max_run=2)

    session._forward_finish(traveled=1.0)

    assert session.aborts == []
    assert len(session.measures) == 1
    assert session._state == SS_MEASURE
