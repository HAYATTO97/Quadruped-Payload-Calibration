#!/usr/bin/env python3
"""Stationary FSM의 LiDAR 감속→zero Twist→최종 계측 연결 시험."""

import math
import inspect
import re
import sys
from pathlib import Path

import numpy as np


PKG = Path(__file__).resolve().parents[2] / "payload_rl"
sys.path.insert(0, str(PKG))

import payload_rl.lidar_wall_guard as lidar_guard  # noqa: E402
from payload_rl.lidar_wall_guard import (  # noqa: E402
    LidarSettleDecision, LidarWallConfig, LidarWallDecision, LidarWallGuard,
    LidarWallSnapshot,
)
from payload_rl.stationary_fsm import (  # noqa: E402
    SS_FORWARD, SS_WAIT_RETURN, StationarySession,
)


class Logger:
    def info(self, *_): pass
    def warn(self, *_): pass
    def error(self, *_): pass
    def debug(self, *_): pass


class MarkerTracker:
    def stop_collecting(self): pass
    def flush_frame_log(self, *_args, **_kwargs): pass


class FakeNode:
    # 2026-08-25 배선: 노드가 시행별 검열 원장을 기록한다.
    #   이 fake 는 호출만 모아둔다 (원장 파일은 쓰지 않는다).
    def record_attempt(self, outcome, *, trial_idx=0, condition=None,
                       commanded=None, apply_ok=None, note=""):
        self.attempts = getattr(self, "attempts", [])
        self.attempts.append((outcome, trial_idx, note))

    def ensure_collection_provenance(self):
        return ""

    def action_schedule_provenance(self):
        return {}

    def __init__(self):
        self.params = {
            "ss_lidar_slow_lin_x": 0.1,
            "ss_lidar_stop_distance_m": 1.5,
            "ss_lidar_final_min_distance_m": 1.0,
            "ss_lidar_final_max_distance_m": 2.0,
            "ss_lidar_max_age_sec": 0.5,
            "ss_lidar_settle_min_sec": 3.0,
            "ss_lidar_settle_window_sec": 1.0,
            "ss_lidar_settle_max_span_m": 0.06,
            "ss_lidar_settle_timeout_sec": 7.0,
            "ss_lidar_dlat_limit_m": 0.5,
            "ss_lidar_max_wall_rms_m": 0.05,
            "ss_lidar_frozen_confirm_frames": 5,
            "ss_lidar_control_profile": "brake_v3",
            "ss_post_forward_settle_sec": 0.5,
            "ss_min_frames_forward": 14,
            "ss_eval_schedule": "",
            "ss_expc_protocol": "",
            "ss_eval_condition": "A",
            "ss_warmup_trials": 0,
            "ss_eval_offsets_a": [0.0, 0.0, 8.0],
            "ss_eval_offsets_b": [0.0, -0.02, 8.0],
            "ss_reset_offset_each_trial": False,
            "eval_mode": True,
        }
        self.events = []
        self.speeds = []
        self.stop_calls = 0
        self.destroyed = []
        self.stats = []
        self.fail_stats = False
        self.bag_alive = True
        self.marker_tracker = MarkerTracker()
        self._marker_frames_csv = "/tmp/not-written.csv"
        self._trial_uid = 7
        self._episode_step = 0
        self._clock_now = 15.5
        self.snapshot = LidarWallSnapshot(
            15.4, True, 1.51, 0.12, 3, 0.01, 0.02,
            yaw_deg=8.5, yaw_room_deg=-157.6)

    def _p(self, name): return self.params[name]
    def get_logger(self): return Logger()
    def _start_twist(self, speed): self.speeds.append(speed)
    def _stop_twist(self): self.stop_calls += 1
    def _log_event(self, event, detail, **_kwargs): self.events.append((event, detail))
    def destroy_timer(self, timer): self.destroyed.append(timer)
    def _write_stats(self, **kwargs):
        if self.fail_stats:
            raise OSError("disk full")
        self.stats.append(kwargs)
    def _lidar_snapshot(self):
        return self.snapshot
    def _rosbag_alive(self): return self.bag_alive
    def get_clock(self):
        now = self._clock_now
        return type("Clock", (), {
            "now": lambda _self: type("Now", (), {
                "nanoseconds": int(now * 1e9)})()})()


class FixedMonitor:
    def __init__(self, decision): self.decision = decision
    def update(self, _snapshot, _now): return self.decision


def session():
    node = FakeNode()
    s = StationarySession(node)
    s._state = SS_FORWARD
    s._lidar_phase = "forward"
    s._forward_poll_timer = object()
    s._forward_start_fwd = 4.1
    s._forward_motion_start_wall_time = 1234.5
    s._trial_idx = 1
    s._condition = "A"
    s._block_idx = -1
    s._is_warmup = False
    s._prev_raw_obs = np.zeros(32, dtype=np.float32)
    s._lidar_initial_yaw_deg = 12.0
    s._lidar_initial_dlat = 0.02
    s._lidar_wall_guard = type(
        "Guard", (), {"ref_epoch": 3, "departure_theta_deg": 5.3})()
    return s, node


def test_slow_then_stop_keeps_timer_alive_for_braking_monitor():
    s, node = session()
    slow = LidarWallDecision("slow", "lidar_slow_distance", 2.49, 1.61)
    assert s._handle_lidar_decision(slow, now=10.0)
    assert node.speeds == [0.1]
    assert any(e == "SS_LIDAR_SLOW" for e, _ in node.events)

    stop = LidarWallDecision("finish", "lidar_stop_confirmed", 1.68, 2.42)
    assert s._handle_lidar_decision(stop, now=12.0)
    assert node.stop_calls == 1
    assert s._lidar_phase == "braking"
    assert node.destroyed == []  # endpoint 안정화까지 같은 timer가 계속 돈다.
    assert any(e == "SS_TWIST_STOP" and "zero=1" in d for e, d in node.events)


def test_marker_matched_finish_uses_half_second_endpoint_not_braking_monitor():
    s, node = session()
    node.params["ss_lidar_control_profile"] = "marker_matched_v1"
    node.snapshot = LidarWallSnapshot(
        15.4, True, 1.47, 0.12, 3, 0.01, 0.02,
        yaw_deg=8.5, yaw_room_deg=-157.6)
    c = LidarWallConfig(
        expected_start_m=4.1, stop_distance_m=1.5,
        start_tolerance_m=0.5, max_age_sec=0.5,
        invalid_grace_sec=1.0, stop_confirm_frames=3,
        max_step_m=0.5, dlat_limit_m=0.5, dlat_confirm_frames=3,
        backup_margin_m=0.3, max_wall_rms_m=0.05,
        control_profile="marker_matched_v1")
    g = LidarWallGuard(c)
    start = LidarWallSnapshot(
        12.0, True, 4.1, 0.02, 3, 0.01, 0.02,
        yaw_deg=12.0, yaw_room_deg=-157.6)
    assert g.start(start, now=12.0).action == "continue"
    s._lidar_wall_guard = g
    s._lidar_initial_yaw_deg = 12.0
    s._lidar_initial_dlat = 0.02
    s._ref_refreshed = True
    s._ref_n_frames = 5
    s._lidar_trajectory = lidar_guard.LidarTrajectoryAccumulator(g)
    for i in range(14):
        t = 12.1 + i * 0.2
        s._lidar_trajectory.add(LidarWallSnapshot(
            t, True, 3.9 - i * 0.17, 0.02 + i * 0.005, 3,
            0.01, 0.02, yaw_deg=12.0, yaw_room_deg=-157.6))

    module_time = __import__("payload_rl.stationary_fsm", fromlist=["time"]).time
    original_sleep = module_time.sleep
    sleeps = []
    module_time.sleep = lambda seconds: sleeps.append(seconds)
    try:
        stop = LidarWallDecision(
            "finish", "lidar_marker_stop_threshold", 1.49, 2.61)
        assert s._handle_lidar_decision(stop, now=15.3)
    finally:
        module_time.sleep = original_sleep

    assert sleeps == [0.5]
    assert node.stop_calls == 1
    assert s._state == SS_WAIT_RETURN
    assert s._lidar_settle_monitor is None
    assert node.stats[-1]["reason"] == "lidar_stop_success"
    assert node.stats[-1]["ref_refreshed"] is True
    assert node.stats[-1]["ref_n_frames"] == 5
    assert node.stats[-1]["d_lat_rms"] > 0.0


def test_final_success_records_departure_line_errors_then_waits_return():
    s, node = session()
    s._lidar_phase = "braking"
    s._lidar_stop_command = LidarWallDecision(
        "finish", "lidar_stop_confirmed", 1.68, 2.42)
    result = LidarSettleDecision(
        "success", "settled_safe", x=1.51, d_lat=0.12,
        heading_error_deg=-3.5, duration=3.4, stable_span_m=0.02)
    s._lidar_settle_monitor = FixedMonitor(result)
    s._poll_lidar_braking(now=15.4)

    assert s._state == SS_WAIT_RETURN
    assert node.destroyed and node.stop_calls == 0  # zero Twist는 braking 진입 때 한 번뿐
    assert node.stats[-1]["reason"] == "lidar_stop_success"
    assert node.stats[-1]["lidar_stop_command_x"] == 1.68
    assert node.stats[-1]["lidar_final_x"] == 1.51
    assert node.stats[-1]["lidar_final_dlat"] == 0.12
    assert node.stats[-1]["lidar_heading_error_deg"] == -3.5
    assert node.stats[-1]["lidar_start_x"] == 4.1
    assert node.stats[-1]["lidar_start_dlat"] == 0.02
    assert node.stats[-1]["lidar_start_yaw_deg"] == 12.0
    assert node.stats[-1]["lidar_forward_start_t"] == 1234.5
    assert node.stats[-1]["lidar_final_t"] == 15.4
    assert any(e == "SS_LIDAR_FINAL_PASS" for e, _ in node.events)


def test_forward_timeout_clock_starts_at_actual_twist_not_trial_start(monkeypatch=None):
    s, _ = session()
    s._trial_start_time = 1.0
    s._forward_motion_start_monotonic = 95.0
    original = __import__("payload_rl.stationary_fsm", fromlist=["time"]).time.monotonic
    module_time = __import__("payload_rl.stationary_fsm", fromlist=["time"]).time
    module_time.monotonic = lambda: 100.0
    try:
        assert s._forward_elapsed_sec() == 5.0
    finally:
        module_time.monotonic = original


def test_stats_write_failure_does_not_consume_official_schedule_slot():
    s, node = session()
    node.params["ss_eval_schedule"] = "A"
    node.fail_stats = True
    s._lidar_stop_command = LidarWallDecision(
        "finish", "lidar_stop_confirmed", 1.68, 2.42)
    result = LidarSettleDecision(
        "success", "settled_safe", x=1.51, d_lat=0.12,
        heading_error_deg=-3.5, duration=3.4, stable_span_m=0.02)
    s._finish_lidar_trial(result)
    assert s._sched_pos == 0


def test_motion_evidence_gate_blocks_when_recorder_died_during_prep():
    s, node = session()
    node.bag_alive = False
    assert not s._motion_evidence_ready()
    assert s._state == SS_WAIT_RETURN
    assert any(e == "SS_ROSBAG_BLOCK" for e, _ in node.events)


def test_each_forward_twist_uses_immediate_evidence_gate_helper():
    src = inspect.getsource(StationarySession._begin_forward)
    assert src.count("_start_forward_twist_if_evidence(lin_x)") == 2
    assert not re.search(r"self\.node\._start_twist\(lin_x\)", src)


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
