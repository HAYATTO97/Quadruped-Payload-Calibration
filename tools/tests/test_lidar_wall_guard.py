#!/usr/bin/env python3
"""LiDAR 정면 벽 종료 판단기의 안전 계약 회귀 테스트."""

import math
import sys
from pathlib import Path


PKG = Path(__file__).resolve().parents[2] / "payload_rl"
sys.path.insert(0, str(PKG))

import payload_rl.lidar_wall_guard as lidar_guard  # noqa: E402
from payload_rl.lidar_wall_guard import (  # noqa: E402
    LidarWallConfig, LidarWallGuard, LidarWallSnapshot, snapshot_from_state,
)


def snap(t, x=4.0, dlat=0.0, epoch=1, valid=True, yaw=0.0,
         rms_front=0.02, rms_side=0.02):
    return LidarWallSnapshot(
        recv_time=t, valid=valid, x=x, d_lat=dlat, ref_epoch=epoch,
        rms_front=rms_front, rms_side=rms_side, yaw_deg=yaw)


def cfg(**kw):
    base = dict(expected_start_m=4.0, stop_distance_m=1.5,
                start_tolerance_m=0.5, max_age_sec=0.5,
                invalid_grace_sec=1.0, stop_confirm_frames=3,
                max_step_m=0.5, dlat_limit_m=0.5,
                dlat_confirm_frames=3, backup_margin_m=0.3,
                max_wall_rms_m=0.05,
                slow_distance_m=2.5, stop_lead_m=0.2,
                wall_rms_confirm_frames=3)
    base.update(kw)
    return LidarWallConfig(**base)


def test_marker_matched_profile_stops_at_single_1p5m_sample_without_slowing():
    """Regression: official LiDAR motion must not retain brake_v3 trajectory changes."""
    g = LidarWallGuard(cfg(control_profile="marker_matched_v1"))
    assert g.start(snap(0.0), now=0.0).action == "continue"
    for t, x in ((0.2, 3.6), (0.4, 3.2), (0.6, 2.8), (0.8, 2.49),
                 (1.0, 2.0), (1.2, 1.50)):
        assert g.update(snap(t, x=x), now=t).reason == "forward"
    d = g.update(snap(1.4, x=1.49), now=1.4)
    assert (d.action, d.reason, d.x) == (
        "finish", "lidar_marker_stop_threshold", 1.49)


def test_lidar_reference_uses_five_unique_post_walk_samples_and_one_epoch():
    samples = [
        LidarWallSnapshot(
            recv_time=10.0 + i * 0.2, valid=True,
            x=4.02 - i * 0.01, d_lat=-0.02 + i * 0.01,
            ref_epoch=7, rms_front=0.01, rms_side=0.02,
            yaw_deg=-1.0 + i * 0.5, yaw_room_deg=-158.6 + i * 0.5)
        for i in range(5)
    ]
    estimate = lidar_guard.aggregate_lidar_reference(samples, min_frames=5)
    assert estimate is not None and estimate.n_frames == 5
    assert abs(estimate.snapshot.x - 4.0) < 1e-12
    assert abs(estimate.snapshot.d_lat) < 1e-12
    assert abs(estimate.snapshot.yaw_deg) < 1e-12
    assert estimate.snapshot.ref_epoch == 7

    # A room-node reference reset during baseline collection invalidates the line.
    mixed = samples[:-1] + [LidarWallSnapshot(
        **{**samples[-1].__dict__, "ref_epoch": 8})]
    assert lidar_guard.aggregate_lidar_reference(mixed, min_frames=5) is None
    # Re-reading one cached room-state sample cannot fill the five-frame gate.
    assert lidar_guard.aggregate_lidar_reference(
        [samples[0]] * 5, min_frames=5) is None


def test_lidar_trajectory_metrics_match_marker_metric_definitions():
    g = LidarWallGuard(cfg(control_profile="marker_matched_v1"))
    start = LidarWallSnapshot(
        recv_time=0.0, valid=True, x=4.0, d_lat=0.0, ref_epoch=7,
        rms_front=0.01, rms_side=0.01, yaw_deg=0.0,
        yaw_room_deg=-157.6)
    assert g.start(start, now=0.0).action == "continue"
    acc = lidar_guard.LidarTrajectoryAccumulator(g)
    for t, x, dlat in ((0.2, 3.5, 0.05), (0.4, 3.0, 0.10),
                       (0.6, 2.5, 0.15)):
        assert acc.add(LidarWallSnapshot(
            recv_time=t, valid=True, x=x, d_lat=dlat, ref_epoch=7,
            rms_front=0.01, rms_side=0.01, yaw_deg=0.0,
            yaw_room_deg=-157.6))
    m = acc.metrics()
    assert m["n_used"] == 3
    assert abs(m["mean_abs"] - 0.10) < 1e-12
    assert abs(m["rms"] - math.sqrt(0.035 / 3.0)) < 1e-12
    assert abs(m["drift_cm_per_m"] - 10.0) < 1e-10
    assert abs(m["d_lat_end"] - 0.15) < 1e-12
    assert abs(m["span_m"] - 1.0) < 1e-12


def test_start_gate_rejects_wrong_distance_and_bad_wall_fit():
    g = LidarWallGuard(cfg())
    assert g.start(snap(10.0, x=4.4), now=10.1).action == "continue"

    g = LidarWallGuard(cfg())
    d = g.start(snap(10.0, x=5.0), now=10.1)
    assert (d.action, d.reason) == ("abort", "start_distance")

    g = LidarWallGuard(cfg())
    d = g.start(snap(10.0, rms_side=0.08), now=10.1)
    assert (d.action, d.reason) == ("abort", "wall_fit_rms")


def test_start_gate_rejects_nonfinite_heading_or_wall_rms():
    for bad in (dict(yaw=float("nan")), dict(rms_front=float("nan")),
                dict(rms_side=float("nan"))):
        d = LidarWallGuard(cfg()).start(snap(10.0, **bad), now=10.1)
        assert (d.action, d.reason) == ("abort", "lidar_nonfinite")


def test_slow_once_and_stop_requires_three_distinct_sensor_frames():
    g = LidarWallGuard(cfg())
    assert g.start(snap(0.0), now=0.0).action == "continue"
    for i, x in enumerate((3.6, 3.2, 2.8), start=1):
        assert g.update(snap(i * 0.2, x=x), now=i * 0.2).action == "continue"
    d = g.update(snap(0.8, x=2.5), now=0.8)
    assert (d.action, d.reason) == ("slow", "lidar_slow_distance")
    # 감속 이벤트는 한 번만 낸다.
    assert g.update(snap(1.0, x=2.4), now=1.0).action == "continue"
    assert g.update(snap(1.2, x=2.0), now=1.2).action == "continue"

    # 명령 임계는 목표 1.5m + lead 0.2m. 같은 센서 표본을 poll 여러 번 읽어도
    # 연속 3프레임을 채울 수 없다.
    first = snap(1.4, x=1.69)
    assert g.update(first, now=1.4).action == "continue"
    assert g.update(first, now=1.45).action == "continue"
    assert g.update(first, now=1.49).action == "continue"
    assert g.update(snap(1.6, x=1.68), now=1.6).action == "continue"
    d = g.update(snap(1.8, x=1.67), now=1.8)
    assert (d.action, d.reason) == ("finish", "lidar_stop_confirmed")


def test_wall_rms_requires_three_distinct_bad_frames_and_recovers():
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    bad = snap(0.2, x=3.9, rms_front=0.051)
    assert g.update(bad, now=0.2).reason == "wall_fit_rms_grace"
    assert g.update(bad, now=0.25).action == "continue"
    assert g.update(snap(0.4, x=3.8), now=0.4).reason == "forward"
    assert g.update(snap(0.6, x=3.7, rms_front=0.06), now=0.6).action == "continue"
    assert g.update(snap(0.8, x=3.6, rms_front=0.06), now=0.8).action == "continue"
    d = g.update(snap(1.0, x=3.5, rms_front=0.06), now=1.0)
    assert (d.action, d.reason) == ("abort", "wall_fit_rms")


def test_stale_and_continuously_invalid_lidar_abort_fail_closed():
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    d = g.update(snap(0.0, x=3.8), now=0.6)
    assert (d.action, d.reason) == ("abort", "lidar_stale")

    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    assert g.update(snap(0.2, valid=False), now=0.2).action == "continue"
    d = g.update(snap(1.3, valid=False), now=1.3)
    assert (d.action, d.reason) == ("abort", "lidar_invalid")


def test_epoch_change_or_distance_jump_aborts_wall_switch():
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    d = g.update(snap(0.2, x=3.8, epoch=2), now=0.2)
    assert (d.action, d.reason) == ("abort", "ref_epoch_changed")

    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    d = g.update(snap(0.2, x=3.2), now=0.2)
    assert (d.action, d.reason) == ("abort", "wall_distance_jump")


def test_lateral_limit_requires_consecutive_frames_and_backup_is_not_success():
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    first = snap(0.2, x=3.9, dlat=0.51)
    assert g.update(first, now=0.2).action == "continue"
    assert g.update(first, now=0.25).action == "continue"
    assert g.update(first, now=0.29).action == "continue"
    assert g.update(snap(0.4, x=3.8, dlat=0.52), now=0.4).action == "continue"
    d = g.update(snap(0.6, x=3.7, dlat=0.53), now=0.6)
    assert (d.action, d.reason) == ("abort", "lidar_dlat_limit")

    # 4.0→1.5 목표는 2.5m. 0.3m 초과 이동은 정상 완료가 아니라 안전 중단이다.
    g = LidarWallGuard(cfg(max_step_m=3.0))
    g.start(snap(0.0), now=0.0)
    d = g.update(snap(0.2, x=1.19), now=0.2)
    assert (d.action, d.reason) == ("abort", "travel_backup")


def test_frozen_sensor_aborts_instead_of_driving_to_timeout():
    # 2026-08-14 14:08 실기 재현: 드라이버가 멎었는데 room node 는 같은 값을
    # 5Hz 로 계속 냈다. recv_time 은 매번 새로우므로 신선도·중복 검사는 모두
    # 통과하고, 거리는 4.33m 에 고정돼 1.7m 정지 문턱에 영영 닿지 않는다.
    # 그 결과 로봇은 ss_max_forward_sec 까지 벽으로 전진했다.
    g = LidarWallGuard(cfg(expected_start_m=4.33, start_tolerance_m=0.5))
    assert g.start(snap(0.0, x=4.33), now=0.0).action == "continue"
    actions = []
    for i in range(1, 30):
        t = i * 0.2
        actions.append(g.update(snap(t, x=4.33), now=t))
    aborts = [a for a in actions if a.action == "abort"]
    assert aborts and aborts[0].reason == "lidar_frozen"
    # 18.3s 타임아웃을 기다리지 않는다 — 5프레임(≈1s) 안에 멈춘다.
    assert actions.index(aborts[0]) <= 5

    # 값이 4프레임 같다가 다시 움직이면 정상 주행이다 (오탐 금지).
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    for i in range(1, 5):
        assert g.update(snap(i * 0.2, x=4.0), now=i * 0.2).action == "continue"
    d = g.update(snap(1.0, x=3.98), now=1.0)
    assert d.action == "continue" and d.reason == "forward"
    for i in range(6, 10):
        assert g.update(snap(i * 0.2, x=3.98), now=i * 0.2).action == "continue"


def test_frozen_counter_ignores_duplicate_polls():
    # FSM 10Hz poll 이 room state 5Hz 를 두 번 읽는 것은 동결이 아니다.
    g = LidarWallGuard(cfg())
    g.start(snap(0.0), now=0.0)
    assert g.update(snap(0.2, x=4.0), now=0.2).reason == "forward"
    for i in range(1, 8):   # max_age_sec(0.5) 안에서만 — 그 뒤는 lidar_stale 이 맞다
        d = g.update(snap(0.2, x=4.0), now=0.2 + i * 0.05)
        assert (d.action, d.reason) == ("continue", "duplicate_sample")


def test_dlat_limit_uses_departure_line_not_wall_axis():
    # 2026-08-14 실측: 로봇을 벽에 5.3° 틀어 놓고 출발했다. 벽 축 기준 raw d_lat 은
    # 똑바로 걸어도 9.3cm/m 로 늘어나 8m 에서 0.74m 가 되고, 멀쩡한 주행이
    # lidar_dlat_limit 으로 오중단된다. 출발선 기준으로 보면 편차는 0 이다.
    theta = 5.3
    slope = math.tan(math.radians(theta))
    c = cfg(expected_start_m=8.0, stop_distance_m=1.5, start_tolerance_m=0.5,
            max_step_m=0.5, mount_yaw_deg=22.4)
    # yaw_room 이 출발선 각을 담는다: theta = -(180-mount) - yaw_room
    yaw_room = -(180.0 - c.mount_yaw_deg) - theta
    g = LidarWallGuard(c)
    s0 = snap(0.0, x=8.0, dlat=0.0, yaw=0.0)
    s0 = LidarWallSnapshot(**{**s0.__dict__, "yaw_room_deg": yaw_room})
    assert g.start(s0, now=0.0).action == "continue"
    assert abs(g.departure_theta_deg - theta) < 1e-6

    last = None
    for i in range(1, 60):                    # 8.0 → 2.1m 를 0.1m 씩
        t, x = i * 0.2, 8.0 - i * 0.1
        s = LidarWallSnapshot(
            recv_time=t, valid=True, x=x, d_lat=(8.0 - x) * slope,
            ref_epoch=1, rms_front=0.02, rms_side=0.02, yaw_deg=0.0,
            yaw_room_deg=yaw_room)
        last = g.update(s, now=t)
        assert last.reason != "lidar_dlat_limit", (i, x, last)
    assert abs(g.departure_deviation(s)) < 1e-9   # 출발선 위를 그대로 걸었다
    assert last.action in ("continue", "slow", "finish")

    # 진짜로 출발선에서 벗어나면 여전히 잡는다.
    g2 = LidarWallGuard(c)
    g2.start(s0, now=0.0)
    veer = None
    for i in range(1, 40):   # 0.2m/m 로 휘면 2.5m 지점에서 한계 0.5m 를 넘는다
        t, x = i * 0.2, 8.0 - i * 0.1
        along = 8.0 - x
        s = LidarWallSnapshot(
            recv_time=t, valid=True, x=x,
            d_lat=along * slope + along * 0.2,   # 실제로 0.2m/m 씩 휜다
            ref_epoch=1, rms_front=0.02, rms_side=0.02, yaw_deg=0.0,
            yaw_room_deg=yaw_room)
        veer = g2.update(s, now=t)
        if veer.action == "abort":
            break
    assert (veer.action, veer.reason) == ("abort", "lidar_dlat_limit"), veer


def test_state_array_parser_requires_epoch_and_two_wall_fits():
    # v3: 두 wall triple 뒤 마지막 값이 기준 epoch 대비 yaw delta다.
    s = snapshot_from_state(
        [10.0, 1.0, 4.02, 2.0, 0.1, -0.03, 7.0,
         4.02, 0.021, 500.0, 2.0, 0.032, 600.0, -1.25], recv_time=10.2)
    # data[4] 는 방 기준 로봇 yaw — 출발선 각을 여기서 얻는다 (v3 배열 그대로).
    assert s == LidarWallSnapshot(
        10.2, True, 4.02, -0.03, 7, 0.021, 0.032, yaw_deg=-1.25,
        yaw_room_deg=0.1)
    # v2에는 출발선 기울기를 정의할 상대 yaw가 없으므로 fail closed.
    assert snapshot_from_state(
        [10.0, 1.0, 4.02, 2.0, 0.1, -0.03, 7.0,
         4.02, 0.021, 500.0, 2.0, 0.032, 600.0], recv_time=10.2) is None
    assert snapshot_from_state([10.0, 1.0, 4.0], recv_time=10.2) is None


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
