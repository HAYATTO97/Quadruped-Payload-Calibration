#!/usr/bin/env python3
"""Zero-Twist 뒤 실제로 안정된 LiDAR endpoint를 판정한다."""

import math
import sys
from pathlib import Path


PKG = Path(__file__).resolve().parents[2] / "payload_rl"
sys.path.insert(0, str(PKG))

from payload_rl.lidar_wall_guard import (  # noqa: E402
    LidarSettleConfig, LidarSettleMonitor, LidarWallSnapshot,
)


def snap(t, x=1.52, dlat=0.08, yaw=-179.0, epoch=4,
         valid=True, rms_front=0.02, rms_side=0.02):
    return LidarWallSnapshot(
        recv_time=t, valid=valid, x=x, d_lat=dlat, ref_epoch=epoch,
        rms_front=rms_front, rms_side=rms_side, yaw_deg=yaw)


def cfg(**kw):
    base = dict(target_distance_m=1.5, min_safe_distance_m=1.0,
                max_safe_distance_m=2.0, max_age_sec=0.5,
                min_settle_sec=3.0, stable_window_sec=1.0,
                max_stable_span_m=0.06, timeout_sec=7.0,
                dlat_limit_m=0.5, max_wall_rms_m=0.05)
    base.update(kw)
    return LidarSettleConfig(**base)


def feed_stable(monitor, x=1.52, dlat=0.08, yaw=-179.0, jitter=True):
    decision = None
    for i in range(17):  # t=0.0..3.2, 5Hz
        # 실측 표본은 정확히 0.2s 간격이 아니다 (08-14: 0.199~0.201s). 합성 표본을
        # 창 경계에 딱 맞춰 놓으면 "창 안 표본들의 시간 폭 >= 1초" 같은 조건이
        # 테스트에서만 통과한다 — 실기에서는 그 폭이 항상 1초 미만이라 정착이
        # 영영 성립하지 않았다. 그래서 기본으로 흔들어 준다.
        t = i * 0.2 + ((i % 4) - 1.5) * 0.002 if jitter else i * 0.2
        wobble = (i % 3 - 1) * 0.005
        decision = monitor.update(
            snap(t, x=x + wobble, dlat=dlat, yaw=yaw), now=t)
    return decision


def test_stable_safe_endpoint_reports_line_and_heading_errors():
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.03,
            initial_yaw_deg=2.0, ref_epoch=4, now=0.0)
    d = feed_stable(m, dlat=0.20, yaw=4.0)
    assert (d.action, d.reason) == ("success", "settled_safe")
    assert abs(d.x - 1.52) < 0.01
    # room d_lat의 standstill 원점이 아니라 실제 출발 pose를 지나는 heading 선.
    # 수직거리 = cross·cosθ − along·sinθ,  along = 출발거리 − 현재거리 (전진량).
    # 예전 코드는 along 항 부호가 반대였다 — θ 가 0.34° 라 안 보였을 뿐이고,
    # 실제 배치각 5° 에서는 2배의 오차가 된다 (2026-08-14).
    expected = (math.cos(math.radians(2.0)) * (0.20 - 0.03)
                - math.sin(math.radians(2.0)) * (4.0 - 1.52))
    assert abs(d.d_lat - expected) < 0.002
    assert abs(d.heading_error_deg - 2.0) < 1e-9


def test_stable_endpoint_too_close_is_safety_failure():
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.0,
            initial_yaw_deg=0.0, ref_epoch=4, now=0.0)
    d = feed_stable(m, x=0.90, yaw=1.0)
    assert (d.action, d.reason) == ("fail", "final_distance_unsafe")


def test_duplicate_sensor_sample_cannot_fake_stability():
    m = LidarSettleMonitor(cfg(timeout_sec=3.1))
    m.start(initial_x=4.0, initial_d_lat=0.0,
            initial_yaw_deg=0.0, ref_epoch=4, now=0.0)
    same = snap(0.2, yaw=0.0)
    for now in (0.2, 1.0, 2.0, 3.0):
        assert m.update(same, now=now).action == "continue"
    d = m.update(same, now=3.2)
    assert (d.action, d.reason) == ("fail", "settle_timeout")


def test_motion_waits_and_epoch_change_fails():
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.0,
            initial_yaw_deg=0.0, ref_epoch=4, now=0.0)
    d = None
    for i in range(17):
        t = i * 0.2
        d = m.update(snap(t, x=1.8 - 0.03 * i, yaw=0.0), now=t)
    assert (d.action, d.reason) == ("continue", "settling_motion")
    d = m.update(snap(3.4, x=1.31, yaw=0.0, epoch=5), now=3.4)
    assert (d.action, d.reason) == ("fail", "ref_epoch_changed")


def test_nonfinite_departure_reference_can_never_settle_successfully():
    for bad in (
            dict(initial_x=math.nan, initial_d_lat=0.0, initial_yaw_deg=0.0),
            dict(initial_x=4.0, initial_d_lat=math.nan, initial_yaw_deg=0.0),
            dict(initial_x=4.0, initial_d_lat=0.0, initial_yaw_deg=math.nan)):
        m = LidarSettleMonitor(cfg())
        m.start(**bad, ref_epoch=4, now=0.0)
        d = m.update(snap(0.2, yaw=0.0), now=0.2)
        assert (d.action, d.reason) == ("fail", "settle_reference_invalid")


def test_stable_window_is_covered_by_data_not_by_sample_span():
    # 2026-08-14 14:37 실기 재현: 로봇은 1.27m 에서 거리폭 0.06cm 로 완전히 멈췄는데
    # 정착이 7초 timeout 났다. 창 안 표본들의 시간 폭은 5Hz 표본이 창 경계에 정확히
    # 떨어져야만 1.0s 가 되는데, 실측 간격은 0.199~0.201s 라 항상 1.0s 미만이었다.
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.0, initial_yaw_deg=0.0,
            ref_epoch=4, now=0.0)
    d = feed_stable(m, x=1.27)
    assert (d.action, d.reason) == ("success", "settled_safe"), d

    # 창 안에 구멍이 있으면(센서 끊김) 그 사이의 움직임을 못 본다 — 덮였다고
    # 통과시키지 않는다.
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.0, initial_yaw_deg=0.0,
            ref_epoch=4, now=0.0)
    decision = None
    times = [i * 0.2 for i in range(11)] + [3.0, 3.2, 3.4]   # 2.0~3.0 센서 끊김
    for i, t in enumerate(times):
        # 값은 살아있는 센서처럼 흔들어 준다 (아니면 동결 판정에 먼저 걸린다)
        decision = m.update(snap(t, x=1.27 + (i % 3) * 1e-4), now=t)
    assert decision.reason in ("settling_window_gap", "settling_window_short"), \
        decision


def test_frozen_sensor_never_counts_as_a_settled_endpoint():
    # 정착 판정은 "안 움직임"을 성공으로 읽는다. 동결된 센서는 span 0.00m 로
    # 가장 완벽한 PASS 를 만든다 — 죽은 라이다가 최고 품질 종점으로 기록되면
    # 그 trial 은 조용히 거짓 결과가 된다.
    m = LidarSettleMonitor(cfg())
    m.start(initial_x=4.0, initial_d_lat=0.0, initial_yaw_deg=0.0,
            ref_epoch=4, now=0.0)
    decision = None
    for i in range(1, 25):
        t = i * 0.2
        decision = m.update(snap(t, x=1.52), now=t)
        if decision.action == "fail":
            break
    assert (decision.action, decision.reason) == ("fail", "settle_lidar_frozen")
    # 최소 관찰시간(3s) 전에 잡힌다 — 성공 판정 경로에 들어가기 전이다.
    assert decision.duration < 3.0


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
