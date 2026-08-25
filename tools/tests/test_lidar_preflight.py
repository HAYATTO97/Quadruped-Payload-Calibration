#!/usr/bin/env python3
"""Continuous LiDAR preflight rejects unstable or unverifiable windows."""

import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.lidar_preflight import qualify  # noqa: E402
from payload_rl.lidar_wall_guard import LidarWallSnapshot  # noqa: E402


def window(**changes):
    rows = []
    for i in range(31):
        # 살아있는 라이다는 정지 중에도 프레임마다 fit 이 흔들린다 (08-14 실측:
        # 1345프레임 중 1340프레임이 직전과 다른 값). 완전 고정된 창은 정상 표본이
        # 아니라 동결 표본이므로 기본 창에 실측 수준의 미세 변동을 준다.
        values = dict(recv_time=i * 0.1, valid=True,
                      x=4.0 + (i % 3 - 1) * 1e-4,
                      d_lat=0.0, ref_epoch=7,
                      rms_front=0.01, rms_side=0.02, yaw_deg=0.0)
        values.update({k: (v(i) if callable(v) else v)
                       for k, v in changes.items()})
        rows.append(LidarWallSnapshot(**values))
    return rows


def fails(rows, reason):
    report = qualify(rows, expected_start_m=4.0)
    assert not report.passed, report
    assert reason in report.reasons, report.reasons


def main():
    ok = qualify(window(), expected_start_m=4.0)
    assert ok.passed and ok.valid_rate == 1.0
    assert ok.n == 31 and ok.epochs == (7,)

    fails(window(valid=lambda i: i >= 4), "valid_rate")
    fails(window(rms_front=math.nan), "rms_nonfinite")
    fails(window(yaw_deg=math.nan), "yaw_nonfinite")
    fails(window(rms_side=0.051), "wall_rms")
    fails(window(ref_epoch=lambda i: 7 if i < 20 else 8), "epoch_changed")
    fails(window(x=lambda i: 4.0 if i != 20 else 4.6), "distance_jump")
    fails(window(x=lambda i: 3.9 + i * 0.01), "distance_sd")
    fails(window(x=4.51), "start_distance")
    fails(window()[:20], "window_short")
    gapped = window()
    gapped[20] = LidarWallSnapshot(
        recv_time=2.6, valid=True, x=4.0, d_lat=0.0, ref_epoch=7,
        rms_front=.01, rms_side=.02, yaw_deg=0.0)
    fails(gapped, "message_gap")

    # 동결된 센서는 sd 0, gap 0, valid 100% 로 **가장 좋은 점수**를 받는다.
    # 2026-08-14 14:07 실기에서 정확히 이 창이 통과했고 로봇이 벽으로 나갔다.
    frozen = window(x=4.0)
    report = qualify(frozen, expected_start_m=4.0)
    assert not report.passed, report
    assert "sensor_frozen" in report.reasons, report.reasons
    assert report.x_sd == 0.0 and report.max_gap <= 0.5   # 다른 지표는 모두 만점
    assert report.max_frozen_run >= 5

    # 값이 4프레임만 같고 다시 움직이면 정상이다 (보수적 판정 금지).
    brief = window(x=lambda i: 4.0 if i % 5 else 4.0 + 1e-3)
    assert qualify(brief, expected_start_m=4.0).passed
    print("PASS: continuous lidar preflight")


if __name__ == "__main__":
    main()
