#!/usr/bin/env python3
"""Official LiDAR PASS requires whole-trial integrity, not a good final row."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.lidar_trial_analysis import analyze_trial, sensor_agreement  # noqa: E402


def rows(epoch=1, invalid=0):
    out = []
    for i in range(20):
        out.append({"trial_uid": "9", "valid": "0" if i < invalid else "1",
                    "x": str(4.0 - 2.52 * i / 19),
                    "d_lat": str(0.01 * i), "rms0": ".01", "rms1": ".02",
                    "cond_diag": "1.02",
                    "yaw": str(179.0 + 2.0 * i / 19 if i < 10 else
                               -180.0 + 1.0 * (i - 10) / 9),
                    "ref_epoch": str(epoch if not callable(epoch) else epoch(i)),
                    "t_ros": str(i * .2), "fsm_state": "SS_FORWARD"})
    return out


def main():
    stats = {"trial_uid": "9", "condition": "A", "reason": "lidar_stop_success",
             "lidar_stop_command_x": "1.68", "lidar_final_x": "1.48",
             "lidar_final_dlat": "0.19", "lidar_heading_error_deg": "2.0"}
    events = [
        {"event": "SS_LIDAR_FORWARD_START", "detail": "uid=9"},
        {"event": "SS_TWIST_STOP", "detail": "uid=9 zero=1"},
        {"event": "SS_LIDAR_TRIAL_DONE", "detail": "uid=9"},
    ]
    ok = analyze_trial(rows(), stats, events, target=1.5)
    assert ok.passed, ok.reasons
    assert round(ok.valid_rate, 3) == 1.0
    assert round(ok.dlat_mean, 4) == 0.095
    assert ok.heading_error_deg == 2.0
    assert ok.stop_command_x == 1.68

    # 새 프로토콜은 벽 축 raw d_lat가 아니라 출발선 좌표계로 계산해 stats에 쓴다.
    corrected = analyze_trial(rows(), {
        **stats, "d_mean": "0.031", "d_lat_rms": "0.041",
        "d_lat_bias": "-0.012", "d_lat_resid_sd": "0.007",
        "drift_cm_per_m": "-1.25", "d_lat_end": "-0.055",
        "d_lat_max_abs": "0.083", "span_m": "2.48"}, events)
    assert corrected.dlat_mean == 0.031
    assert corrected.dlat_bias == -0.012
    assert corrected.dlat_resid_sd == 0.007
    assert corrected.drift_cm_per_m == -1.25
    assert corrected.dlat_end == -0.055
    assert corrected.dlat_max_abs == 0.083
    assert corrected.span_m == 2.48

    # 1.5 m 는 controller aim 이고 scientific PASS 는 충돌 없는 사전 안전대역이다.
    safe_not_exact = analyze_trial(
        rows(), {**stats, "lidar_final_x": "1.80"}, events, target=1.5)
    assert safe_not_exact.passed, safe_not_exact.reasons
    unsafe = analyze_trial(
        rows(), {**stats, "lidar_final_x": "0.90"}, events, target=1.5)
    assert not unsafe.passed and "final_distance_unsafe" in unsafe.reasons

    bad_epoch = analyze_trial(rows(epoch=lambda i: 1 if i < 10 else 2), stats, events)
    assert not bad_epoch.passed and "epoch_changed" in bad_epoch.reasons
    bad_reason = analyze_trial(rows(), {**stats, "reason": "lidar_invalid"}, events)
    assert not bad_reason.passed and "termination_reason" in bad_reason.reasons
    bad_zero = analyze_trial(rows(), stats, events[:1] + events[2:])
    assert not bad_zero.passed and "zero_twist_missing" in bad_zero.reasons
    bad_valid = analyze_trial(rows(invalid=3), stats, events)
    assert not bad_valid.passed and "valid_rate" in bad_valid.reasons
    bad_condition_rows = rows()
    bad_condition_rows[7]["cond_diag"] = "8.0"
    bad_condition = analyze_trial(
        bad_condition_rows, stats, events, max_shift_condition=5.0)
    assert not bad_condition.passed and "shift_condition" in bad_condition.reasons

    joined = [{"marker": str(2 * x + 0.01), "lidar": str(x)}
              for x in (-.2, -.1, 0, .1, .2)]
    agree = sensor_agreement(joined, marker_key="marker", lidar_key="lidar")
    assert agree.n == 5 and abs(agree.slope - 2.0) < 1e-12
    assert abs(agree.intercept - 0.01) < 1e-12 and agree.rmse < 1e-12
    print("PASS: lidar trial integrity analysis")


if __name__ == "__main__":
    main()
