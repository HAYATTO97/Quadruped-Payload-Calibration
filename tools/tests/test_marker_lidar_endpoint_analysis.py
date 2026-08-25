#!/usr/bin/env python3
"""마커와 LiDAR가 같은 정착 창에서 종점/heading 오차를 내는지 검증한다."""

import importlib.util
import csv
import math
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "join_marker_lidar", ROOT / "tools" / "join_marker_lidar.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def marker_row(t, dlat, yaw_deg, pos_x, pos_z):
    yaw = math.radians(yaw_deg)
    return {
        "timestamp": str(t), "marker_detected": "1", "used_in_average": "1",
        "d_lateral_raw": str(dlat), "distance_to_marker": "2.0",
        "robot_heading_marker_x": str(math.sin(yaw)),
        "robot_heading_marker_z": str(math.cos(yaw)),
        "robot_pos_marker_x": str(pos_x),
        "robot_pos_marker_z": str(pos_z),
    }


def lidar_row(t, dlat, yaw_deg, x=1.5):
    return {"t_ros": str(t), "valid": "1", "d_lat": str(dlat),
            "yaw": str(yaw_deg), "x": str(x), "y": "2.0",
            "yaw_delta": str(yaw_deg),
            "rms0": ".01", "rms1": ".02"}


def test_endpoint_window_and_wrapped_heading_are_reported_for_both_sensors():
    marker = [
        marker_row(0.0, 0.00, 2.0, 0.00, -4.0),
        marker_row(0.5, 0.01, 2.0, 0.00, -4.0),
        marker_row(8.0, 0.12, 5.0, 0.13, -1.5),
        marker_row(8.5, 0.14, 5.0, 0.13, -1.5),
    ]
    lidar = [
        lidar_row(0.0, 0.00, 10.0, 4.0), lidar_row(0.5, -0.01, 10.0, 3.9),
        lidar_row(8.0, -0.13, 13.0), lidar_row(8.5, -0.15, 13.0),
    ]

    m = mod.agg_marker(marker, "used", departure_time=0.0, endpoint_time=8.5)
    l = mod.agg_lidar(lidar, departure_time=0.0, endpoint_time=8.5)

    marker_line_error = (math.sin(math.radians(2.0)) * 2.5
                         - math.cos(math.radians(2.0)) * 0.13)
    assert abs(m["m_dlat_end"] - marker_line_error) < 1e-12
    assert abs(m["m_dlat_end_logged_ref"] - 0.13) < 1e-12
    lidar_line_error = (math.cos(math.radians(10.0)) * (-0.14 - -0.005)
                        - math.sin(math.radians(10.0)) * (1.5 - 3.95))
    assert abs(l["l_dlat_end"] - lidar_line_error) < 1e-12
    assert abs(l["l_dlat_end_logged_ref"] + 0.14) < 1e-12
    assert abs(m["m_heading_error_deg"] - 3.0) < 1e-6
    assert abs(l["l_heading_error_deg"] - 3.0) < 1e-12
    assert m["m_endpoint_n"] == 2 and l["l_endpoint_n"] == 2


def test_departure_window_is_anchored_to_trial_start_not_first_sensor_row():
    marker = [
        marker_row(0.5, 0.0, 0.0, 0.0, -4.0),
        marker_row(1.2, 0.0, 30.0, 1.0, -3.5),  # 출발+1초 밖: 시작선에 섞이면 안 됨
        marker_row(8.5, 0.0, 2.0, 0.1, -1.5),
    ]
    lidar = [
        lidar_row(0.3, 0.0, 0.0, 4.0),
        lidar_row(1.2, 0.5, 30.0, 3.5),          # rolling 배정 뒤지만 시작창 밖
        lidar_row(8.5, 0.1, 2.0, 1.5),
    ]
    m = mod.agg_marker(marker, "used", departure_time=0.0, endpoint_time=8.5)
    l = mod.agg_lidar(lidar, departure_time=0.0, endpoint_time=8.5)
    assert abs(m["m_heading_start_deg"] - 0.0) < 1e-12
    assert abs(l["l_heading_start_deg"] - 0.0) < 1e-12


def test_endpoint_comparison_requires_both_sensor_lines_and_two_final_samples():
    good = {
        "comparison_time_source": "stats_motion_settle",
        "m_departure_line_valid": 1, "l_departure_line_valid": 1,
        "m_start_n": 2, "l_start_n": 2,
        "m_endpoint_n": 2, "l_endpoint_n": 2,
        "m_dlat_end": 0.1, "l_dlat_end": -0.1,
        "m_heading_error_deg": 1.0, "l_heading_error_deg": -1.0,
        "l_x_end": 1.5,
    }
    assert mod.endpoint_comparison_ok(good)
    assert not mod.endpoint_comparison_ok({**good, "m_endpoint_n": 0})
    assert not mod.endpoint_comparison_ok({**good, "m_dlat_end": math.nan})


def test_marker_departure_line_uses_raw_pose_even_without_tracker_reference():
    marker = [
        marker_row(0.2, math.nan, 0.0, 0.0, -4.0),
        marker_row(0.4, math.nan, 0.0, 0.0, -4.0),
        marker_row(8.0, math.nan, 1.0, 0.10, -1.5),
        marker_row(8.4, math.nan, 1.0, 0.10, -1.5),
    ]
    m = mod.agg_marker(marker, "used", departure_time=0.0, endpoint_time=8.4)
    assert m["m_departure_line_valid"] == 1
    assert m["m_endpoint_n"] == 2


def test_lidar_assignment_uses_persisted_motion_and_settle_boundaries():
    ranges = [{"t0": 0.2, "t1": 8.0, "measure_t0": 0.0,
               "measure_t1": 9.0, "rows": []}]
    rows = [lidar_row(0.4, 0.0, 0.0, 4.0),
            lidar_row(8.8, 0.1, 1.0, 1.5)]
    assert mod.assign(rows, ranges, window=0.3) == 0
    assert ranges[0]["lidar"] == rows


def test_early_marker_cutoff_cannot_supply_a_stale_endpoint_window():
    marker = [marker_row(0.2, 0.0, 0.0, 0.0, -4.0),
              marker_row(8.0, 0.1, 1.0, 0.1, -1.6)]
    measured = mod.agg_marker(
        marker, "used", departure_time=0.0, endpoint_time=10.0)
    assert measured["m_endpoint_n"] == 0
    assert measured["m_departure_line_valid"] == 0


def test_official_comparison_gate_skips_warmup_and_failed_attempts():
    base = {"stats_condition": "A", "stats_warmup": "0",
            "stats_reason": "lidar_stop_success"}
    assert mod.official_comparison_required(base)
    assert not mod.official_comparison_required({**base, "stats_warmup": "1"})
    assert not mod.official_comparison_required({**base, "stats_reason": "lidar_timeout"})


def test_read_many_accepts_matching_resumed_log_headers():
    with tempfile.TemporaryDirectory() as td:
        paths = [Path(td) / "part1.csv", Path(td) / "part2.csv"]
        for i, path in enumerate(paths, 1):
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["trial_uid", "reason"])
                w.writeheader(); w.writerow({"trial_uid": i, "reason": "ok"})
        rows = mod.read_many([str(p) for p in paths], "stats")
        assert [r["trial_uid"] for r in rows] == ["1", "2"]


def test_resumed_stats_duplicate_uid_is_rejected():
    try:
        mod.unique_uid_index([{"trial_uid": "7"}, {"trial_uid": "7"}], "stats")
    except SystemExit:
        return
    raise AssertionError("duplicate resumed stats UID must fail closed")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
