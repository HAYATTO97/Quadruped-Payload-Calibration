#!/usr/bin/env python3
"""Mount-yaw fitting must account for opposite Marker/LiDAR lateral signs."""

import importlib.util
import csv
import json
import math
from pathlib import Path
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "estimate_lidar_mount_yaw", ROOT / "tools" / "estimate_lidar_mount_yaw.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_best_theta_aligns_opposite_lateral_axis_conventions():
    theta_deg = 5.0
    theta = math.radians(theta_deg)
    along = np.linspace(0.0, 2.5, 80)
    marker_dlat = 0.018 * along + 0.004 * np.sin(4.0 * along)
    # LiDAR departure_deviation(theta) == -marker_dlat by sensor convention.
    cross = (math.sin(theta) * along - marker_dlat) / math.cos(theta)
    got = mod._best_theta(along, cross, along, marker_dlat)
    assert got is not None
    best, rms_cm = got
    assert abs(best - theta_deg) <= 0.05
    assert rms_cm < 0.02


def test_official_trial_ids_exclude_warmup_and_failed_attempts():
    with tempfile.TemporaryDirectory() as td:
        stats_dir = Path(td) / "20260814" / "stats"
        stats_dir.mkdir(parents=True)
        path = stats_dir / "training_stats_part.csv"
        with path.open("w", newline="") as f:
            w = csv.DictWriter(
                f, fieldnames=["trial_uid", "condition", "warmup", "reason"])
            w.writeheader()
            w.writerows([
                {"trial_uid": "1", "condition": "A", "warmup": "1",
                 "reason": "lidar_stop_success"},
                {"trial_uid": "2", "condition": "B", "warmup": "0",
                 "reason": "lidar_timeout"},
                {"trial_uid": "3", "condition": "C", "warmup": "0",
                 "reason": "lidar_stop_success"},
            ])
        assert mod._official_trial_ids(td) == {"3"}


def test_calibration_record_binds_source_files_and_cartesian_contract():
    with tempfile.TemporaryDirectory() as td:
        marker = Path(td) / "marker.csv"
        room = Path(td) / "room.csv"
        marker.write_text("marker evidence\n")
        room.write_text("room evidence\n")
        record = mod.build_calibration_record(
            session=td, marker_paths=[str(marker)], room_paths=[str(room)],
            official_ids={"1", "2", "3", "4", "5", "6"},
            good=[{"trial_uid": i + 1,
                   "implied_mount_yaw": 23.0 + i * 0.1,
                   "match_rms_cm": 1.0} for i in range(6)])
        assert record["schema"] == "payload_rl.lidar_mount_yaw_calibration.v1"
        assert record["lateral_coordinate"] == "reference_normal_cartesian_v1"
        assert record["site"] == "site_b" and record["distance_m"] == 4.0
        assert record["n_valid_trials"] == 6
        assert len(record["evidence"]["marker_csv"][0]["sha256"]) == 64
        assert len(record["evidence"]["room_csv"][0]["sha256"]) == 64
        json.dumps(record)


if __name__ == "__main__":
    test_best_theta_aligns_opposite_lateral_axis_conventions()
    test_official_trial_ids_exclude_warmup_and_failed_attempts()
    test_calibration_record_binds_source_files_and_cartesian_contract()
    print("PASS: mount-yaw lateral sign contract")
