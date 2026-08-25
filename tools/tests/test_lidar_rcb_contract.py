#!/usr/bin/env python3
"""Matched-distance RCB manifests keep the two sessions experimentally equal."""

import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOL = os.path.join(ROOT, "tools", "make_lidar_session_manifest.py")
CAL_HELPER = os.path.join(ROOT, "scripts", "_lidar_calibration.sh")


def make(td, start, calibration=None, *, check=True, suffix=""):
    checkpoint = os.path.join(td, "policy.pt")
    open(checkpoint, "ab").close()
    manifest = checkpoint + ".manifest.json"
    with open(manifest, "w") as f:
        json.dump({"training": {"seed": 42, "hidden": 256},
                   "checkpoint": {"path": checkpoint}}, f)
    output = os.path.join(td, f"session_{start}{suffix}.json")
    cmd = [sys.executable, TOOL, "--start", str(start), "--stop", "1.5",
           "--checkpoint-manifest", manifest, "--output", output]
    if calibration:
        cmd += ["--calibration-manifest", calibration]
    result = subprocess.run(cmd, check=check)
    return json.load(open(output)) if result.returncode == 0 else None


def main():
    with tempfile.TemporaryDirectory() as td:
        calibration = os.path.join(td, "mount_yaw_calibration.json")
        with open(calibration, "w") as f:
            json.dump({
                "schema": "payload_rl.lidar_mount_yaw_calibration.v1",
                "lateral_coordinate": "reference_normal_cartesian_v1",
                "site": "site_b", "distance_m": 4.0,
                "n_valid_trials": 9, "mount_yaw_deg": 23.7,
                "sd_deg": 0.3, "se_deg": 0.1,
                "source_session": "/evidence/site_b_bridge"}, f)
        env = dict(os.environ, LIDAR_CALIBRATION_MANIFEST=calibration)
        yaw = subprocess.run(
            ["bash", "-c", 'source "$1"; lidar_mount_yaw_for_start "$2" 8.0',
             "bash", CAL_HELPER, ROOT], env=env, text=True,
            capture_output=True, check=True)
        assert float(yaw.stdout.strip()) == 23.7
        missing_env = dict(os.environ)
        missing_env.pop("LIDAR_CALIBRATION_MANIFEST", None)
        missing = subprocess.run(
            ["bash", "-c", 'source "$1"; lidar_mount_yaw_for_start "$2" 8.0',
             "bash", CAL_HELPER, ROOT], env=missing_env)
        assert missing.returncode != 0
        assert make(td, 8.0, check=False, suffix="_missing_cal") is None
        four, eight = make(td, 4.0), make(td, 8.0, calibration)
        for got in (four, eight):
            assert got["schema"] == "payload_rl.lidar_rcb_session.v2"
            assert got["protocol"] == "marker_matched_v1"
            assert got["lateral_coordinate"] == "reference_normal_cartesian_v1"
            assert len(got["schedule"]) == 54
            assert {c: got["schedule"].count(c) for c in "ABC"} == {
                "A": 18, "B": 18, "C": 18}
            assert got["warmup"] == ["A", "B", "C", "A", "B"]
            assert got["conditions"]["B"] == [0.0, -0.02, 8.0]
            assert got["checkpoint"]["training"]["seed"] == 42
            assert got["thresholds"]["reference_min_frames"] == 5
            assert got["thresholds"]["stop_confirm_frames"] == 1
            assert got["thresholds"]["stop_lead_m"] == 0.0
            assert got["thresholds"]["post_stop_settle_sec"] == 0.5
            assert got["thresholds"]["slowdown_enabled"] is False
            assert got["thresholds"]["wall_normal_condition_max"] == 5.0
        assert four["calibration"]["mount_yaw_deg"] == 23.4
        assert four["calibration"]["must_revalidate_at_site_b_4m_bridge"] is True
        assert eight["calibration"]["mount_yaw_deg"] == 23.7
        assert eight["calibration"]["source"] == "site_b_4m_bridge"
        assert eight["calibration"]["must_revalidate_at_site_b_4m_bridge"] is False
        assert len(eight["calibration"]["manifest_sha256"]) == 64
        assert four["schedule"] == eight["schedule"]
        assert four["thresholds"] == eight["thresholds"]
        assert four["start_m"] == 4.0 and eight["start_m"] == 8.0
    print("PASS: matched lidar RCB contract")


if __name__ == "__main__":
    main()
