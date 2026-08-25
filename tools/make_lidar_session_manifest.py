#!/usr/bin/env python3
"""Create the immutable contract for one matched-distance LiDAR RCB session."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os


CANONICAL = "B,A,C,B,A,C,B,C,A,B,A,C,C,A,B,A,C,B,B,C,A,A,C,B,C,A,B,C,B,A,C,B,A,B,C,A,C,B,A,A,B,C,C,A,B,A,B,C,A,B,C,A,C,B".split(",")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _calibration(start, path, requested_mount_yaw):
    if path is None:
        if start >= 8.0:
            raise ValueError(
                "8m official session requires Site-B 4m calibration manifest")
        yaw = 23.4 if requested_mount_yaw is None else float(requested_mount_yaw)
        return {
            "mount_yaw_deg": yaw,
            "source": "excluded_20260814_session_diagnostic_initial_value",
            "must_revalidate_at_site_b_4m_bridge": True,
        }

    with open(path, encoding="utf-8") as stream:
        evidence = json.load(stream)
    if (evidence.get("schema") !=
            "payload_rl.lidar_mount_yaw_calibration.v1" or
            evidence.get("lateral_coordinate") !=
            "reference_normal_cartesian_v1" or
            evidence.get("site") != "site_b" or
            not math.isclose(float(evidence.get("distance_m", math.nan)), 4.0) or
            int(evidence.get("n_valid_trials", 0)) < 6):
        raise ValueError("invalid Site-B 4m mount-yaw calibration manifest")
    yaw = float(evidence.get("mount_yaw_deg", math.nan))
    if not math.isfinite(yaw):
        raise ValueError("non-finite calibrated mount yaw")
    if (requested_mount_yaw is not None and
            not math.isclose(float(requested_mount_yaw), yaw, abs_tol=1e-9)):
        raise ValueError("requested mount yaw differs from calibration manifest")
    return {
        "mount_yaw_deg": yaw,
        "source": "site_b_4m_bridge",
        "must_revalidate_at_site_b_4m_bridge": False,
        "manifest_path": os.path.realpath(path),
        "manifest_sha256": _sha256(path),
        "n_valid_trials": int(evidence["n_valid_trials"]),
        "sd_deg": float(evidence.get("sd_deg", math.nan)),
        "se_deg": float(evidence.get("se_deg", math.nan)),
        "source_session": evidence.get("source_session"),
    }


def build(start: float, stop: float, checkpoint_manifest: str,
          mount_yaw_deg=None, calibration_manifest=None) -> dict:
    if not (start > stop and start - stop >= 1.0 and stop >= 1.0):
        raise ValueError("unsafe start/stop distance")
    with open(checkpoint_manifest, encoding="utf-8") as stream:
        checkpoint = json.load(stream)
    if checkpoint.get("training", {}).get("seed") != 42:
        raise ValueError("official checkpoint seed must be 42")
    return {
        "schema": "payload_rl.lidar_rcb_session.v2",
        "protocol": "marker_matched_v1",
        "lateral_coordinate": "reference_normal_cartesian_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "start_m": float(start), "stop_m": float(stop),
        "schedule": CANONICAL, "warmup": ["A", "B", "C", "A", "B"],
        "conditions": {
            "A": [0.0, 0.0, 8.0], "B": [0.0, -0.02, 8.0],
            "C_start": [0.0, 0.0, 8.0]},
        "calibration": _calibration(
            float(start), calibration_manifest, mount_yaw_deg),
        "thresholds": {
            "valid_rate_min": 0.90, "wall_rms_max_m": 0.05,
            "stop_tolerance_m": 0.15, "max_step_m": 0.50,
            "dlat_limit_m": 0.50, "reference_min_frames": 5,
            "wall_normal_condition_max": 5.0,
            "stop_confirm_frames": 1, "stop_lead_m": 0.0,
            "post_stop_settle_sec": 0.5, "slowdown_enabled": False},
        "checkpoint_manifest": os.path.realpath(checkpoint_manifest),
        "checkpoint": checkpoint,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--stop", type=float, default=1.5)
    parser.add_argument("--checkpoint-manifest", required=True)
    parser.add_argument("--mount-yaw", type=float,
                        help="교정 manifest가 없을 때의 provisional 값; 있으면 일치 검증")
    parser.add_argument("--calibration-manifest",
                        help="estimate_lidar_mount_yaw.py --output 결과 (8m 필수)")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        manifest = build(
            args.start, args.stop, args.checkpoint_manifest, args.mount_yaw,
            args.calibration_manifest)
    except (KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    with open(args.output, "x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
