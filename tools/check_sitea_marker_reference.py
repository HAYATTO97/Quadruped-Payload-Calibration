#!/usr/bin/env python3
"""Capture a stationary 8 m AprilTag sequence and audit reference quality.

This tool is observation-only: it publishes no robot mode, Twist, action, or
payload parameter messages.  It subscribes only to the raw ZED image topic.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from pupil_apriltags import Detector

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.marker_reference_quality import build_quality_report  # noqa: E402


_ZED2I_HD1080 = {"fx": 1133.28, "fy": 1133.28, "cx": 960.02, "cy": 541.67}
_ZED2I_HD720 = {"fx": 551.14, "fy": 551.14, "cx": 638.00, "cy": 359.73}
_ZED2I_PROFILES = {(1920, 1080): _ZED2I_HD1080,
                   (1280, 720): _ZED2I_HD720}


def resolve_camera_params(width: int, height: int) -> list[float]:
    profile = _ZED2I_PROFILES.get((width, height))
    if profile:
        return [profile["fx"], profile["fy"], profile["cx"], profile["cy"]]
    sx, sy = width / 1920.0, height / 1080.0
    return [_ZED2I_HD1080["fx"] * sx, _ZED2I_HD1080["fy"] * sy,
            width / 2.0, height / 2.0]


def raw_image_to_gray(msg: Image) -> np.ndarray | None:
    """Convert a stride-aware raw ROS image without JPEG artifacts."""
    encoding = (msg.encoding or "").lower()
    channels = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3,
                "mono8": 1, "8uc1": 1}.get(encoding)
    if channels is None:
        return None
    width, height = int(msg.width), int(msg.height)
    step = int(msg.step) if msg.step else width * channels
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    try:
        image = buf.reshape(height, step)[:, :width * channels]
        image = image.reshape(height, width, channels)
    except ValueError:
        return None
    if channels == 1:
        return image.reshape(height, width)
    code = {"bgra8": cv2.COLOR_BGRA2GRAY,
            "rgba8": cv2.COLOR_RGBA2GRAY,
            "bgr8": cv2.COLOR_BGR2GRAY,
            "rgb8": cv2.COLOR_RGB2GRAY}[encoding]
    return cv2.cvtColor(image, code)


class MarkerReferenceCapture(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("sitea_marker_reference_check")
        self.args = args
        self.detector = Detector(
            families=args.marker_family,
            nthreads=1,
            quad_decimate=1.0,
            quad_sigma=0.0,
            decode_sharpening=0.5,
            refine_edges=True,
        )
        self.camera_params = None
        self.first_image_monotonic = None
        self.capture_enabled = False
        self.raw_frames = 0
        self.processed_frames = 0
        self.detected_frames = 0
        self.last_processed_monotonic = 0.0
        self.rows: list[dict] = []
        self.positions: list[np.ndarray] = []
        self.headings: list[np.ndarray] = []
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(Image, args.topic, self._image_cb, qos)
        self.get_logger().info(
            f"OBSERVATION ONLY: subscribe {args.topic}; no motion publishers")

    def reset_capture(self) -> None:
        self.capture_enabled = True
        self.raw_frames = 0
        self.processed_frames = 0
        self.detected_frames = 0
        self.rows.clear()
        self.positions.clear()
        self.headings.clear()
        self.last_processed_monotonic = 0.0

    def _image_cb(self, msg: Image) -> None:
        now_mono = time.monotonic()
        if self.first_image_monotonic is None:
            self.first_image_monotonic = now_mono
        if not self.capture_enabled:
            return
        self.raw_frames += 1
        if (self.args.detect_hz > 0.0
                and self.last_processed_monotonic > 0.0
                and now_mono - self.last_processed_monotonic
                < 1.0 / self.args.detect_hz):
            return
        self.last_processed_monotonic = now_mono
        self.processed_frames += 1

        stamp = time.time()
        row = {"timestamp": stamp, "detected": 0}
        gray = raw_image_to_gray(msg)
        if gray is None:
            row["error"] = f"unsupported image encoding/stride: {msg.encoding}"
            self.rows.append(row)
            return
        height, width = gray.shape[:2]
        if self.camera_params is None:
            self.camera_params = resolve_camera_params(width, height)
            self.get_logger().info(
                f"camera {width}x{height}, fx={self.camera_params[0]:.2f}")

        detections = self.detector.detect(
            gray, estimate_tag_pose=True,
            camera_params=self.camera_params,
            tag_size=self.args.marker_size)
        if self.args.tag_id is not None:
            detections = [d for d in detections
                          if int(d.tag_id) == self.args.tag_id]
        if not detections:
            self.rows.append(row)
            return

        detection = max(
            detections,
            key=lambda d: float(getattr(d, "decision_margin", 0.0)))
        rotation = np.asarray(detection.pose_R, dtype=np.float64)
        translation = np.asarray(detection.pose_t,
                                 dtype=np.float64).reshape(3)
        position = -rotation.T @ translation
        heading = rotation.T @ np.array([0.0, 0.0, 1.0])
        distance = float(np.linalg.norm(translation))
        heading_deg = float(np.degrees(np.arctan2(heading[0], heading[2])))

        self.detected_frames += 1
        self.positions.append(position)
        self.headings.append(heading)
        row.update({
            "detected": 1,
            "tag_id": int(detection.tag_id),
            "decision_margin": float(getattr(detection, "decision_margin", 0.0)),
            "hamming": int(getattr(detection, "hamming", 0)),
            "distance_m": distance,
            "position_x_m": float(position[0]),
            "position_y_m": float(position[1]),
            "position_z_m": float(position[2]),
            "heading_x": float(heading[0]),
            "heading_y": float(heading[1]),
            "heading_z": float(heading[2]),
            "heading_deg": heading_deg,
        })
        self.rows.append(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Site-A 8 m 50 cm Marker reference repeatability check")
    parser.add_argument("--topic", default="/zed/zed_node/rgb/image_rect_color")
    parser.add_argument("--marker-size", type=float, default=0.50)
    parser.add_argument("--marker-family", default="tag36h11")
    parser.add_argument(
        "--tag-id", type=int, default=0,
        help="required tag ID (default: Site-A tag36h11 ID 0)")
    parser.add_argument("--duration-sec", type=float, default=30.0)
    parser.add_argument("--warmup-sec", type=float, default=5.0)
    parser.add_argument("--topic-timeout-sec", type=float, default=45.0)
    parser.add_argument("--detect-hz", type=float, default=5.0)
    parser.add_argument("--target-distance-m", type=float, default=8.0)
    parser.add_argument("--distance-tolerance-m", type=float, default=0.5)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--projection-distances-m", default="0,2,4,6.5")
    parser.add_argument("--endpoint-distance-m", type=float, default=6.5)
    parser.add_argument("--min-detection-rate", type=float, default=0.80)
    parser.add_argument("--min-windows", type=int, default=4)
    parser.add_argument("--max-heading-range-deg", type=float, default=0.50)
    parser.add_argument("--max-endpoint-range-m", type=float, default=0.020)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "payload_rl" / "marker_reference"))
    args = parser.parse_args()
    args.projection_distances_m = tuple(
        float(x.strip()) for x in args.projection_distances_m.split(",")
        if x.strip())
    if args.duration_sec <= 0 or args.warmup_sec < 0:
        parser.error("duration must be positive and warmup non-negative")
    return args


def save_rows(path: Path, rows: list[dict]) -> None:
    fields = [
        "timestamp", "detected", "tag_id", "decision_margin", "hamming",
        "distance_m", "position_x_m", "position_y_m", "position_z_m",
        "heading_x", "heading_y", "heading_z", "heading_deg", "error",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_report(report: dict, out_dir: Path) -> None:
    summary = report["summary"]
    repeat = report["repeatability"]
    endpoint_key = f"{report['thresholds']['endpoint_distance_m']:g}"
    endpoint = repeat["projection"][endpoint_key]
    print("\n=== Site-A Marker reference quality ===")
    print(f"detection: {summary['detected_frames']}/{summary['processed_frames']} "
          f"({summary['detection_rate'] * 100:.1f}%)")
    print(f"distance: {summary['distance_mean_m']:.4f} m "
          f"(frame SD {summary['distance_std_m']:.4f} m)")
    print(f"windows: {summary['n_windows']} x {summary['window_size']} frames")
    print(f"p0_x window range: {repeat['p0_x_range_m']:.4f} m")
    print(f"heading window range: {repeat['heading_range_deg']:.3f} deg")
    print(f"line@{endpoint['distance_m']:g}m window range: "
          f"{endpoint['range_m']:.4f} m")
    for name, passed in report["checks"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"OVERALL: {'PASS' if report['pass'] else 'FAIL'}")
    print(f"artifacts: {out_dir}")


def main() -> int:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).expanduser().resolve() / f"sitea_8m_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    # All CLI arguments belong to this standalone tool.  Passing sys.argv to
    # rclpy would make it reject options such as --duration-sec as ROS args.
    rclpy.init(args=[])
    node = MarkerReferenceCapture(args)
    interrupted = False
    try:
        wait_start = time.monotonic()
        while node.first_image_monotonic is None:
            rclpy.spin_once(node, timeout_sec=0.2)
            if time.monotonic() - wait_start > args.topic_timeout_sec:
                raise RuntimeError(
                    f"no raw image received on {args.topic} within "
                    f"{args.topic_timeout_sec:.0f}s")

        print(f"raw image received; exposure warmup {args.warmup_sec:.1f}s")
        warmup_end = time.monotonic() + args.warmup_sec
        while time.monotonic() < warmup_end:
            rclpy.spin_once(node, timeout_sec=0.1)

        node.reset_capture()
        print(f"stationary capture {args.duration_sec:.1f}s — robot must not move")
        capture_end = time.monotonic() + args.duration_sec
        last_print = 0.0
        while time.monotonic() < capture_end:
            rclpy.spin_once(node, timeout_sec=0.1)
            if time.monotonic() - last_print >= 1.0:
                last_print = time.monotonic()
                print(f"  processed={node.processed_frames} "
                      f"detected={node.detected_frames}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("Ctrl+C: capture stopped; partial artifacts will be saved")
    except Exception as exc:
        error_path = out_dir / "error.txt"
        error_path.write_text(str(exc) + "\n", encoding="utf-8")
        print(f"ERROR: {exc}\nartifact: {error_path}", file=sys.stderr)
        return 1
    finally:
        node.capture_enabled = False
        node.destroy_node()
        rclpy.shutdown()

    raw_csv = out_dir / "marker_reference_frames.csv"
    save_rows(raw_csv, node.rows)
    try:
        report = build_quality_report(
            np.asarray(node.positions, dtype=np.float64),
            np.asarray(node.headings, dtype=np.float64),
            processed_frames=node.processed_frames,
            detected_frames=node.detected_frames,
            target_distance_m=args.target_distance_m,
            distance_tolerance_m=args.distance_tolerance_m,
            window_size=args.window_size,
            projection_distances_m=args.projection_distances_m,
            endpoint_distance_m=args.endpoint_distance_m,
            min_detection_rate=args.min_detection_rate,
            min_windows=args.min_windows,
            max_heading_range_deg=args.max_heading_range_deg,
            max_endpoint_range_m=args.max_endpoint_range_m,
        )
    except Exception as exc:
        print(f"FAIL: insufficient/invalid capture: {exc}", file=sys.stderr)
        return 2
    report["capture"] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "topic": args.topic,
        "marker_size_m": args.marker_size,
        "marker_family": args.marker_family,
        "tag_id": args.tag_id,
        "duration_sec": args.duration_sec,
        "warmup_sec": args.warmup_sec,
        "detect_hz": args.detect_hz,
        "raw_frames_received": node.raw_frames,
        "interrupted": interrupted,
    }
    report_path = out_dir / "marker_reference_quality.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print_report(report, out_dir)
    return 0 if report["pass"] and not interrupted else 2


if __name__ == "__main__":
    raise SystemExit(main())
