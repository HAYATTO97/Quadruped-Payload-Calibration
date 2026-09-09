#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 비이동 preflight — 인터프리터 의존(pupil_apriltags/cv2/rclpy)·config READY·Marker provider manifest·승인 문자열.

  python tools/melon_preflight_v3.py --config C.yaml [--schedule-sha256 SHA] [--speed 0.1 --duration 20 --settle 1.0]
                                     [--expected-approval]

아무것도 쓰지 않고 ROS 를 기동하지 않는다. exit: 0 = 이 인터프리터로 실행 가능, 5 = 의존 누락(설치 금지 — torch_env 로 실행),
2 = READY=NO, 3 = 인자 오류. `--expected-approval` 은 ArmedContext 문자열만 stdout 에 출력한다(런처가 비교).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C                                   # noqa: E402
from payload_rl.melon_ros_adapter_v3 import ArmedContext, detector_dependency_status  # noqa: E402
from payload_rl.melon_marker_source_v3 import DETECTOR_CONFIG                  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--schedule-sha256", default="")
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--settle", type=float, default=None)
    ap.add_argument("--expected-approval", action="store_true")
    args = ap.parse_args()
    cfg = C.load_config_v3(args.config)
    rep = cfg.ready_report()
    dep = detector_dependency_status()
    if args.expected_approval:
        if not rep.ready or not args.schedule_sha256 or None in (args.speed, args.duration, args.settle):
            print("ERROR: READY=YES·schedule sha·speed/duration/settle 이 모두 있어야 승인 문자열을 만든다", file=sys.stderr)
            return 3
        p = cfg.raw["physical"]
        print(ArmedContext.expected_for(anchor_y=float(p["fixed_b_anchor_y"]), y_min=float(p["absolute_y_min"]),
                                        y_max=float(p["absolute_y_max"]), delta_limit=float(p["delta_y_limit"]),
                                        roll_abort=float(p["hard_abort_roll_deg"]), pitch_abort=float(p["hard_abort_pitch_deg"]),
                                        imu_stale_s=float(p["imu_stale_s"]), marker_stale_s=float(p["marker_stale_s"]),
                                        min_marker_frames=int(p["min_marker_frames_forward"]), forward_speed_mps=args.speed,
                                        forward_duration_s=args.duration, settle_s=args.settle,
                                        max_melon_count=int(p["max_melon_count"]), schedule_sha256=args.schedule_sha256,
                                        config_sha256=cfg.sha256, max_d_lateral_m=float(p["max_d_lateral_m"]),
                                        lateral_departure_frames=int(p["lateral_departure_consecutive_frames"]),
                                        lateral_departure_s=float(p["lateral_departure_min_duration_s"])))
        return 0
    print("\n".join(rep.lines()))
    print("dependency:", json.dumps(dep))
    print("marker detector config:", json.dumps({k: v for k, v in DETECTOR_CONFIG.items() if k in ("library", "family", "nthreads", "tag_size_m", "image_topic")}))
    if not dep["detector_capable"] or not dep["ros_capable"]:
        print("PREFLIGHT FAIL: 이 인터프리터로는 검출기/ROS 를 돌릴 수 없다 — 설치하지 말고 torch_env(PAYLOAD_RL_RUN_PY) 로 실행", file=sys.stderr)
        return 5
    if not rep.ready:
        print("PREFLIGHT FAIL: READY=NO", file=sys.stderr)
        return 2
    print("PREFLIGHT PASS (비이동)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
