#!/usr/bin/env python3
"""Read-only preflight for LiDAR front-wall stop tests."""

import argparse
import sys
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

sys.path.insert(0, __file__.rsplit("/tools/", 1)[0] + "/payload_rl")
from payload_rl.lidar_wall_guard import snapshot_from_state  # noqa: E402
from payload_rl.lidar_preflight import qualify  # noqa: E402


class Probe(Node):
    def __init__(self):
        super().__init__("lidar_longrange_preflight")
        self.samples = []
        self.create_subscription(Float64MultiArray, "/lidar_room/state", self.cb, 10)

    def cb(self, msg):
        sample = snapshot_from_state(msg.data, time.time())
        if sample is not None:
            self.samples.append(sample)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start_m", type=float)
    ap.add_argument("--tolerance", type=float, default=0.5)
    ap.add_argument("--max-rms", type=float, default=0.05)
    ap.add_argument("--window", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=8.0)
    a = ap.parse_args()
    rclpy.init()
    n = Probe()
    end = time.time() + a.timeout
    first_t = None
    while time.time() < end:
        rclpy.spin_once(n, timeout_sec=0.2)
        if n.samples and first_t is None:
            first_t = n.samples[0].recv_time
        if first_t is not None and n.samples[-1].recv_time - first_t >= a.window:
            break
    samples = list(n.samples)
    n.destroy_node(); rclpy.shutdown()
    if not samples:
        print("PREFLIGHT FAIL — 이동 금지")
        print("  - v3 /lidar_room/state 없음 — room node를 새 코드로 재기동할 것")
        return 1
    report = qualify(
        samples, a.start_m, window_sec=a.window,
        start_tolerance_m=a.tolerance, max_rms_m=a.max_rms)
    print(f"  window={report.duration:.2f}s n={report.n} "
          f"valid={report.valid_rate*100:.1f}% max_gap={report.max_gap:.3f}s")
    print(f"  x={report.x_mean:.3f}±{report.x_sd*100:.2f}cm "
          f"max_step={report.max_step*100:.2f}cm epochs={report.epochs}")
    print(f"  rms median=({report.rms_front_median*100:.2f},"
          f"{report.rms_side_median*100:.2f})cm")
    # 동결은 sd·gap·유효율을 **좋게** 만든다. 위 줄만 보면 만점으로 읽히므로
    # 직전과 값이 완전히 같은 프레임의 최장 연속 길이를 따로 찍는다.
    print(f"  최장 동일값 연속={report.max_frozen_run}프레임 "
          f"(살아있는 센서는 0~1)")
    if not report.passed:
        print("PREFLIGHT FAIL — 이동 금지")
        for reason in report.reasons:
            print(f"  - {reason}")
        return 1
    print("PREFLIGHT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
