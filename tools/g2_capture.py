#!/usr/bin/env python3
"""Stationary 29D proprioception capture; this node never publishes motion."""
import argparse
import json
import math
import threading
import time

import numpy as np
import rclpy
from sensor_msgs.msg import Imu, JointState
from rclpy.node import Node


class Capture(Node):
    def __init__(self):
        super().__init__("melon_g2_capture")
        self.lock = threading.Lock()
        self.att = None
        self.joint = None
        self.create_subscription(Imu, "/mcu/state/imu", self.imu_cb, 50)
        self.create_subscription(JointState, "/mcu/state/jointURDF", self.joint_cb, 25)

    def imu_cb(self, msg):
        q = msg.orientation
        sinr = 2 * (q.w*q.x + q.y*q.z); cosr = 1 - 2*(q.x*q.x + q.y*q.y)
        sinp = 2 * (q.w*q.y - q.z*q.x)
        roll = math.degrees(math.atan2(sinr, cosr))
        pitch = math.degrees(math.asin(max(-1., min(1., sinp))))
        with self.lock:
            self.att = [roll, pitch, msg.angular_velocity.x,
                        msg.angular_velocity.y, msg.angular_velocity.z]

    def joint_cb(self, msg):
        p = list(msg.position[:12]); v = list(msg.velocity[:12])
        if len(p) == 12 and len(v) == 12:
            with self.lock: self.joint = p + v

    def sample(self):
        with self.lock:
            return None if self.att is None or self.joint is None else self.att + self.joint


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seconds", type=float, default=20.)
    args = ap.parse_args()
    rclpy.init(); node = Capture()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True); spin.start()
    windows = []
    try:
        for cycle in range(8):
            order = (0, 1) if cycle % 2 == 0 else (1, 0)
            for label in order:
                name = "EMPTY" if label == 0 else "FULL L7 (#1-#7)"
                input(f"cycle {cycle+1}/8: {name} 상태를 확인하고 Enter (정지 유지) ")
                deadline = time.monotonic() + args.seconds; samples = []
                while time.monotonic() < deadline:
                    value = node.sample()
                    if value is not None and np.all(np.isfinite(value)): samples.append(value)
                    time.sleep(.04)
                if len(samples) < 50: raise RuntimeError(f"sensor samples insufficient: {len(samples)}")
                windows.append({"cycle": cycle, "label": label,
                                "features": np.median(np.asarray(samples), axis=0).tolist(),
                                "n_samples": len(samples)})
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"schema":"payload_rl.g2_windows.v1", "windows":windows}, f, indent=2)
        print(f"saved {args.output}")
    finally:
        node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__": main()
