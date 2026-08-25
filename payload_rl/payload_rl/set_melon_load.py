#!/usr/bin/env python3
"""Persistent validation-load input: enter scheduled melon IDs or total kg once."""
import argparse
import json
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32, String

from payload_rl.melon_load_contract import load_validation_rows, resolve_entry


class LoadPublisher(Node):
    def __init__(self):
        super().__init__("set_melon_load")
        self.mass_pub = self.create_publisher(Float32, "/payload_rl/true_mass_kg", 10)
        self.load_pub = self.create_publisher(String, "/payload_rl/melon_load", 10)
        self._entry = None
        self._lock = threading.Lock()
        self.create_timer(0.5, self.publish_current)

    def set_entry(self, entry):
        with self._lock:
            self._entry = entry
        self.publish_current()

    def publish_current(self):
        with self._lock:
            entry = self._entry
        if entry is None:
            return
        payload = {"load_id": entry.load_id, "melon_ids": list(entry.melon_ids),
                   "true_mass_kg": entry.true_mass_kg, "added_g": entry.added_g}
        self.mass_pub.publish(Float32(data=float(entry.true_mass_kg)))
        self.load_pub.publish(String(data=json.dumps(payload)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--schedule", required=True)
    args = ap.parse_args()
    rows = load_validation_rows(args.schedule)
    rclpy.init()
    node = LoadPublisher()
    thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    thread.start()
    print("참외 번호(예: 4+6+7+8) 또는 전체 하중 kg(예: 10.312)을 입력합니다.")
    print("한 번 입력하면 다음 입력 전까지 2 Hz로 유지됩니다. q=종료")
    try:
        while rclpy.ok():
            value = input("melon IDs 또는 kg > ").strip()
            if value.lower() in ("q", "quit", "exit"):
                break
            try:
                entry = resolve_entry(value, rows)
            except ValueError as exc:
                print(f"  거부: {exc}")
                continue
            node.set_entry(entry)
            print(f"  ACK {entry.load_id}: {'+'.join(entry.melon_ids)}, "
                  f"{entry.true_mass_kg:.4f}kg — 이 하중 구간 동안 재입력 불필요")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
