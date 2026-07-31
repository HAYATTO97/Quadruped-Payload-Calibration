#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""실측 하중(저울) 입력기 — 새 터미널서 실행, 매 ep 전 측정 kg 입력 (2026-06-12).

sac_calibrator 가 /payload_rl/true_mass_kg 를 구독해 로그/평가 전용으로 저장.
정책 obs 에는 절대 들어가지 않음 (배포 시 측정 불가 가정 일관성).

사용:
  ros2 run payload_rl set_true_mass        # 또는
  python3 -m payload_rl.set_true_mass
  → 매 에피소드 시작 전 측정값(kg) 입력 후 Enter. 'q' 로 종료.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32


def main():
    rclpy.init()
    node = Node("set_true_mass")
    pub = node.create_publisher(Float32, "/payload_rl/true_mass_kg", 10)
    print("=" * 50)
    print(" 실측 하중 입력기 (로그/평가 전용 — obs 미사용)")
    print(" 매 ep 시작 전 저울 측정값(kg) 입력 후 Enter. 'q'=종료")
    print("=" * 50)
    try:
        while rclpy.ok():
            s = input("측정 하중 (kg) > ").strip()
            if s.lower() in ("q", "quit", "exit"):
                break
            try:
                m = float(s)
            except ValueError:
                print("  숫자를 입력하세요 (예: 9.35)")
                continue
            pub.publish(Float32(data=m))
            print(f"  → publish: {m:.3f} kg")
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
