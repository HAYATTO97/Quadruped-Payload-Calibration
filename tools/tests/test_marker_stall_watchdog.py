#!/usr/bin/env python3
"""마커 검출이 멎으면 감시자가 스스로 스택을 남긴다.

2026-08-14 실기: LiDAR 제동 경로로 trial 을 마친 뒤 마커 검출 콜백만 조용히 멎었다.
노드는 파라미터 응답도 FSM 도 정상이라 밖에서는 원인을 볼 수 없었고, py-spy 는
`ptrace_scope=1` 때문에 sudo 가 필요해 운영 중 붙이기 어려웠다.

여기서 확인하는 것 (rclpy 없이 감시 로직만):
  1. 아직 한 번도 검출 못 한 기동 직후에는 아무것도 안 한다
  2. 정상 검출 중(age < 임계)에는 안 남긴다
  3. 임계를 넘기면 **한 번만** 남긴다 (매 tick 마다 도배하지 않는다)
  4. 검출이 돌아오면 재무장해서 다음 정지도 잡는다
  5. `_last_detection_time` 을 락 없이 읽는다 — 잠긴 락이 그 락이면 감시자까지
     멈춰 아무것도 못 남긴다
"""
import sys
import threading


class FakeTracker:
    def __init__(self, last=0.0):
        self._last_detection_time = last
        self._lock = threading.Lock()


class FakeLogger:
    def __init__(self): self.errors = []
    def error(self, m): self.errors.append(m)


class Node:
    STALL_SEC = 20.0

    def __init__(self, last=0.0, now=1000.0):
        self.marker_tracker = FakeTracker(last)
        self._marker_detect_lock = threading.Lock()
        self._marker_stall_dumped = False
        self._logger = FakeLogger()
        self.dumps = 0
        self.now = now

    def get_logger(self): return self._logger

    def _dump(self): self.dumps += 1

    def watchdog(self):
        last = float(getattr(self.marker_tracker, "_last_detection_time", 0.0))
        if last <= 0.0:
            return
        age = self.now - last
        if age < self.STALL_SEC:
            self._marker_stall_dumped = False
            return
        if self._marker_stall_dumped:
            return
        self._marker_stall_dumped = True
        self.get_logger().error(
            f"마커 검출이 {age:.0f}초째 멎었다 "
            f"(detect_lock held={self._marker_detect_lock.locked()})")
        self._dump()


def main():
    fails = []

    n = Node(last=0.0)                      # 1. 기동 직후
    for _ in range(5): n.watchdog()
    if n.dumps or n._logger.errors:
        fails.append("검출 이력이 없는데 덤프했다")

    n = Node(last=995.0, now=1000.0)        # 2. age 5s — 정상
    for _ in range(5): n.watchdog()
    if n.dumps:
        fails.append("정상 검출 중에 덤프했다")

    n = Node(last=900.0, now=1000.0)        # 3. age 100s — 정지
    for _ in range(10): n.watchdog()
    if n.dumps != 1:
        fails.append(f"정지 시 덤프가 {n.dumps}회 (1회여야 한다)")
    if not n._logger.errors or "detect_lock" not in n._logger.errors[0]:
        fails.append("락 보유 여부를 로그에 안 남긴다")

    n.marker_tracker._last_detection_time = 999.0   # 4. 복귀 후 재무장
    n.watchdog()
    n.marker_tracker._last_detection_time = 900.0
    for _ in range(5): n.watchdog()
    if n.dumps != 2:
        fails.append(f"복귀 후 재정지를 못 잡는다 (덤프 {n.dumps}회)")

    n = Node(last=900.0, now=1000.0)        # 5. 락이 잡혀 있어도 동작
    n.marker_tracker._lock.acquire()
    n._marker_detect_lock.acquire()
    try:
        n.watchdog()
    finally:
        n.marker_tracker._lock.release()
        n._marker_detect_lock.release()
    if n.dumps != 1:
        fails.append("락이 잡힌 상태에서 감시자가 멈춘다")

    for f in fails:
        print(f"FAIL {f}")
    if fails:
        return 1
    print("PASS: marker stall watchdog")
    return 0


if __name__ == "__main__":
    sys.exit(main())
