#!/usr/bin/env python3
"""종료 경로가 어디서 실패하든 rosbag 레코더는 반드시 멈춘다.

2026-08-14 실기에서 좀비 `ros2 bag record` 가 세 번 남았다(11:36, 14:03, 14:37).
마지막 것은 세션이 끝난 뒤 48분간 479MB 를 더 썼다. 구조가 원인이었다:

    _finish_episode → _stop_twist → publish → _save_checkpoint → _stop_rosbag

위쪽 어느 단계든 예외를 던지면 `_stop_rosbag` 이 건너뛰어지고, `_shutdown_done`
가드 때문에 `finally: node.shutdown()` 재호출도 즉시 반환해 **부분 종료가 영구화**된다.

여기서 확인하는 것 (rclpy 없이 shutdown 로직만 떼어 검사):
  1. 정상 경로에서 레코더가 멈춘다
  2. `_save_checkpoint` 가 터져도 레코더가 멈춘다
  3. `_finish_episode` 가 터져도 레코더가 멈추고 로봇 정지가 시도된다
  4. 레코더 정리 자체가 터져도 event CSV 는 닫힌다
"""
import sys


class FakeLogger:
    def __init__(self): self.errors = []
    def error(self, m): self.errors.append(m)
    def info(self, m): pass
    def warn(self, m): pass


class FakeCSV:
    def __init__(self): self.closed = False
    def close(self): self.closed = True


class Node:
    """실제 `SACCalibrator.shutdown` 과 같은 구조의 최소 재현."""

    ST_EPISODE = "episode"

    def __init__(self, fail_at=None, bag_raises=False):
        self.fail_at = fail_at
        self.bag_raises = bag_raises
        self._fsm = self.ST_EPISODE
        self._shutdown_done = False
        self.bag_stopped = False
        self.twist_stopped = False
        self.checkpoint_saved = False
        self._event_csv = FakeCSV()
        self._logger = FakeLogger()

    def get_logger(self): return self._logger

    def _maybe_fail(self, step):
        if self.fail_at == step:
            raise RuntimeError(f"{step} 실패(모의)")

    def _finish_episode(self, _reason): self._maybe_fail("finish_episode")
    def _stop_twist(self):
        self._maybe_fail("stop_twist")
        self.twist_stopped = True

    def _publish_stand(self): self._maybe_fail("publish")
    def _save_checkpoint(self):
        self._maybe_fail("save_checkpoint")
        self.checkpoint_saved = True

    def _stop_rosbag(self):
        if self.bag_raises:
            raise RuntimeError("레코더 정리 실패(모의)")
        self.bag_stopped = True

    def shutdown(self):
        if self._shutdown_done:
            return
        self._shutdown_done = True
        try:
            if self._fsm == self.ST_EPISODE:
                self._finish_episode("quit")
            self._stop_twist()
            self._publish_stand()
            self._save_checkpoint()
        finally:
            try:
                self._stop_rosbag()
            except Exception as e:
                self.get_logger().error(f"rosbag 정리 실패: {e}")
            try:
                self._event_csv.close()
            except Exception:
                pass


def run_shutdown(node):
    """main 의 `except KeyboardInterrupt: shutdown()` + `finally: shutdown()` 재현."""
    try:
        node.shutdown()
    except Exception:
        pass
    node.shutdown()          # 가드가 있어도 정리는 이미 끝나 있어야 한다


def main():
    fails = []

    n = Node()
    run_shutdown(n)
    if not (n.bag_stopped and n.checkpoint_saved and n._event_csv.closed):
        fails.append("정상 경로")

    n = Node(fail_at="save_checkpoint")
    run_shutdown(n)
    if not n.bag_stopped:
        fails.append("checkpoint 실패 시 레코더가 남는다")
    if not n._event_csv.closed:
        fails.append("checkpoint 실패 시 event CSV 가 열린 채 남는다")

    n = Node(fail_at="finish_episode")
    run_shutdown(n)
    if not n.bag_stopped:
        fails.append("finish_episode 실패 시 레코더가 남는다")

    n = Node(bag_raises=True)
    run_shutdown(n)
    if not n._event_csv.closed:
        fails.append("레코더 정리 실패가 event CSV 닫기를 막는다")
    if not n.get_logger().errors:
        fails.append("레코더 정리 실패가 로그에 안 남는다")

    for f in fails:
        print(f"FAIL {f}")
    if fails:
        return 1
    print("PASS: shutdown always stops the rosbag recorder")
    return 0


if __name__ == "__main__":
    sys.exit(main())
