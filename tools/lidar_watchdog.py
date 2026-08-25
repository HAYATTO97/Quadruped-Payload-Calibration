#!/usr/bin/env python3
"""LiDAR 드라이버를 소유하고, 클라우드가 끊기면 되살린다.

**왜 필요한가** — 2026-08-14 실기에서 Unitree L2 드라이버가 기동 5분 만에
`/unilidar/cloud` 발행을 멈췄다. 프로세스는 살아 있고 ping 도 정상이라 겉으로는
멀쩡해 보인다. 54회 세션은 1.5~2.5시간이라 그 사이 몇 번이고 다시 멎을 수 있고,
그때마다 조작자가 알아채고 수동 재기동해야 하면 세션이 진행되지 않는다.

**무엇을 하지 않는가** — 안전 판정을 대신하지 않는다. 주행 중 동결은 `LidarWallGuard`
가 `lidar_frozen` 으로 이미 중단시키고 그 trial 은 폐기된다. 이 워치독은 **다음 trial
을 위해 드라이버를 살려 두는 것**이 일이다. 둘은 별개의 방어선이다.

**드라이버를 소유한다** — 밖에서 띄운 드라이버를 감시만 하면, 재기동한 순간 소유자가
갈려 터미널이 꼬이고 중복 노드가 뜬다. 그래서 시작할 때 기존 드라이버를 정리하고
직접 띄운다. Ctrl-C 하면 드라이버도 같이 내린다.

**기록** — 모든 재기동을 CSV 로 남긴다. 사후에 "어느 trial 이 드라이버 재기동 구간에
걸쳐 있었나" 를 시각으로 대조할 수 있어야 한다. 이 기록이 없으면 이상한 trial 을
설명할 방법이 없다.

사용:
    bash scripts/lidar_watchdog.sh                  # 기본값으로
    bash scripts/lidar_watchdog.sh --stall-sec 3.0  # 임계 조정
"""
import argparse
import csv
import os
import signal
import subprocess
import sys
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEFAULT_LOG_DIR = os.path.join(ROOT, "results", "payload_rl", "lidar_room")


class DriverSupervisor:
    """드라이버 프로세스 그룹의 기동·종료를 맡는다."""

    def __init__(self, launch_cmd, logger):
        self.launch_cmd = launch_cmd
        self.log = logger
        self.proc = None

    def kill_strays(self):
        """밖에서 띄운 드라이버를 정리한다 — 소유자는 하나여야 한다."""
        subprocess.run(["pkill", "-f", "unitree_lidar_ros2_node"],
                       check=False)
        time.sleep(1.5)

    def start(self):
        # 자체 프로세스 그룹으로 띄운다. `ros2 run` 은 실제 노드를 자식으로 낳는데,
        # 부모만 죽이면 노드가 고아로 남아 새 드라이버와 같은 토픽을 다툰다
        # (08-14 실측: 부모에 SIGINT 를 줘도 자식이 살아남았다).
        self.proc = subprocess.Popen(
            self.launch_cmd, cwd=ROOT, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log(f"드라이버 기동 pid={self.proc.pid}")

    def stop(self):
        if self.proc is None or self.proc.poll() is not None:
            return
        pgid = os.getpgid(self.proc.pid)
        for sig, wait in ((signal.SIGINT, 3.0), (signal.SIGTERM, 3.0),
                          (signal.SIGKILL, 1.0)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return
            deadline = time.time() + wait
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    return
                time.sleep(0.1)
        self.proc = None

    def restart(self):
        self.stop()
        self.kill_strays()
        self.start()


class LidarWatchdog(Node):
    def __init__(self, args):
        super().__init__("lidar_watchdog")
        self.a = args
        self.last_cloud = time.time()
        self.n_clouds = 0
        self.restarts = 0
        self.consecutive_failures = 0
        self.stalled_since = None
        self.next_restart_allowed = 0.0

        os.makedirs(args.log_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(args.log_dir, f"lidar_watchdog_{stamp}.csv")
        self.csv = open(self.csv_path, "w", buffering=1, newline="")
        self.writer = csv.writer(self.csv)
        self.writer.writerow(["wall_time", "iso", "event", "detail"])

        self.driver = DriverSupervisor(
            ["bash", os.path.join(ROOT, "scripts", "lidar_up.sh")],
            lambda m: self.record("driver", m))

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(PointCloud2, args.topic, self._on_cloud, qos)
        self.create_timer(0.5, self._tick)

        self.record("start", f"topic={args.topic} stall={args.stall_sec}s "
                             f"grace={args.startup_grace_sec}s")
        self.driver.kill_strays()
        self.driver.start()
        self.grace_until = time.time() + args.startup_grace_sec

    def record(self, event, detail=""):
        now = time.time()
        iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now))
        self.writer.writerow([f"{now:.3f}", iso, event, detail])
        self.get_logger().info(f"[{event}] {detail}")

    def _on_cloud(self, _msg):
        self.last_cloud = time.time()
        self.n_clouds += 1
        if self.stalled_since is not None:
            gap = self.last_cloud - self.stalled_since
            self.record("recovered", f"중단 {gap:.1f}s 뒤 클라우드 복귀")
            self.stalled_since = None
            self.consecutive_failures = 0

    def _tick(self):
        now = time.time()
        age = now - self.last_cloud
        if now < self.grace_until:
            return
        if age <= self.a.stall_sec:
            return
        if self.stalled_since is None:
            self.stalled_since = self.last_cloud
            self.record("stall", f"{self.a.topic} 무수신 {age:.1f}s")
        if now < self.next_restart_allowed:
            return
        if self.restarts >= self.a.max_restarts:
            self.record("giveup",
                        f"재기동 {self.restarts}회 초과 — 사람이 봐야 한다")
            self.next_restart_allowed = now + 60.0
            return
        self.restarts += 1
        self.consecutive_failures += 1
        self.record("restart", f"#{self.restarts} (무수신 {age:.1f}s)")
        self.driver.restart()
        # 재기동 직후엔 복구까지 시간이 걸린다 — 그 사이 또 재기동하면 계속 죽는다.
        self.grace_until = now + self.a.startup_grace_sec
        self.next_restart_allowed = now + self.a.cooldown_sec
        self.last_cloud = now

    def close(self):
        self.record("stop", f"클라우드 {self.n_clouds}개, 재기동 {self.restarts}회")
        self.driver.stop()
        try:
            self.csv.close()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", default="/unilidar/cloud")
    ap.add_argument("--stall-sec", type=float, default=3.0,
                    help="이 시간 무수신이면 동결로 본다 (정상 7.6Hz)")
    ap.add_argument("--startup-grace-sec", type=float, default=25.0,
                    help="기동 직후 이 시간은 판정하지 않는다")
    ap.add_argument("--cooldown-sec", type=float, default=30.0,
                    help="연속 재기동 최소 간격")
    ap.add_argument("--max-restarts", type=int, default=40,
                    help="세션 전체 재기동 상한 (넘으면 사람 호출)")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR)
    a = ap.parse_args()

    rclpy.init()
    node = LidarWatchdog(a)
    print(f"[watchdog] 기록: {node.csv_path}")
    print("[watchdog] Ctrl-C 하면 드라이버도 같이 내려갑니다.")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass                      # Ctrl-C 나 SIGTERM — 아래에서 드라이버를 내린다
    finally:
        node.close()              # 드라이버 종료가 최우선이라 먼저 부른다
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
