#!/usr/bin/env python3
"""드라이버가 멎었을 때 room node 가 옛 점군을 새 값인 척 내보내지 않는지 검증한다.

2026-08-14 14:07 실기 결함: `/unilidar/cloud` 가 멈췄는데 `_cb_cloud` 가 안 불리니
`_buf` 는 비워지지 않았고, `_tick` 은 같은 점군을 계속 재피팅해 `valid=1` 과 고정
거리 4.33m 를 5Hz 로 발행했다. 하류의 신선도 검사는 **state 수신 시각** 기준이라
전부 통과했고, 로봇은 정지 문턱에 닿지 못한 채 타임아웃까지 벽으로 전진했다.

여기서 확인하는 것:
  1. 마지막 클라우드 **도착 시각**이 --max-cloud-age 를 넘으면 동결 경로로 간다
  2. 도착이 신선하면 평소 계측 경로가 그대로 돈다
  3. 동결이 풀리면 상태가 복구된다 (한 번 동결됐다고 계속 막히지 않는다)
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import rclpy                                                      # noqa: E402
from lidar_room_node import LidarRoomNode, parse_args             # noqa: E402

fails = []


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


def make_node(td):
    a = parse_args(["--fit", "0,90", "--exclude", "none", "--log-dir", td,
                    "--max-cloud-age", "0.5"])
    node = LidarRoomNode(a)
    node._grav = np.array([0.0, 0.0, 9.81])
    return node


def run():
    rclpy.init()
    try:
        with tempfile.TemporaryDirectory() as td:
            node = make_node(td)
            calls = {"stale": [], "downstream": []}
            node._publish_stale = lambda *a, **k: calls["stale"].append(a)
            # 게이트 뒤 첫 하류 단계 — 기준 설정. 여기까지 왔으면 통과한 것이다.
            node._set_reference = lambda Q: calls["downstream"].append(len(Q))
            # 4m 앞 벽 모양 점군 (원점 근처 점은 prep 이 걸러낸다)
            span = np.linspace(-2.0, 2.0, 600)
            points = np.column_stack(
                [np.full_like(span, 4.0), span, np.zeros_like(span)])
            now = node.get_clock().now().nanoseconds * 1e-9

            # 1. 클라우드가 3초째 안 들어온다 — 점군은 그대로 있어도 동결이다.
            node._parse_window = lambda: (points, now - 3.0, now - 3.0)
            node._tick()
            check("늙은 클라우드는 동결 경로로 간다",
                  len(calls["stale"]) == 1 and not calls["downstream"],
                  f"stale={len(calls['stale'])} 하류={len(calls['downstream'])}")

            # 2. 방금 도착한 클라우드는 평소대로 계측한다.
            node._parse_window = lambda: (
                points, node.get_clock().now().nanoseconds * 1e-9 - 0.1,
                node.get_clock().now().nanoseconds * 1e-9 - 0.1)
            node._tick()
            check("신선한 클라우드는 게이트를 지나 하류로 간다",
                  len(calls["stale"]) == 1 and len(calls["downstream"]) == 1,
                  f"stale={len(calls['stale'])} 하류={len(calls['downstream'])}")
            check("동결 카운터가 복구 시 0 으로 돌아온다",
                  node._stale_ticks == 0, node._stale_ticks)

            # 3. 다시 멎으면 다시 잡는다 (한 번 복구했다고 눈감지 않는다).
            node._parse_window = lambda: (points, now - 9.0, now - 9.0)
            node._tick()
            check("재동결도 다시 잡는다", len(calls["stale"]) == 2,
                  len(calls["stale"]))

            node.destroy_node()
    finally:
        rclpy.shutdown()

    print("PASS: room node cloud freeze gate" if not fails
          else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
