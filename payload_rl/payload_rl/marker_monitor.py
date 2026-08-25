#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
marker_monitor.py — marker_accuracy_eval 와 짝을 이루는 실시간 모니터링 노드

`/marker_accuracy/state` (std_msgs/String, JSON) 토픽을 구독해 rich.live 로
실시간 표시한다. 메인 노드와는 별도 터미널에서 띄운다.

Usage:
    # 터미널 1: 메인 (입력 인터페이스)
    ros2 launch payload_rl marker_accuracy.launch.py

    # 터미널 2: 이 노드
    ros2 run payload_rl marker_monitor
"""

import json
import math
import sys
import threading
import time
from typing import Optional

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.table import Table
    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False


class MarkerMonitorNode(Node):
    """state JSON 을 구독하고 가장 최근 값을 보관한다."""

    def __init__(self):
        super().__init__("marker_monitor")
        self._lock = threading.Lock()
        self._latest: Optional[dict] = None
        self._latest_recv_t = 0.0
        # 기본값은 marker_accuracy_eval 용. SAC 실행을 보려면
        #   -p state_topic:=/payload_rl/marker_state
        self.state_topic = self.declare_parameter(
            "state_topic", "/marker_accuracy/state").value
        self.create_subscription(
            String, self.state_topic, self._state_cb, 10)
        self.get_logger().info(
            f"구독: {self.state_topic} — 발행하는 메인 노드가 "
            "실행 중인지 확인")

    def _state_cb(self, msg: String):
        try:
            payload = json.loads(msg.data)
        except Exception as e:
            self.get_logger().warn(f"json decode 실패: {e}")
            return
        with self._lock:
            self._latest = payload
            self._latest_recv_t = time.time()

    def get_state(self) -> Optional[dict]:
        with self._lock:
            return dict(self._latest) if self._latest else None

    def recv_age(self) -> float:
        with self._lock:
            if self._latest_recv_t == 0.0:
                return float("inf")
            return time.time() - self._latest_recv_t


# 조건 표시 — (색, 기호, 설명). 기호를 두는 이유는 색만으로 구분하면 색각 이상이나
# 흑백 캡쳐에서 A/B/C 가 같아 보이기 때문이다. 세 기호는 모양이 서로 뚜렷이 다르다.
# calibrator 로그도 같은 기호를 쓴다 (stationary_fsm) — 두 화면을 번갈아 보므로.
COND_STYLE = {
    "A": ("red",    "■", "무보정"),
    "B": ("yellow", "▲", "고정 보정"),
    "C": ("green",  "●", "RL 보정"),
    "P": ("cyan",   "◆", "pooled GP"),
    "O": ("magenta","◇", "contextual oracle GP"),
}


def render(state: Optional[dict], recv_age: float,
           topic: str = "/marker_accuracy/state") -> Panel:
    """state dict 를 rich.Panel 로 변환."""
    if state is None:
        return Panel(
            f"[red]state 토픽 ({topic}) 수신 안 됨.[/]\n"
            "발행 노드가 실행 중인지 확인:\n"
            "  /marker_accuracy/state  ← marker_accuracy_eval\n"
            "  /payload_rl/marker_state ← sac_calibrator (sac_stationary)",
            title="[red]NO DATA[/]", border_style="red")

    ui_state = state.get("ui_state", "UNKNOWN")
    label = state.get("ui_label", "")

    table = Table(show_header=False, box=None, expand=False)

    if state.get("melon_load_id"):
        expected_ids = "+".join(state.get("melon_ids", [])) or "empty"
        actual_ids = "+".join(state.get("melon_actual_ids", [])) or "미입력"
        expected_mass = state.get("melon_expected_mass_kg")
        actual_mass = state.get("melon_actual_mass_kg")
        matched = (tuple(state.get("melon_ids", [])) == tuple(state.get("melon_actual_ids", []))
                   and isinstance(actual_mass, (int, float))
                   and abs(actual_mass - expected_mass) <= 0.001)
        color = "green" if matched else "red"
        table.add_row("[bold]참외 하중[/]",
                      f"[{color}]예정 {expected_ids}, {expected_mass:.4f}kg | "
                      f"입력 {actual_ids}, {actual_mass if isinstance(actual_mass,(int,float)) else '?'}kg[/]")
        table.add_row("  구간", f"pass-load segment {state.get('melon_load_segment')}"
                      + ("  [green]ACK[/]" if matched else "  [red]입력 후 진행 가능[/]"))
        table.add_row("", "")

    # ── 평가 세션 헤더: 몇 번째 trial 이고 어떤 조건인지 ──
    cond = state.get("cond")
    if cond:
        style, mark, what = COND_STYLE.get(cond, ("white", "?", ""))
        warm = state.get("warmup")
        blk, nblk = state.get("block", -1), state.get("n_blocks", 0)
        where = ("[bold magenta]WARM-UP[/] (분석 제외)" if warm
                 else (f"블록 {blk}/{nblk}" if blk > 0 else ""))
        table.add_row(
            "[bold]조건[/]",
            f"[bold {style}]{mark} {cond}[/]  {what}"
            + (f"    {where}" if where else ""))
        done, tot = state.get("sched_done", 0), state.get("sched_total", 0)
        if tot:
            fill = int(24 * done / tot)
            bar = "█" * fill + "░" * (24 - fill)
            table.add_row(
                "  진행",
                f"[{style}]{bar}[/]  스케줄 [bold]{done}/{tot}[/]"
                f"   (시도 {state.get('trial', '?')})")
        off = state.get("cond_offsets")
        if off and len(off) == 3:
            table.add_row(
                "  출발 보정값",
                f"x [bold]{off[0]:+.3f}[/] m   y [bold]{off[1]:+.3f}[/] m   "
                f"mass [bold]{off[2]:.1f}[/] kg")
        table.add_row("", "")

    # ── 다음 trial 대기: 조작자가 움직여야 하는 순간이라 가장 크게 띄운다 ──
    # rich 는 대괄호를 마크업으로 읽는다 — 키 이름 [f] 는 반드시 \[ 로 escape 한다.
    # (escape 를 빼면 태그로 해석돼 화면에서 그냥 사라진다. 실제로 한 번 사라졌다.)
    if state.get("awaiting_operator"):
        table.add_row(
            "[bold reverse green] 다음 차례 [/]",
            "[bold green]▶ 로봇을 출발점으로 복귀시킨 뒤 \\[f] 또는 Enter[/]")
        table.add_row("", "")

    # ── 이동 목표: 지금 로봇을 어디로 옮겨야 하는지 ──
    target_d = state.get("target_d")
    target_y = state.get("target_y")
    if target_d is not None and target_y is not None:
        idx = state.get("target_idx", 0)
        tot = state.get("target_total", 0)
        done = state.get("done_count", 0)
        rem = state.get("remaining")
        side = "정면" if abs(target_y) < 1e-6 else (
            f"오른쪽 {abs(target_y):.2f}m" if target_y > 0
            else f"왼쪽 {abs(target_y):.2f}m")
        # 평가 세션에서는 위 헤더가 이미 진행바로 같은 것을 보여준다 — 두 번 쓰면
        # 화면만 길어지고 어느 쪽이 진짜인지 헷갈린다. 마커 정확도 도구에서만 쓴다.
        if not cond:
            table.add_row(
                "[bold]이동 목표[/]",
                f"[bold green]진행 {idx}/{tot}[/]   "
                f"완료 {done} · 남은 {rem if rem is not None else '?'}")
        table.add_row(
            "  목표 위치",
            f"거리 d = [bold]{target_d:.2f}[/] m   "
            f"횡 y = [bold]{target_y:+.2f}[/] m  ({side})")

        # 현재값과의 차이로 어느 방향으로 움직이면 되는지 안내한다
        if state.get("detected"):
            cur_y = state.get("last_y")
            cur_d = state.get("last_z")
            if cur_y is not None and cur_d is not None:
                dd = target_d - cur_d        # +면 더 멀리, -면 더 가깝게
                dy = target_y - cur_y        # +면 오른쪽, -면 왼쪽으로
                d_hint = ("도착" if abs(dd) < 0.05 else
                          (f"뒤로 {abs(dd):.2f}m" if dd > 0
                           else f"앞으로 {abs(dd):.2f}m"))
                y_hint = ("정렬" if abs(dy) < 0.03 else
                          (f"오른쪽 {abs(dy):.2f}m" if dy > 0
                           else f"왼쪽 {abs(dy):.2f}m"))
                cur_yaw = state.get("last_yaw")
                if cur_yaw is not None and not math.isnan(cur_yaw):
                    yaw_hint = ("[green]정면 OK[/]" if abs(cur_yaw) < 3.0
                                else f"[yellow]정면 정렬 ({cur_yaw:+.1f}°)[/]")
                else:
                    yaw_hint = "[dim]?[/]"
                table.add_row(
                    "  이동 안내",
                    f"d: [yellow]{d_hint}[/]    y: [yellow]{y_hint}[/]    "
                    f"yaw: {yaw_hint}")
        else:
            table.add_row(
                "  이동 안내", "[red]마커 미검출 — 위치 안내 불가[/]")
        table.add_row("", "")

    if ui_state == "CAPTURING":
        elapsed = state.get("capture_elapsed") or 0.0
        duration = state.get("capture_duration") or 10.0
        fill = int(20 * min(elapsed / duration, 1.0))
        bar = "█" * fill + "░" * (20 - fill)
        table.add_row("STATE",
                      f"[bold cyan]CAPTURING[/]  ({label})")
        table.add_row("진행",
                      f"{bar}  {elapsed:.1f} / {duration:.1f} s")
        table.add_row("Frames", f"{state.get('n_frames', 0)}")
    else:
        table.add_row("STATE",
                      f"[bold yellow]{ui_state}[/]  ({label})")
        table.add_row("", "")

    # detection 정보. 검출 중이면 색을 입힌다
    if state.get("detected"):
        age = state.get("age") or 0.0
        last_y = state.get("last_y")
        last_z = state.get("last_z")
        last_yaw = state.get("last_yaw")
        table.add_row(
            "현재값",
            f"y = [bold]{last_y:+.4f}[/] m   "
            f"d = [bold]{last_z:.4f}[/] m   "
            f"yaw = [bold]{last_yaw:+6.2f}[/]°")
        table.add_row(
            "detection age",
            f"{age:.2f} s  [green][OK][/]")
    else:
        table.add_row(
            "현재값",
            "[red][마커 검출 안됨][/] — 카메라 시야 확인")
        table.add_row("detection age",
                      f"{state.get('age', '?')} s  [red][LOST][/]")

    # 캡쳐 중이면 누적 통계도 같이 표시
    if state.get("capturing") and "y_mean" in state:
        table.add_row("", "")
        table.add_row(
            "누적 평균 (y)",
            f"μ = {state['y_mean']:+.4f}   "
            f"σ = {state['y_std']:.4f}")
        table.add_row(
            "누적 평균 (d)",
            f"μ = {state['z_mean']:.4f}    "
            f"σ = {state['z_std']:.4f}")
        table.add_row(
            "누적 평균 (yaw)",
            f"μ = {state['yaw_mean']:+.2f}°   "
            f"σ = {state['yaw_std']:.3f}°")

    # state 수신 경과 시간
    if recv_age > 1.0:
        table.add_row("", "")
        table.add_row(
            "[yellow]state 수신 지연[/]",
            f"{recv_age:.1f}s  ← 메인 노드 응답 없음")

    # 테두리는 "지금 사람이 움직여야 하는가" 를 가장 먼저 알린다.
    # 대기(초록) > 캡쳐 중(청록) > 그 외(노랑). 조건 색은 본문·제목에서 쓰고 테두리엔
    # 안 쓴다 — 테두리까지 조건 색이면 "내 차례인가" 와 "무슨 조건인가" 가 섞여 보인다.
    if state.get("awaiting_operator"):
        border, title = "green", "[bold reverse green] 다음 차례 — 복귀 후 \\[f] [/]"
    elif ui_state == "CAPTURING":
        border, title = "cyan", "[bold cyan]MARKER MONITOR — CAPTURING[/]"
    else:
        border, title = "yellow", "[bold yellow]MARKER MONITOR[/]"
    if cond:
        style, mark, _ = COND_STYLE.get(cond, ("white", "?", ""))
        title += f"   [bold {style}]{mark} 조건 {cond}[/]"
    return Panel(table, title=title, border_style=border)


def main(args=None):
    if not _HAS_RICH:
        print("rich 미설치. pip install rich")
        sys.exit(1)

    rclpy.init(args=args)
    node = MarkerMonitorNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    console = Console()
    try:
        with Live(console=console, refresh_per_second=5,
                  screen=False) as live:
            while rclpy.ok():
                state = node.get_state()
                age = node.recv_age()
                live.update(render(state, age, node.state_topic))
                time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
