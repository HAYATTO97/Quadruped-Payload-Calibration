#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""보정값(offset/mass)을 바꾼 뒤 로봇 자세가 정착하는 데 걸리는 시간을 측정한다.

배경: 3-way 평가에서 각 세션 첫 trial 이 다른 설정으로 측정된 결함이 있었고, 조건을 매 trial
바꾸는 RCB 설계로 가면 모든 trial 이 같은 상태가 된다. 그래서 trial 시작 apply 뒤에 정착 대기
(`ss_pre_standstill_settle_sec`)를 넣어야 하는데, 그 값의 근거가 없다. 이 스크립트가 그 근거다.

측정 방법: 로봇을 세워 둔 상태에서 `/set_param` 으로 PC_PEXTB_X/Y·PAYLOAD_MASS 를 계단 변화시키고,
`/mcu/state/imu` 의 roll/pitch 를 계속 기록한다. 각 전환마다 마지막 구간을 정착값으로 보고,
신호가 정착값 ±tol 밴드 안에 완전히 들어온 시각을 정착 시간으로 잡는다.

로봇은 **걷지 않는다**. 서 있는 상태에서 파라미터만 바꾼다 (평가 세션이 하는 것과 동일한 조작).

사용:
    # 로봇 stand 상태로 만든 뒤 (기존 스크립트로), ROS 환경 source 후
    python3 tools/measure_settle.py --repeat 3 --dwell 20
    python3 tools/measure_settle.py --transitions A-B,B-C,C-A --dwell 30 --tol 0.10

출력: results/settle_YYYYMMDD_HHMMSS/{timeseries.csv, summary.txt}
"""
import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState

try:
    from ghost_manager_interfaces.srv import SetParam as SetParamSrv
except ImportError:
    SetParamSrv = None


def quaternion_to_rpy_deg(x, y, z, w):
    """sac_calibrator 가 쓰는 것과 같은 변환 (payload_rl.common 과 동일 식)."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = (math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0
             else math.asin(sinp))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


# 3-way 평가의 조건 설정 (offset_x, offset_y, mass)
# C 는 정책이 매 trial 조금씩 다른 값을 내므로 06-12 평균값을 대표로 쓴다.
CONDITIONS = {
    "A": (0.0, 0.0, 8.0),
    "B": (0.0, -0.03, 9.0),
    "C": (0.0049, -0.0184, 7.88),
}


class SettleMeasurer(Node):
    def __init__(self, args):
        super().__init__("settle_measurer")
        self.args = args
        self._cbg = ReentrantCallbackGroup()
        self.roll = self.pitch = float("nan")
        self.joint_pos = []
        self._samples = []          # (t, roll, pitch, phase)
        self._phase = "idle"
        self._t0 = time.time()

        self.create_subscription(Imu, "/mcu/state/imu", self._imu_cb, 50,
                                 callback_group=self._cbg)
        self.create_subscription(JointState, "/mcu/state/jointURDF",
                                 self._joint_cb, 25, callback_group=self._cbg)
        self._cli = None
        if SetParamSrv is not None:
            self._cli = self.create_client(SetParamSrv, "/set_param",
                                           callback_group=self._cbg)

    # ── 콜백 ──
    def _imu_cb(self, msg):
        q = msg.orientation
        r, p, _ = quaternion_to_rpy_deg(q.x, q.y, q.z, q.w)
        if math.isnan(r):
            return
        self.roll, self.pitch = r, p
        self._samples.append((time.time() - self._t0, r, p, self._phase))

    def _joint_cb(self, msg):
        self.joint_pos = list(msg.position)

    # ── 파라미터 적용 ──
    def apply_config(self, ox, oy, mass) -> bool:
        if self._cli is None:
            self.get_logger().error(
                "/set_param 클라이언트 없음 (ghost_manager_interfaces 미설치). 중단.")
            return False
        if not self._cli.wait_for_service(timeout_sec=3.0):
            self.get_logger().error("/set_param 서비스 없음. ghost manager 확인.")
            return False
        futures = []
        for name, val in (("PC_PEXTB_X", ox), ("PC_PEXTB_Y", oy),
                          ("PAYLOAD_MASS", mass)):
            req = SetParamSrv.Request()
            req.param.name = name
            req.param.val = [float(val)]
            futures.append((name, self._cli.call_async(req)))
        ok = True
        deadline = time.time() + 3.0
        for name, fut in futures:
            while not fut.done() and time.time() < deadline:
                time.sleep(0.005)
            if not fut.done():
                self.get_logger().warn(f"/set_param {name} timeout")
                ok = False
                continue
            res = fut.result()
            if res is not None and hasattr(res, "result") and not res.result:
                self.get_logger().warn(f"/set_param {name} rejected")
                ok = False
        return ok

    def wait_stable(self, sec: float, label: str) -> bool:
        """sec 초 동안 대기하며 샘플을 모은다. 위험 자세면 False."""
        self._phase = label
        end = time.time() + sec
        while time.time() < end:
            if not math.isnan(self.roll) and abs(self.roll) > self.args.abort_deg:
                self.get_logger().error(
                    f"roll {self.roll:+.2f}° > 중단 임계 {self.args.abort_deg}° — 즉시 복구")
                return False
            time.sleep(0.05)
        self._phase = "idle"
        return True

    # ── 분석 ──
    def settle_time(self, t_apply: float, t_end: float):
        """정착 시간 = 신호가 정착값 ±tol 밴드를 마지막으로 벗어난 시각(적용 시점 기준).

        정착값은 구간 마지막 `ref_window` 초의 평균으로 잡는다.
        """
        seg = [(t, r, p) for t, r, p, _ in self._samples if t_apply <= t <= t_end]
        if len(seg) < 20:
            return None
        ref_start = t_end - self.args.ref_window
        ref = [r for t, r, _ in seg if t >= ref_start]
        if not ref:
            return None
        r_final = sum(ref) / len(ref)
        band = self.args.tol
        t_last_out = None
        for t, r, _ in seg:
            if abs(r - r_final) > band:
                t_last_out = t
        peak = max(abs(r - r_final) for _, r, _ in seg)
        noise = (max(ref) - min(ref)) / 2.0
        return {
            "r_final": r_final,
            "settle_sec": 0.0 if t_last_out is None else t_last_out - t_apply,
            "peak_dev_deg": peak,
            "ref_noise_deg": noise,
            "n": len(seg),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--transitions", default="A-B,B-C,C-A,A-C,C-B,B-A",
                    help="측정할 전환 목록. 'A-A' 를 넣으면 무변화 대조군(노이즈 밴드) 측정")
    ap.add_argument("--repeat", type=int, default=3, help="각 전환 반복 횟수")
    ap.add_argument("--dwell", type=float, default=20.0,
                    help="적용 후 기록 시간(s). 정착 시간보다 충분히 길어야 한다")
    ap.add_argument("--pre", type=float, default=5.0,
                    help="전환 전 안정 대기(s) — 시작 상태를 정착시킨다")
    ap.add_argument("--tol", type=float, default=0.10,
                    help="정착 판정 밴드(도). 06-12 조건 내 roll sd 0.08~0.20° 를 근거로 0.10 기본")
    ap.add_argument("--ref-window", type=float, default=5.0,
                    help="정착값을 구할 구간 끝 길이(s)")
    ap.add_argument("--abort-deg", type=float, default=5.0,
                    help="이 roll 을 넘으면 즉시 복구·중단 (노드의 fall 임계 8° 보다 보수적)")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    pairs = []
    for tok in args.transitions.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, _, b = tok.partition("-")
        if a not in CONDITIONS or b not in CONDITIONS:
            print(f"알 수 없는 전환: {tok} (A/B/C 만 가능)")
            return 2
        pairs.append((a, b))

    out = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), os.pardir, "results",
        "settle_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)

    rclpy.init()
    node = SettleMeasurer(args)
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    import threading
    threading.Thread(target=ex.spin, daemon=True).start()

    print("IMU 대기...")
    for _ in range(100):
        if not math.isnan(node.roll):
            break
        time.sleep(0.1)
    if math.isnan(node.roll):
        print("IMU (/mcu/state/imu) 수신 없음 — 로봇/MCU 확인. 중단.")
        node.destroy_node(); rclpy.shutdown(); return 1

    print(f"시작 roll={node.roll:+.3f}° pitch={node.pitch:+.3f}°")
    print(f"전환 {len(pairs)}종 × {args.repeat}회, 전환당 {args.pre + args.dwell:.0f}s "
          f"→ 예상 {len(pairs) * args.repeat * (args.pre + args.dwell) / 60:.0f}분\n")

    results = []
    aborted = False
    try:
        for rep in range(args.repeat):
            for a, b in pairs:
                if aborted:
                    break
                # 시작 상태로 맞추고 정착시킨다
                if not node.apply_config(*CONDITIONS[a]):
                    print("  적용 실패 — 중단"); aborted = True; break
                if not node.wait_stable(args.pre, f"pre_{a}"):
                    aborted = True; break

                # 계단 변화
                t_apply = time.time() - node._t0
                if not node.apply_config(*CONDITIONS[b]):
                    print("  적용 실패 — 중단"); aborted = True; break
                if not node.wait_stable(args.dwell, f"{a}to{b}_r{rep+1}"):
                    aborted = True; break
                t_end = time.time() - node._t0

                st = node.settle_time(t_apply, t_end)
                if st is None:
                    print(f"  [{rep+1}] {a}→{b}: 샘플 부족")
                    continue
                results.append((rep + 1, a, b, st))
                print(f"  [{rep+1}] {a}→{b}: 정착 {st['settle_sec']:5.2f}s  "
                      f"최대이탈 {st['peak_dev_deg']:5.3f}°  "
                      f"정착값 {st['r_final']:+.3f}°  "
                      f"정착구간 노이즈 ±{st['ref_noise_deg']:.3f}°")
    except KeyboardInterrupt:
        print("\n중단 요청")
    finally:
        print("\n원래 설정(A) 복구...")
        node.apply_config(*CONDITIONS["A"])
        time.sleep(1.0)

        ts_path = os.path.join(out, "timeseries.csv")
        with open(ts_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_sec", "roll_deg", "pitch_deg", "phase"])
            for t, r, p, ph in node._samples:
                w.writerow([f"{t:.4f}", f"{r:.5f}", f"{p:.5f}", ph])

        lines = []
        lines.append(f"정착 시간 측정 — {datetime.now().isoformat(timespec='seconds')}")
        lines.append(f"tol={args.tol}° dwell={args.dwell}s pre={args.pre}s "
                     f"ref_window={args.ref_window}s repeat={args.repeat}")
        lines.append(f"샘플 {len(node._samples)}개, 중단여부={aborted}")
        lines.append("")
        lines.append("rep  전환   정착(s)  최대이탈(°)  정착roll(°)  노이즈(±°)")
        for rep, a, b, st in results:
            lines.append(f"{rep:3d}  {a}→{b}  {st['settle_sec']:7.2f}  "
                         f"{st['peak_dev_deg']:10.3f}  {st['r_final']:+10.3f}  "
                         f"{st['ref_noise_deg']:9.3f}")
        if results:
            by = {}
            for _, a, b, st in results:
                by.setdefault(f"{a}→{b}", []).append(st["settle_sec"])
            lines.append("")
            lines.append("전환별 정착 시간 (s)")
            worst = 0.0
            for k, v in by.items():
                lines.append(f"  {k}: 평균 {sum(v)/len(v):.2f}  최대 {max(v):.2f}  n={len(v)}")
                worst = max(worst, max(v))
            lines.append("")
            lines.append(f"최악 전환 정착 시간 = {worst:.2f}s")
            lines.append(f"→ 권장 ss_pre_standstill_settle_sec = {worst * 1.5:.1f}s "
                         f"(최악값 × 1.5 안전마진)")
            lines.append("→ ss_post_action_settle_sec 도 같은 값 이상으로 올릴 것 "
                         "(현재 0.8s, 근거 없음)")
        txt = "\n".join(lines)
        print("\n" + txt)
        with open(os.path.join(out, "summary.txt"), "w") as f:
            f.write(txt + "\n")
        print(f"\n저장: {out}")

        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
