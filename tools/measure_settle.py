#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""보정값(offset/mass)을 바꾼 뒤 로봇 자세가 정착하는 데 걸리는 시간을 측정한다.

배경: 3-way 평가에서 각 세션 첫 trial 이 다른 설정으로 측정된 결함이 있었고, 조건을 매 trial
바꾸는 RCB 설계로 가면 모든 trial 이 같은 상태가 된다. 그래서 trial 시작 apply 뒤에 정착 대기
(`ss_pre_standstill_settle_sec`)를 넣어야 하는데, 그 값의 근거가 없다. 이 스크립트가 그 근거다.

측정 방법: 로봇을 세워 둔 상태에서 `/set_param` 으로 PC_PEXTB_X/Y·PAYLOAD_MASS 를 계단 변화시키고,
`/mcu/state/imu` 의 roll/pitch 를 계속 기록한다. 각 전환마다 마지막 구간을 정착값으로 보고,
신호가 정착값 ±tol 밴드 안에 완전히 들어온 시각을 정착 시간으로 잡는다.

정착 계열 파라미터는 4개이고 "무엇을 계단 변화시키는가" 로 나뉜다. `--mode` 가 그 셋이다:

| mode | 무엇을 바꾸나 | 로봇 | 정하는 값 |
|---|---|---|---|
| `param` (기본) | offset/mass 를 `/set_param` 으로 | **서 있음** | `ss_pre_standstill_settle_sec`, `ss_post_action_settle_sec` |
| `walk` | stand → walk 모드 전환 | 전환 중 | `ss_walk_settle_sec` (현재 1.0 임시값) |
| `stop` | 전진 → 정지 (`Twist(0)`) | 감속 중 | `ss_post_forward_settle_sec` (현재 0.5 미실측) |

**왜 로그 사후 분석으로는 안 되는가** — `_log_event` 에 walk 명령 시점 이벤트가 없다.
가장 가까운 `SS_DECIDE`(post_action 정착 전)와 `SS_REF_REFRESH`(기준선 확정 후) 사이에
`_ensure_walk_mode()` ~1.0s + walk_settle + 기준선 수집 최대 4s 가 전부 들어 있고,
`fsm_state` 의 출처인 `/payload_rl/marker_state` 는 0.5s 스로틀이다. **재려는 양이 ~1s 인데
t=0 이 ±0.5s 불확실하면 측정이 성립하지 않는다.** 이 도구는 명령을 자기가 보내므로 t=0 이
정확하고, `/mcu/state/imu`(~11Hz)를 필터 없이 읽는다.

`walk` 모드의 판정은 다른 두 모드와 다르다 — walk 는 제자리에서도 계속 흔들려서 "조용해지는"
시점이 없다(stationary_fsm.py:840). 자세한 것은 `settle_time_walk()` 참조.

사용:
    # 로봇 stand 상태로 만든 뒤 (기존 스크립트로), ROS 환경 source 후
    python3 tools/measure_settle.py --repeat 3 --dwell 20              # param
    python3 tools/measure_settle.py --mode walk --repeat 5 --dwell 20  # walk
    python3 tools/measure_settle.py --mode stop --repeat 3 --allow-forward
    # 첫 실행은 하드웨어 미검증이므로 --repeat 1 로

**stop 모드는 로봇이 실제로 전진한다** (기본 0.3m/s × 3s ≈ 0.9m/회). 앞쪽 공간을
확보하고 `--allow-forward` 를 명시해야 실행된다.

출력: results/settle_YYYYMMDD_HHMMSS/{timeseries.csv, summary.txt}
"""
import argparse
import csv
import math
import os
import sys
import time
from datetime import datetime

import threading

import rclpy
from geometry_msgs.msg import Twist
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import UInt32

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

        # walk/stop 모드용 — sac_calibrator 와 **같은 토픽·같은 규약**을 쓴다.
        # 다른 경로로 걷게 하면 재는 과도분이 세션의 과도분이 아니게 된다.
        self.pub_control = self.create_publisher(UInt32, "/command/setControlMode", 10)
        self.pub_action = self.create_publisher(UInt32, "/command/setAction", 10)
        self.pub_twist = self.create_publisher(Twist, "/mcu/command/manual_twist", 10)
        self._twist_stop = threading.Event()
        self._twist_thread = None
        self._twist_lin_x = 0.0

    # ── 로봇 명령 (sac_calibrator._ensure_walk_mode 와 동일 시퀀스) ──
    def cmd_stand(self):
        self.pub_control.publish(UInt32(data=140))
        self.pub_action.publish(UInt32(data=1))

    def cmd_walk(self):
        self.pub_action.publish(UInt32(data=2))

    def start_twist(self, lin_x):
        """20Hz 로 Twist 발행 (sac_calibrator._twist_loop 와 동일)."""
        self._twist_lin_x = lin_x
        self._twist_stop.clear()
        self._twist_thread = threading.Thread(target=self._twist_loop, daemon=True)
        self._twist_thread.start()

    def _twist_loop(self):
        while not self._twist_stop.is_set():
            t = Twist()
            t.linear.x = self._twist_lin_x
            self.pub_twist.publish(t)
            time.sleep(0.05)

    def stop_twist(self):
        # V60 규약: Twist(0) 은 **1회만** 발행해야 gait 가 멈춘다. 반복 발행하면
        # gait cycle 이 유지돼 제자리걸음이 계속된다 (sac_calibrator._stop_twist).
        self._twist_stop.set()
        if self._twist_thread:
            self._twist_thread.join(timeout=1.0)
        self._twist_thread = None
        self.pub_twist.publish(Twist())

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

    def wait_stable(self, sec: float, label: str, abort_deg=None) -> bool:
        """sec 초 동안 대기하며 샘플을 모은다. 위험 자세면 False.

        `abort_deg` 를 따로 받는 이유: walk 모드는 제자리에서도 계속 흔들려서 정지
        기준(5°)을 순간적으로 넘을 수 있다. 걷는 구간은 더 느슨한 임계를 쓴다.
        """
        lim = self.args.abort_deg if abort_deg is None else abort_deg
        self._phase = label
        end = time.time() + sec
        while time.time() < end:
            if not math.isnan(self.roll) and abs(self.roll) > lim:
                self.get_logger().error(
                    f"roll {self.roll:+.2f}° > 중단 임계 {lim}° — 즉시 복구")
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

    # ── walk 전용 판정 ──
    def settle_time_walk(self, t0: float, t_end: float, win: float):
        """walk 진입 과도분. **정상 상태가 조용하지 않다**는 점이 param 모드와 다르다.

        walk 모드는 제자리에서도 계속 흔들려서 "조용해지는" 시점이 없다
        (stationary_fsm.py:840 주석). 그래서 `settle_time()` 의 "원신호가 밴드를
        마지막으로 벗어난 시각" 판정을 그대로 쓰면 답이 거의 항상 "구간 전체" 가 된다
        — 틀린 값을 그럴듯하게 내놓는 쪽이라 없는 것보다 나쁘다.

        과도분의 실체는 **지속 sway 위에 얹힌, 감쇠하는 DC 오프셋**이다. 그래서
        슬라이딩 창 평균으로 sway 를 지우고, 그 평균이 정상 상태 평균에 수렴하는
        시각을 찾는다. 창은 **보폭 주기보다 길어야** gait 성분이 평균에서 사라지므로
        주기를 추정해 같이 내고, 창이 짧으면 경고한다.

        창은 **중심 정렬**이다([t-win/2, t+win/2]). 뒤쪽 정렬로 하면 창 길이만큼
        정착 시간이 과대평가된다.
        """
        seg = [(t, r, p) for t, r, p, _ in self._samples if t0 <= t <= t_end]
        if len(seg) < 30:
            return None
        ts = [s[0] for s in seg]
        dt = self._sample_dt(ts)
        if math.isnan(dt) or dt <= 0:
            return None

        ref_start = t_end - self.args.ref_window
        ref = [(r, p) for t, r, p in seg if t >= ref_start]
        if len(ref) < 10:
            return None
        rr = [x[0] for x in ref]
        mu_ss = sum(rr) / len(rr)
        sd_ss = math.sqrt(sum((x - mu_ss) ** 2 for x in rr) / (len(rr) - 1))
        p2p_ss = max(rr) - min(rr)
        period = self._estimate_period([x - mu_ss for x in rr], dt)

        # 중심 정렬 슬라이딩 평균
        half = win / 2.0
        curve = []
        for i, (t, _, _) in enumerate(seg):
            if t - half < ts[0] or t + half > ts[-1]:
                continue
            w = [r for tt, r, _ in seg if t - half <= tt <= t + half]
            if len(w) >= 3:
                curve.append((t, sum(w) / len(w)))
        if len(curve) < 5:
            return None

        tol = self.args.tol
        t_last_out = None
        for t, mu in curve:
            if abs(mu - mu_ss) > tol:
                t_last_out = t
        peak = max(abs(mu - mu_ss) for _, mu in curve)

        # 창이 gait 를 충분히 지웠는가 — 주기의 배수라는 휴리스틱이 아니라 **남은 진폭**
        # 으로 판정한다. 박스카의 감쇠는 |sinc(win/T)| 라서 win 이 주기의 1.5배여도
        # 정수배가 아니면 잔류가 tol 을 넘을 수 있고, 그러면 신호가 영영 밴드에
        # 안 들어와 정착 시간이 "구간 전체" 로 나온다.
        c_ss = [mu for t, mu in curve if t >= ref_start]
        curve_sd = (math.sqrt(sum((x - sum(c_ss) / len(c_ss)) ** 2 for x in c_ss)
                              / (len(c_ss) - 1)) if len(c_ss) > 2 else float("nan"))
        return {
            "r_final": mu_ss,
            "settle_sec": 0.0 if t_last_out is None else t_last_out - t0,
            "peak_dev_deg": peak,
            "ref_noise_deg": sd_ss,
            "sway_p2p_deg": p2p_ss,
            "gait_period_sec": period,
            "curve_sd_deg": curve_sd,
            "win_ok": (not math.isnan(curve_sd)) and curve_sd < 0.5 * tol,
            "n": len(seg),
        }

    @staticmethod
    def _sample_dt(ts):
        """샘플 간격의 중앙값. IMU 실측 ~11Hz 지만 가정하지 않고 데이터에서 잰다."""
        d = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
        return d[len(d) // 2] if d else float("nan")

    @staticmethod
    def _estimate_period(xs, dt, lo=0.15, hi=2.0):
        """정상 상태 sway 의 지배 주기(s) — 자기상관 최대 봉우리. 없으면 nan.

        이 값이 슬라이딩 창 길이의 근거다. 창이 보폭 주기보다 짧으면 gait 성분이
        평균에 남아 과도분과 구분되지 않는다.
        """
        n = len(xs)
        lo_l, hi_l = max(1, int(lo / dt)), min(n - 2, int(hi / dt))
        if n < 20 or hi_l <= lo_l:
            return float("nan")
        denom = sum(v * v for v in xs)
        if denom <= 0:
            return float("nan")
        best_lag, best = None, 0.0
        for lag in range(lo_l, hi_l + 1):
            s = sum(xs[i] * xs[i + lag] for i in range(n - lag)) / denom
            if s > best:
                best, best_lag = s, lag
        # 상관이 약하면 주기적이라 볼 수 없다 (임계 0.2 는 잡음 대비 여유)
        return best_lag * dt if (best_lag and best > 0.2) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["param", "walk", "stop"], default="param",
                    help="param: offset/mass 계단 변화 (서 있는 채) → "
                         "ss_pre_standstill_settle_sec / ss_post_action_settle_sec. "
                         "walk: stand→walk 전환 → ss_walk_settle_sec. "
                         "stop: 전진→정지 → ss_post_forward_settle_sec")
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
    ap.add_argument("--abort-deg-walk", type=float, default=12.0,
                    help="걷는 구간의 중단 임계(도). walk 는 제자리에서도 흔들려 "
                         "정지 기준(5°)을 순간적으로 넘는다")
    ap.add_argument("--walk-win", type=float, default=1.0,
                    help="walk 판정 슬라이딩 창(s). **보폭 주기보다 길어야** gait 가 "
                         "평균에서 지워진다 — 도구가 주기를 추정해 짧으면 경고한다")
    ap.add_argument("--fwd-sec", type=float, default=3.0,
                    help="stop 모드에서 전진할 시간(s)")
    ap.add_argument("--fwd-lin-x", type=float, default=0.3,
                    help="stop 모드 전진 속도(m/s). 기본값은 ss_forward_lin_x 와 같다")
    ap.add_argument("--walk-settle-guess", type=float, default=3.0,
                    help="stop 모드에서 전진 전에 기다릴 walk 정착(s) — 넉넉히")
    ap.add_argument("--allow-forward", action="store_true",
                    help="stop 모드 필수. 로봇이 실제로 전진하므로 공간 확보 후 명시")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    pairs = []
    if args.mode == "param":
        for tok in args.transitions.split(","):
            tok = tok.strip()
            if not tok:
                continue
            a, _, b = tok.partition("-")
            if a not in CONDITIONS or b not in CONDITIONS:
                print(f"알 수 없는 전환: {tok} (A/B/C 만 가능)")
                return 2
            pairs.append((a, b))
    if args.mode == "stop" and not args.allow_forward:
        d = args.fwd_lin_x * args.fwd_sec
        print(f"stop 모드는 로봇을 실제로 전진시킨다 (약 {d:.1f}m × {args.repeat}회).\n"
              f"앞쪽 공간을 확보하고 --allow-forward 를 붙일 것.")
        return 2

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
    if args.mode == "param":
        n_run, per = len(pairs) * args.repeat, args.pre + args.dwell
        print(f"[param] 전환 {len(pairs)}종 × {args.repeat}회, 전환당 {per:.0f}s")
    elif args.mode == "walk":
        n_run, per = args.repeat, args.pre + args.dwell
        print(f"[walk] stand→walk {args.repeat}회, 회당 {per:.0f}s  "
              f"(슬라이딩 창 {args.walk_win}s)")
    else:
        n_run = args.repeat
        per = args.pre + args.walk_settle_guess + args.fwd_sec + args.dwell
        print(f"[stop] 전진→정지 {args.repeat}회, 회당 {per:.0f}s  "
              f"전진 {args.fwd_lin_x * args.fwd_sec:.1f}m/회")
    print(f"→ 예상 {n_run * per / 60:.0f}분\n")

    results = []
    aborted = False
    try:
        if args.mode == "param":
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

        elif args.mode == "walk":
            # stand 로 충분히 정착시킨 뒤 walk 명령. t0 는 명령을 보낸 그 줄이라
            # 정확하다 — 로그에서 전이 시각을 추정할 때의 ±0.5s 불확실성이 없다.
            for rep in range(args.repeat):
                node.cmd_stand()
                if not node.wait_stable(args.pre, f"stand_r{rep+1}"):
                    aborted = True; break
                t0 = time.time() - node._t0
                node.cmd_walk()
                if not node.wait_stable(args.dwell, f"walk_r{rep+1}",
                                        abort_deg=args.abort_deg_walk):
                    aborted = True; break
                t_end = time.time() - node._t0
                st = node.settle_time_walk(t0, t_end, args.walk_win)
                node.cmd_stand()
                if st is None:
                    print(f"  [{rep+1}] stand→walk: 샘플 부족"); continue
                results.append((rep + 1, "stand", "walk", st))
                gp = st["gait_period_sec"]
                print(f"  [{rep+1}] stand→walk: 정착 {st['settle_sec']:5.2f}s  "
                      f"최대이탈 {st['peak_dev_deg']:5.3f}°  "
                      f"sway sd {st['ref_noise_deg']:.3f}° p2p {st['sway_p2p_deg']:.3f}°  "
                      f"보폭주기 {'?' if math.isnan(gp) else f'{gp:.2f}s'}  "
                      f"창잔류 {st['curve_sd_deg']:.3f}°"
                      + ("" if st["win_ok"] else
                         f"  [창 잔류가 tol({args.tol}°) 대비 크다 — --walk-win 을 "
                         f"보폭주기의 정수배로 늘려라. 이 정착값은 못 믿는다]"))
                time.sleep(1.0)

        else:   # stop — 전진 후 정지 과도분. 최종 상태가 조용하므로 기존 판정을 쓴다.
            for rep in range(args.repeat):
                node.cmd_stand()
                if not node.wait_stable(args.pre, f"stand_r{rep+1}"):
                    aborted = True; break
                node.cmd_walk()
                if not node.wait_stable(args.walk_settle_guess, f"wsettle_r{rep+1}",
                                        abort_deg=args.abort_deg_walk):
                    aborted = True; break
                node.start_twist(args.fwd_lin_x)
                ok = node.wait_stable(args.fwd_sec, f"fwd_r{rep+1}",
                                      abort_deg=args.abort_deg_walk)
                t0 = time.time() - node._t0
                node.stop_twist()          # abort 여부와 무관하게 반드시 멈춘다
                if not ok:
                    aborted = True; break
                if not node.wait_stable(args.dwell, f"stop_r{rep+1}",
                                        abort_deg=args.abort_deg_walk):
                    aborted = True; break
                t_end = time.time() - node._t0
                st = node.settle_time(t0, t_end)
                node.cmd_stand()
                if st is None:
                    print(f"  [{rep+1}] 전진→정지: 샘플 부족"); continue
                results.append((rep + 1, "fwd", "stop", st))
                print(f"  [{rep+1}] 전진→정지: 정착 {st['settle_sec']:5.2f}s  "
                      f"최대이탈 {st['peak_dev_deg']:5.3f}°  "
                      f"정착값 {st['r_final']:+.3f}°  "
                      f"노이즈 ±{st['ref_noise_deg']:.3f}°")
                time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n중단 요청")
    finally:
        print("\n복구...")
        node.stop_twist()                 # 어떤 경로로 빠져나와도 gait 를 멈춘다
        node.cmd_stand()
        if args.mode == "param":
            node.apply_config(*CONDITIONS["A"])
        time.sleep(1.0)

        ts_path = os.path.join(out, "timeseries.csv")
        with open(ts_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_sec", "roll_deg", "pitch_deg", "phase"])
            for t, r, p, ph in node._samples:
                w.writerow([f"{t:.4f}", f"{r:.5f}", f"{p:.5f}", ph])

        lines = []
        lines.append(f"정착 시간 측정 [{args.mode}] — "
                     f"{datetime.now().isoformat(timespec='seconds')}")
        lines.append(f"tol={args.tol}° dwell={args.dwell}s pre={args.pre}s "
                     f"ref_window={args.ref_window}s repeat={args.repeat}"
                     + (f" walk_win={args.walk_win}s" if args.mode == "walk" else "")
                     + (f" fwd={args.fwd_lin_x}m/s×{args.fwd_sec}s"
                        if args.mode == "stop" else ""))
        lines.append(f"샘플 {len(node._samples)}개, 중단여부={aborted}")
        lines.append("")
        lines.append("rep  전환   정착(s)  최대이탈(°)  정착roll(°)  노이즈(±°)")
        for rep, a, b, st in results:
            lines.append(f"{rep:3d}  {a}→{b}  {st['settle_sec']:7.2f}  "
                         f"{st['peak_dev_deg']:10.3f}  {st['r_final']:+10.3f}  "
                         f"{st['ref_noise_deg']:9.3f}")
        if args.mode == "walk" and results:
            lines.append("")
            lines.append("walk 정상 상태 sway (과도분이 아니라 계속 남는 흔들림)")
            for rep, _, _, st in results:
                gp = st["gait_period_sec"]
                lines.append(f"{rep:3d}  sd {st['ref_noise_deg']:.3f}°  "
                             f"p2p {st['sway_p2p_deg']:.3f}°  "
                             f"보폭주기 {'미검출' if math.isnan(gp) else f'{gp:.2f}s'}  "
                             f"창잔류 {st['curve_sd_deg']:.3f}°"
                             + ("" if st["win_ok"] else "  [창 부족 — 정착값 불신]"))
            lines.append("  이 sway 는 정착으로 사라지지 않는다. 기준선은 프레임을 "
                         "충분히 모아 평균으로 지운다 (ss_ref_refresh_min_frames).")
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
            if args.mode == "param":
                lines.append(f"→ 권장 ss_pre_standstill_settle_sec = {worst * 1.5:.1f}s "
                             f"(최악값 × 1.5 안전마진)")
                lines.append("→ ss_post_action_settle_sec 도 같은 값 이상으로 올릴 것 "
                             "(현재 0.8s, 근거 없음)")
            elif args.mode == "walk":
                lines.append(f"→ 권장 ss_walk_settle_sec = {worst * 1.5:.1f}s "
                             f"(최악값 × 1.5 안전마진). 현재 1.0s 는 임시값이고 "
                             f"scripts/s2_eval_rcb.sh:61 에 하드코딩돼 있다")
                lines.append("  주의: 이 측정은 stand 를 --pre 만큼 충분히 정착시킨 뒤 "
                             "walk 로 갔다. 실제 FSM 은 stand 후 0.5s 만에 walk 로 가므로"
                             "(_ensure_walk_mode) 시작 자세가 덜 정착돼 있을 수 있다. "
                             "보수적으로 보려면 --pre 0.5 로 한 번 더 잴 것.")
            else:
                lines.append(f"→ 권장 ss_post_forward_settle_sec = {worst * 1.5:.1f}s "
                             f"(최악값 × 1.5 안전마진). 현재 0.5s 는 미실측")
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
