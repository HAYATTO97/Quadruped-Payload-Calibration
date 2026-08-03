#!/usr/bin/env python3
"""measure_settle 의 walk 판정 검증 — 정답을 정확히 아는 합성 신호로.

실기 데이터로는 "정착 시간이 1.2초" 라는 답을 검증할 수 없다. 참값을 모르기 때문이다.
그래서 신호를 직접 만든다 — 감쇠 시정수와 gait 주기를 우리가 정하면 정착 시간이
해석적으로 나온다:

    roll(t) = mu_ss + off·exp(-t/τ) + A·sin(2πt/T) + 노이즈
    참 정착 시간 = τ·ln(off/tol)      (DC 성분이 tol 밑으로 내려가는 시각)

검증 항목:
  1. 보폭 주기 추정 (자기상관)
  2. **기존 param 판정이 walk 신호에서 무너진다** — 이 모드가 왜 필요한지의 근거
  3. walk 판정이 참 정착 시간을 되찾는다
  4. 창이 gait 를 못 지우면 경고한다 (win_ok=False) + 창을 주기의 정수배로 늘리면 해결
  5. 과도분이 없으면 정착 0
  6. 정상 상태 sway 통계 (sd/p2p) 복원
  7. 샘플 부족이면 None
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import rclpy                                                      # noqa: E402
from measure_settle import SettleMeasurer                         # noqa: E402

fails = []

# 합성 파라미터 — 전부 우리가 정한 값이다
MU_SS = 0.5      # 정상 상태 평균 roll (도)
OFF = 2.0        # 과도분 초기 크기 (도)
TAU = 0.4        # 감쇠 시정수 (s)
SWAY_A = 0.8     # gait sway 진폭 (도)
GAIT_T = 0.6     # gait 주기 (s)
TOL = 0.10       # 정착 판정 밴드 (도)
IMU_HZ = 11.0    # /mcu/state/imu 실측 ~11Hz
DUR = 20.0       # 기록 길이 (s)

TRUE_SETTLE = TAU * math.log(OFF / TOL)      # = 0.4·ln(20) ≈ 1.198s


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


def make_node(tol=TOL, ref_window=5.0):
    args = argparse.Namespace(tol=tol, ref_window=ref_window, abort_deg=5.0,
                              abort_deg_walk=12.0)
    return SettleMeasurer(args)


def fill(node, off=OFF, sway=SWAY_A, noise=0.01, dur=DUR, seed=3):
    """t=0 을 walk 명령 시점으로 두고 샘플을 채운다."""
    rng = random.Random(seed)
    node._samples = []
    t = 0.0
    while t <= dur:
        r = (MU_SS + off * math.exp(-t / TAU)
             + sway * math.sin(2 * math.pi * t / GAIT_T)
             + rng.gauss(0.0, noise))
        node._samples.append((t, r, 0.0, "walk"))
        t += 1.0 / IMU_HZ
    return 0.0, dur


def main():
    rclpy.init()
    try:
        n = make_node()
        t0, t1 = fill(n)
        print(f"\n합성: τ={TAU}s off={OFF}° sway={SWAY_A}°@{GAIT_T}s tol={TOL}° "
              f"→ 참 정착 {TRUE_SETTLE:.3f}s")

        print("\n1) 보폭 주기 추정")
        ref = [r for t, r, _, _ in n._samples if t >= t1 - 5.0]
        m = sum(ref) / len(ref)
        p = SettleMeasurer._estimate_period([x - m for x in ref], 1.0 / IMU_HZ)
        check("주기 복원", abs(p - GAIT_T) < 0.1, f"{p:.3f}s vs {GAIT_T}s")

        print("\n2) 기존 param 판정은 walk 신호에서 무너진다 (이 모드의 존재 이유)")
        old = n.settle_time(t0, t1)
        check("param 판정이 구간 전체를 내놓음", old["settle_sec"] > 0.8 * DUR,
              f"{old['settle_sec']:.2f}s (구간 {DUR}s, 참값 {TRUE_SETTLE:.2f}s)")

        print("\n3) walk 판정 — 창 = 보폭주기의 정수배(2×)")
        st = n.settle_time_walk(t0, t1, win=2 * GAIT_T)
        check("창 적정 판정 통과", st["win_ok"] is True,
              f"창잔류 {st['curve_sd_deg']:.4f}° < {0.5 * TOL}°")
        check("참 정착 시간 복원 (±0.3s)", abs(st["settle_sec"] - TRUE_SETTLE) < 0.3,
              f"{st['settle_sec']:.3f}s vs {TRUE_SETTLE:.3f}s")
        check("정상 상태 평균 복원", abs(st["r_final"] - MU_SS) < 0.05,
              f"{st['r_final']:+.3f}° vs {MU_SS}°")

        print("\n4) 창이 gait 를 못 지우면 경고")
        bad = n.settle_time_walk(t0, t1, win=1.0)       # 1.0/0.6 = 비정수배
        check("win_ok=False", bad["win_ok"] is False,
              f"창잔류 {bad['curve_sd_deg']:.4f}° (tol/2 = {0.5 * TOL}°)")
        check("이때 정착값은 실제로 못 믿는다",
              bad["settle_sec"] > 2 * TRUE_SETTLE,
              f"{bad['settle_sec']:.2f}s — 참값 {TRUE_SETTLE:.2f}s 대비 과대")
        good = n.settle_time_walk(t0, t1, win=3 * GAIT_T)
        check("창을 정수배로 늘리면 해결", good["win_ok"] is True
              and abs(good["settle_sec"] - TRUE_SETTLE) < 0.35,
              f"win={3 * GAIT_T}s → {good['settle_sec']:.3f}s")

        print("\n5) 과도분 없음 → 정착 0")
        n2 = make_node()
        fill(n2, off=0.0)
        z = n2.settle_time_walk(0.0, DUR, win=2 * GAIT_T)
        check("정착 ≈ 0", z["settle_sec"] < 0.5, f"{z['settle_sec']:.3f}s")

        print("\n6) 정상 상태 sway 통계")
        exp_sd = SWAY_A / math.sqrt(2.0)          # 사인파의 RMS
        check("sway sd ≈ A/√2", abs(st["ref_noise_deg"] - exp_sd) < 0.1,
              f"{st['ref_noise_deg']:.3f}° vs {exp_sd:.3f}°")
        check("sway p2p ≈ 2A", abs(st["sway_p2p_deg"] - 2 * SWAY_A) < 0.2,
              f"{st['sway_p2p_deg']:.3f}° vs {2 * SWAY_A}°")

        print("\n7) 샘플 부족")
        n3 = make_node()
        fill(n3, dur=1.0)
        check("None 반환", n3.settle_time_walk(0.0, 1.0, win=1.0) is None)

        for x in (n, n2, n3):
            x.destroy_node()
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass

    print("\n" + "=" * 60)
    if fails:
        print(f"실패 {len(fails)}건: {fails}")
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
