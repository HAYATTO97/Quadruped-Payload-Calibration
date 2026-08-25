#!/usr/bin/env python3
"""join_marker_lidar 검증 — 정답을 정확히 아는 합성 세션으로.

실측 로그로 조인을 시험하면 결과가 이상할 때 조인이 틀린 건지 계측이 틀린 건지
가릴 수 없다 (test_sector_fit 이 합성 방을 만든 것과 같은 이유). 여기서는 세션을
직접 만든다 — trial 경계·각 trial 의 참 d_lat·두 계측계의 관계를 전부 우리가 정하고,
조이너가 그걸 되찾는지 본다.

합성은 실측 성질을 따른다:
  - marker_frames ~5.9행/s, 검출률 35% (06-12 실측), 미검출 행도 기록됨
  - marker 프레임당 노이즈 sd 2.2cm (06-12 실측 산포)
  - lidar 5Hz 연속 (trial 사이 유휴 구간에도 계속 씀 — 이게 지금 노드 동작이다)
  - 두 센서의 장착 오프셋 1.5cm — 절대값은 다르고 변화량은 같아야 한다

검증 항목:
  1. trial 경계 복원 (개수·구간)
  2. 창 포함 규칙 — [t-window, t] 가 trial 안에 통째로 들어간 행만 배정
  3. 유휴 구간 라이다 행은 어느 trial 에도 안 붙는다
  4. 마커 지표 재계산 (검출률·d_lat 평균)
  5. 마커 vs 라이다 회귀 — 기울기 1, 절편 = 장착 오프셋
  6. 시계가 안 겹치면 멈춘다
  7. episode_id 가 리셋된 옛 데이터를 경고한다
  8. 부호 규약이 반대인 경우를 잡아낸다
  9. end-to-end (실제 CLI 실행)
"""
import csv
import math
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from join_marker_lidar import (                                   # noqa: E402
    agg_lidar, agg_marker, assign, clock_check, mean, ols, read_csv,
    trial_ranges)

TOOL = os.path.join(os.path.dirname(__file__), "..", "join_marker_lidar.py")

fails = []


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


# ── 합성 세션 ────────────────────────────────────────────────

T0 = 1785000000.0          # 세션 시작 (임의의 epoch)
TRIAL_DUR = 20.0           # forward 구간 길이
GAP = 10.0                 # trial 사이 유휴 (between)
TRUE_DLAT = [0.020, -0.030, 0.050, -0.010, 0.040]   # trial 별 참 횡편차 (m)
MOUNT_OFF = 0.015          # 라이다 - 마커 장착 오프셋 (m)
MARKER_SD = 0.022          # 마커 프레임당 노이즈 (06-12 실측)
LIDAR_SD = 0.003           # 라이다 창당 노이즈
DETECT_RATE = 0.35
MARKER_HZ = 5.9
LIDAR_HZ = 5.0
WINDOW = 1.0


def trial_span(i):
    """i 번째 trial 의 forward 구간 [t0, t1]."""
    t0 = T0 + i * (TRIAL_DUR + GAP)
    return t0, t0 + TRIAL_DUR


def make_marker(rng, sign=1.0):
    """marker_frames 합성. 미검출 프레임도 행으로 남긴다 (실제 동작과 같게)."""
    rows = []
    for i, true_d in enumerate(TRUE_DLAT):
        t0, t1 = trial_span(i)
        # init phase — trial 시작 전 짧게 (구간 계산에 안 들어가야 한다)
        t = t0 - 3.0
        while t < t0:
            rows.append(_mrow(t, i, "init", 0, 0.0))
            t += 1.0 / MARKER_HZ
        t = t0
        k = 0
        while t <= t1:
            det = rng.random() < DETECT_RATE
            d = sign * (true_d + rng.gauss(0.0, MARKER_SD)) if det else 0.0
            rows.append(_mrow(t, i, "forward", 1 if det else 0, d, k))
            t += 1.0 / MARKER_HZ
            k += 1
        # between phase — 복귀 구간
        t = t1 + 0.5
        while t < t1 + GAP - 0.5:
            rows.append(_mrow(t, i, "between", 0, 0.0))
            t += 1.0 / MARKER_HZ
    return rows


def _mrow(t, uid, phase, det, d, k=0):
    return {
        "timestamp": f"{t:.6f}", "episode_id": str(uid), "phase": phase,
        "step_idx": "0", "frame_idx_in_phase": str(k),
        "marker_detected": str(det),
        "tvec_x": "0", "tvec_y": "0", "tvec_z": "0",
        "rvec_x": "0", "rvec_y": "0", "rvec_z": "0",
        "robot_pos_marker_x": "0", "robot_pos_marker_y": "0",
        "robot_pos_marker_z": "0", "robot_heading_marker_x": "0",
        "robot_heading_marker_y": "0", "robot_heading_marker_z": "0",
        "d_lateral_raw": f"{d:.6f}", "distance_to_marker": "2.5",
        "used_in_average": str(det),
    }


def make_lidar(rng, valid_rate=1.0):
    """lidar_room 합성. trial 유무와 무관하게 세션 내내 5Hz 로 쓴다."""
    rows = []
    t_end = trial_span(len(TRUE_DLAT) - 1)[1] + GAP
    t = T0 - 5.0                     # trial 시작 전부터 켜져 있다 (유휴 구간)
    while t < t_end:
        # 그 시점의 참 d_lat — trial 안이면 그 trial 값, 밖이면 0 (복귀 중)
        true_d = 0.0
        for i in range(len(TRUE_DLAT)):
            a, b = trial_span(i)
            if a <= t <= b:
                true_d = TRUE_DLAT[i]
                break
        ok = rng.random() < valid_rate
        d = true_d + MOUNT_OFF + rng.gauss(0.0, LIDAR_SD)
        rows.append({
            "t_ros": f"{t:.6f}", "t_cloud": f"{t:.6f}", "n_pts": "50000",
            "roll": "1.2", "pitch": "2.3", "valid": "1" if ok else "0",
            "x": f"{1.5:.5f}" if ok else "nan",
            "y": f"{2.5 + d:.5f}" if ok else "nan",
            "yaw": "0.4" if ok else "nan",
            "d_lat": f"{d:.6f}" if ok else "nan",
            "dx_diag": "0", "dy_diag": "0", "cond_diag": "1.02",
            "fsm_state": "SS_IDLE", "fsm_label": "trial 0/0",
            "dist0": "3.0", "ang0": "-20.0", "rms0": "0.008", "npts0": "900",
            "dev0": "0.1", "used0": "1", "miss0": "0",
            "dist1": "2.5", "ang1": "70.0", "rms1": "0.009", "npts1": "800",
            "dev1": "0.1", "used1": "1", "miss1": "0",
        })
        t += 1.0 / LIDAR_HZ
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ── 시험 ─────────────────────────────────────────────────────

def main():
    rng = random.Random(20260803)
    mrows = make_marker(rng)
    lrows = make_lidar(rng)

    print("\n1) trial 경계 복원")
    ranges = trial_ranges(mrows, {"forward"})
    check("trial 개수", len(ranges) == len(TRUE_DLAT),
          f"{len(ranges)} vs {len(TRUE_DLAT)}")
    worst_t0 = worst_t1 = 0.0
    for i, d in enumerate(ranges):
        a, b = trial_span(i)
        worst_t0 = max(worst_t0, abs(d["t0"] - a))
        worst_t1 = max(worst_t1, abs(d["t1"] - b))
    check("구간 시작 오차 < 1 프레임", worst_t0 < 1.0 / MARKER_HZ,
          f"{worst_t0 * 1000:.1f}ms")
    check("구간 끝 오차 < 1 프레임", worst_t1 < 1.0 / MARKER_HZ,
          f"{worst_t1 * 1000:.1f}ms")
    check("init/between 이 구간에 안 섞임",
          all(r["phase"] == "forward" for d in ranges for r in d["rows"]))

    print("\n2) 창 포함 규칙")
    unassigned = assign(lrows, ranges, WINDOW)
    bad = [(d["uid"], r["t_ros"]) for d in ranges for r in d["lidar"]
           if not (d["t0"] <= float(r["t_ros"]) - WINDOW
                   and float(r["t_ros"]) <= d["t1"])]
    check("배정된 행의 창이 전부 trial 안에 들어감", not bad, f"위반 {len(bad)}건")
    exp = int((TRIAL_DUR - WINDOW) * LIDAR_HZ)
    got = [len(d["lidar"]) for d in ranges]
    check("trial 당 창 수 ≈ (dur-window)·rate",
          all(abs(g - exp) <= 1 for g in got), f"{got}, 기대 {exp}")

    print("\n3) 유휴 구간 배제")
    total = len(lrows)
    check("유휴 행이 미배정으로 남음", unassigned > 0,
          f"{unassigned}/{total} 미배정")
    idle_expect = total - sum(got)
    check("미배정 수가 계산과 일치", unassigned == idle_expect,
          f"{unassigned} vs {idle_expect}")

    print("\n4) 마커 지표 재계산")
    am = [agg_marker(d["rows"], "used") for d in ranges]
    dr = mean([m["m_detect_rate"] for m in am])
    check("검출률 복원", abs(dr - DETECT_RATE) < 0.06,
          f"{dr * 100:.1f}% vs {DETECT_RATE * 100:.0f}%")
    err = max(abs(m["m_dlat_mean"] - t) for m, t in zip(am, TRUE_DLAT))
    # 프레임당 2.2cm 노이즈를 ~41개(20s·5.9Hz·35%) 평균 → 표준오차 ~0.34cm
    check("trial 별 마커 d_lat 평균 오차 < 1.5cm", err < 0.015,
          f"최대 {err * 100:.2f}cm")

    print("\n5) 마커 vs 라이다 회귀")
    al = [agg_lidar(d["lidar"]) for d in ranges]
    check("유효율 100%", all(abs(l["l_valid_rate"] - 1.0) < 1e-9 for l in al))
    slope, icpt, r_, n = ols([m["m_dlat_mean"] for m in am],
                             [l["l_dlat_mean"] for l in al])
    check("기울기 ≈ 1", abs(slope - 1.0) < 0.15, f"{slope:.4f}")
    check("절편 ≈ 장착 오프셋", abs(icpt - MOUNT_OFF) < 0.006,
          f"{icpt * 100:.2f}cm vs {MOUNT_OFF * 100:.1f}cm")
    check("상관 r > 0.99", r_ > 0.99, f"{r_:.5f}")
    check("짝 수 = trial 수", n == len(TRUE_DLAT), f"{n}")

    print("\n6) 시계가 안 겹치면 멈춘다")
    try:
        clock_check([T0, T0 + 100], [T0 + 5000, T0 + 5100])
        check("SystemExit 발생", False, "안 멈췄다")
    except SystemExit:
        check("SystemExit 발생", True)

    print("\n7) 리셋된 episode_id 경고")
    reset = []
    for r in mrows:
        r2 = dict(r)
        if r2["phase"] == "forward":
            # 3번째 trial 부터 카운터가 0 으로 리셋된 상황 (06-12 C 세션)
            u = int(r2["episode_id"])
            r2["episode_id"] = str(u if u < 3 else u - 3)
        reset.append(r2)
    import io
    import contextlib
    cap = io.StringIO()
    with contextlib.redirect_stdout(cap):
        rr = trial_ranges(reset, {"forward"})
    txt = cap.getvalue()
    check("경고 출력", "경고" in txt and "episode_id" in txt)
    # 번호로 묶으면 uid 0 이 trial 0 과 3 을 삼켜 구간이 유휴까지 늘어난다.
    # 시간순 run 으로 자르므로 개수도 경계도 그대로여야 한다.
    check("구간 개수 유지 (번호 재사용에 안 속음)", len(rr) == len(TRUE_DLAT),
          f"{len(rr)}")
    worst = max(abs(d["t1"] - d["t0"] - TRIAL_DUR) for d in rr)
    check("구간이 유휴까지 삼키지 않음", worst < 1.0, f"최대 {worst:.2f}s 편차")
    check("seq 는 0..n-1", [d["seq"] for d in rr] == list(range(len(rr))))
    check("uid 는 중복됨 (그래서 seq 가 필요하다)",
          len({d["uid"] for d in rr}) < len(rr), f"{[d['uid'] for d in rr]}")

    print("\n8) 부호 규약 반대 검출")
    rng2 = random.Random(7)
    mneg = make_marker(rng2, sign=-1.0)
    rneg = trial_ranges(mneg, {"forward"})
    assign(make_lidar(rng2), rneg, WINDOW)
    s2, _, _, _ = ols([agg_marker(d["rows"], "used")["m_dlat_mean"] for d in rneg],
                      [agg_lidar(d["lidar"])["l_dlat_mean"] for d in rneg])
    check("기울기가 음수로 나옴", s2 < 0, f"{s2:.4f}")

    print("\n9) end-to-end (CLI)")
    with tempfile.TemporaryDirectory() as td:
        mp = os.path.join(td, "marker_frames_test_part1.csv")
        mp2 = os.path.join(td, "marker_frames_test_part2.csv")
        lp = os.path.join(td, "lidar_room_test.csv")
        op = os.path.join(td, "per_trial.csv")
        rp = os.path.join(td, "rows.csv")
        split = len(mrows) // 2
        write_csv(mp, mrows[:split])
        write_csv(mp2, mrows[split:])
        write_csv(lp, make_lidar(random.Random(11)))
        p = subprocess.run(
            [sys.executable, TOOL, "--marker", mp, mp2, "--lidar", lp,
             "--window", str(WINDOW), "--out", op, "--out-rows", rp],
            capture_output=True, text=True)
        check("종료코드 0", p.returncode == 0, p.stderr.strip()[:200])
        check("trial 별 CSV 생성", os.path.exists(op))
        if os.path.exists(op):
            o = read_csv(op)
            check("trial 별 CSV 행수", len(o) == len(TRUE_DLAT), f"{len(o)}")
            check("필요한 컬럼 존재",
                  all(k in o[0] for k in ("trial_uid", "m_dlat_mean",
                                          "l_dlat_mean", "l_valid_rate")))
        if os.path.exists(rp):
            rws = read_csv(rp)
            tagged = sum(1 for r in rws if r["trial_uid"] != "-1")
            check("행 단위 CSV 에 미배정(-1) 과 배정이 공존",
                  0 < tagged < len(rws), f"{tagged}/{len(rws)} 배정")
        check("요약에 회귀가 찍힘", "회귀" in p.stdout, p.stdout[-200:])

    print("\n" + "=" * 60)
    if fails:
        print(f"실패 {len(fails)}건: {fails}")
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
