#!/usr/bin/env python3
"""마커(`marker_frames_*.csv`)와 라이다(`lidar_room_*.csv`) 로그를 사후 조인한다.

**왜 사후 조인인가** — 라이다 노드는 실험을 모르고, 아는 것은 `/payload_rl/marker_state`
로 흘러오는 문자열 두 개(`fsm_state`/`fsm_label`)뿐이다. 그런데 그 라벨의 trial 번호는
세션을 재시작하면 0 으로 돌아가는 카운터라 조인 키로 쓸 수 없다(`sac_calibrator.py`
의 `_trial_uid` 도입 이유). 반면 `marker_frames.episode_id` 는 이미 리셋되지 않는
`trial_uid` 다(`stationary_fsm.py` 의 `reset_for_new_episode(episode_id=_trial_uid)`).

→ **marker_frames 를 정체성의 권위로 삼고, 라이다는 시각으로 붙인다.**
런타임에 컬럼을 굽는 것보다 이 편이 낫다:
  - marker_frames 는 ~5.9행/s 이고 phase/step_idx 가 있어 trial 경계가 더 정밀하다
    (런타임 태그의 출처인 `/payload_rl/marker_state` 는 0.5s 스로틀이다).
  - 조인 규칙이 틀리면 고쳐서 다시 돌리면 된다. CSV 에 구운 컬럼은 못 고친다.

**시계** — marker_frames 의 `timestamp` 는 `time.time()`(sac_calibrator 의 이미지
콜백), 라이다의 `t_ros` 는 ROS 클럭이다. `use_sim_time=false` 면 같은 epoch 이지만
가정하지 않는다 — 첫 일과로 두 구간이 겹치는지 확인하고, 안 겹치면 거기서 멈춘다.

**창 지연** — 라이다 한 행은 그 시점의 값이 아니라 직전 `--window` 초를 누적한
평균이다. 그래서 trial 귀속은 **구간 [t-window, t] 가 trial 안에 통째로 들어갈 때만**
인정한다. 걸친 행은 버리지 않고 `unassigned` 로 세어 보고한다.

사용:
    python3 tools/join_marker_lidar.py \
        --marker results/eval_.../log/marker_frames_20260731_120000.csv \
        --lidar  results/payload_rl/lidar_room/lidar_room_20260731_115900.csv \
        --stats  results/eval_.../stats/training_stats_20260731_120000.csv \
        --window 1.0 --out /tmp/per_trial.csv

라이다 파일은 여러 개 줄 수 있다 (`--lidar a.csv b.csv`) — 세션 도중 노드를
재시작했으면 그렇게 된다.
"""
import argparse
import csv
import math
import os
import sys

NAN = float("nan")


# ── 작은 유틸 ────────────────────────────────────────────────

def fnum(s):
    """CSV 셀 → float. 빈칸·'nan'·파싱 실패는 전부 nan."""
    try:
        v = float(s)
    except (TypeError, ValueError):
        return NAN
    return v


def finite(xs):
    return [x for x in xs if not math.isnan(x)]


def mean(xs):
    xs = finite(xs)
    return sum(xs) / len(xs) if xs else NAN


def sd(xs):
    """표본 표준편차 (n-1)."""
    xs = finite(xs)
    if len(xs) < 2:
        return NAN
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def rms(xs):
    xs = finite(xs)
    return math.sqrt(sum(x * x for x in xs) / len(xs)) if xs else NAN


def ols(xs, ys):
    """최소제곱 y = a·x + b 와 피어슨 r. 표본 3 미만이거나 x 가 상수면 nan."""
    pairs = [(x, y) for x, y in zip(xs, ys)
             if not math.isnan(x) and not math.isnan(y)]
    n = len(pairs)
    if n < 3:
        return NAN, NAN, NAN, n
    mx = sum(p[0] for p in pairs) / n
    my = sum(p[1] for p in pairs) / n
    sxx = sum((p[0] - mx) ** 2 for p in pairs)
    syy = sum((p[1] - my) ** 2 for p in pairs)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pairs)
    if sxx <= 0 or syy <= 0:
        return NAN, NAN, NAN, n
    a = sxy / sxx
    return a, my - a * mx, sxy / math.sqrt(sxx * syy), n


def read_csv(path):
    with open(path, newline="") as f:
        # 일부 marker_frames 파일에 NUL 이 섞여 있다 (filter_buffer.py 가 겪은 것과
        # 같은 문제 — logging fsync 이슈). 읽는 쪽에서 지운다.
        return list(csv.DictReader(x.replace("\0", "") for x in f))


def need_cols(rows, cols, what, path):
    if not rows:
        sys.exit(f"[중단] {what} 이 비어 있다: {path}")
    missing = [c for c in cols if c not in rows[0]]
    if missing:
        sys.exit(f"[중단] {what} 에 컬럼이 없다 {missing}: {path}\n"
                 f"        있는 컬럼: {list(rows[0])}")


# ── 1) 시계 정합 ─────────────────────────────────────────────

def clock_check(mt, lt):
    """두 시계열의 구간이 겹치는지 본다. 안 겹치면 조인 자체가 무의미하므로 멈춘다."""
    m0, m1, l0, l1 = min(mt), max(mt), min(lt), max(lt)
    lo, hi = max(m0, l0), min(m1, l1)
    ov = hi - lo
    print("── 시계 정합 ──")
    print(f"  마커  {m0:.1f} ~ {m1:.1f}  ({m1 - m0:.0f}s, {len(mt)}행)")
    print(f"  라이다 {l0:.1f} ~ {l1:.1f}  ({l1 - l0:.0f}s, {len(lt)}행)")
    if ov <= 0:
        sys.exit(f"\n[중단] 두 로그의 시간이 겹치지 않는다 (간격 {-ov:.0f}s).\n"
                 f"        같은 세션의 파일이 맞는지, 또는 한쪽이 ROS 클럭이 아닌지"
                 f" 확인할 것 (use_sim_time).")
    print(f"  겹침  {ov:.0f}s  "
          f"(마커의 {ov / max(m1 - m0, 1e-9) * 100:.0f}%, "
          f"라이다의 {ov / max(l1 - l0, 1e-9) * 100:.0f}%)")
    if ov < 0.5 * min(m1 - m0, l1 - l0):
        print("  [주의] 겹치는 구간이 절반도 안 된다 — 파일 짝이 맞는지 확인할 것.")
    return lo, hi


# ── 2) trial 구간 ────────────────────────────────────────────

def trial_ranges(mrows, phases, max_gap=5.0):
    """marker_frames 에서 trial 별 [t_start, t_end] 를 낸다.

    구간은 `phases` 에 든 phase 의 행만으로 잡는다 (기본 forward — 로봇이 실제로
    걷는 구간이라 d_lateral 이 의미를 갖는 유일한 구간이다). 정지 비교처럼 forward
    가 없는 세션은 `--phase all` 로 부른다.

    **번호로 묶지 않고 시간순 연속 구간(run)으로 자른다.** `episode_id` 로 group-by
    하면 카운터가 리셋돼 같은 번호가 재등장할 때(06-12 C 세션의 [1,2,3,4,8,2,5,6])
    서로 다른 두 trial 이 조용히 한 구간으로 합쳐지고, 그 구간이 사이의 유휴 시간까지
    삼킨다. 번호가 바뀌거나 `max_gap` 이상 끊기면 새 trial 로 자른다 — forward 구간
    안에서는 미검출 프레임도 기록되므로 수 초짜리 공백은 그 phase 가 끝났다는 뜻이다.

    각 구간에 `seq`(시간순 0-based)를 같이 단다. uid 가 못 믿을 옛 데이터도 seq 로는
    다룰 수 있다.
    """
    rows = []
    for r in mrows:
        if phases is not None and r.get("phase") not in phases:
            continue
        t = fnum(r["timestamp"])
        if math.isnan(t):
            continue
        try:
            uid = int(r["episode_id"])
        except (TypeError, ValueError):
            continue
        rows.append((t, uid, r))
    rows.sort(key=lambda x: x[0])

    out = []
    for t, uid, r in rows:
        cur = out[-1] if out else None
        if cur is None or cur["uid"] != uid or t - cur["t1"] > max_gap:
            cur = {"seq": len(out), "uid": uid, "t0": t, "t1": t, "rows": []}
            out.append(cur)
        cur["t1"] = t
        cur["rows"].append(r)

    # 같은 uid 가 여러 구간에 나타나면 리셋된 카운터다 — uid 는 고유 식별자가 아니다
    seen = {}
    for d in out:
        seen.setdefault(d["uid"], []).append(d["seq"])
    dup = {u: s for u, s in seen.items() if len(s) > 1}
    if dup:
        print(f"\n[경고] 같은 episode_id 가 여러 구간에 나타난다: {dup}\n"
              f"        (구간 순서대로 uid = {[d['uid'] for d in out]})\n"
              f"        세션 재시작으로 카운터가 리셋된 옛 데이터다 (trial_uid 도입 전).\n"
              f"        uid 로 조인하지 말고 seq(시간순 위치)로 다룰 것.\n")
    return out


# ── 3) 라이다 행 귀속 ────────────────────────────────────────

def assign(lrows, ranges, window):
    """라이다 행을 trial 에 배정한다.

    한 행의 값은 [t-window, t] 를 누적한 것이므로, 그 구간이 trial 안에 통째로
    들어갈 때만 그 trial 의 표본으로 인정한다. 경계에 걸친 행은 어느 쪽 것도
    아니므로 배정하지 않는다 (버리는 게 아니라 세어서 보고한다).
    """
    for d in ranges:
        d["lidar"] = []
    unassigned = 0
    for r in lrows:
        t = fnum(r["t_ros"])
        if math.isnan(t):
            unassigned += 1
            continue
        for d in ranges:
            if d["t0"] <= t - window and t <= d["t1"]:
                d["lidar"].append(r)
                break
        else:
            unassigned += 1
    return unassigned


# ── 4) trial 별 집계 ─────────────────────────────────────────

def agg_marker(rows, filt):
    """마커 쪽 trial 요약. `filt` 로 어느 프레임을 쓸지 고른다.

    used   — RL 이 step 평균에 실제로 쓴 프레임 (`used_in_average`). 기본값.
             실험이 보고한 수치와 같은 모집단이라 비교의 기준이 된다.
    detect — 검출된 프레임 전부
    all    — 미검출 포함 전부 (검출률 계산에만 의미)
    """
    n_all = len(rows)
    det = [r for r in rows if r.get("marker_detected") in ("1", "True", "true")]
    used = [r for r in det if r.get("used_in_average") in ("1", "True", "true")]
    src = {"used": used, "detect": det, "all": rows}[filt]
    d = [fnum(r.get("d_lateral_raw")) for r in src]
    return {
        "m_n_frames": n_all,
        "m_n_detected": len(det),
        "m_n_used": len(used),
        "m_detect_rate": len(det) / n_all if n_all else NAN,
        "m_n": len(finite(d)),
        "m_dlat_mean": mean(d),
        "m_dlat_sd": sd(d),
        "m_dlat_rms": rms(d),
        "m_dist_mean": mean([fnum(r.get("distance_to_marker")) for r in src]),
    }


def agg_lidar(rows):
    """라이다 쪽 trial 요약. 통계는 유효 창만, 유효율은 전체 대비."""
    n = len(rows)
    ok = [r for r in rows if r.get("valid") == "1"]
    d = [fnum(r["d_lat"]) for r in ok]
    return {
        "l_n_windows": n,
        "l_n_valid": len(ok),
        "l_valid_rate": len(ok) / n if n else NAN,
        "l_dlat_mean": mean(d),
        "l_dlat_sd": sd(d),
        "l_dlat_rms": rms(d),
        "l_x_mean": mean([fnum(r["x"]) for r in ok]),
        "l_y_mean": mean([fnum(r["y"]) for r in ok]),
        "l_yaw_mean": mean([fnum(r["yaw"]) for r in ok]),
        "l_yaw_sd": sd([fnum(r["yaw"]) for r in ok]),
        # 벽 피팅 잔차 — 이 trial 동안 벽이 얼마나 깨끗했나 (층화용)
        "l_rms0": mean([fnum(r.get("rms0")) for r in ok]),
        "l_rms1": mean([fnum(r.get("rms1")) for r in ok]),
    }


# ── 5) 본체 ──────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="marker_frames 와 lidar_room 로그를 trial 단위로 조인한다.")
    ap.add_argument("--marker", required=True, help="marker_frames_*.csv")
    ap.add_argument("--lidar", required=True, nargs="+",
                    help="lidar_room_*.csv (여러 개 가능 — 노드를 재시작했으면)")
    ap.add_argument("--stats", help="training_stats_*.csv (있으면 trial_uid 로 병합)")
    ap.add_argument("--window", type=float, default=1.0,
                    help="라이다 노드의 누적 창(초). 노드 기동 인자와 같아야 한다")
    ap.add_argument("--phase", default="forward",
                    help="trial 구간을 잡을 marker phase (쉼표 구분, 'all' 이면 전부)")
    ap.add_argument("--max-gap", type=float, default=5.0,
                    help="이만큼 끊기면 다른 trial 로 자른다(초)")
    ap.add_argument("--marker-filter", choices=["used", "detect", "all"],
                    default="used", help="마커 지표에 쓸 프레임 (기본 used)")
    ap.add_argument("--out", help="trial 별 조인 결과 CSV 경로")
    ap.add_argument("--out-rows", help="trial_uid 를 붙인 라이다 행 CSV 경로")
    a = ap.parse_args()

    phases = None if a.phase == "all" else set(a.phase.split(","))

    # ── 읽기 ──
    mrows = read_csv(a.marker)
    need_cols(mrows, ["timestamp", "episode_id", "phase", "marker_detected",
                      "d_lateral_raw"], "marker_frames", a.marker)
    lrows = []
    for p in a.lidar:
        rs = read_csv(p)
        need_cols(rs, ["t_ros", "valid", "x", "y", "yaw", "d_lat"],
                  "lidar_room", p)
        lrows += rs
    lrows.sort(key=lambda r: fnum(r["t_ros"]))
    print(f"마커  {a.marker}  {len(mrows)}행")
    for p in a.lidar:
        print(f"라이다 {p}")
    print(f"라이다 합계 {len(lrows)}행,  창 {a.window}s,  phase={a.phase},  "
          f"마커 필터={a.marker_filter}\n")

    # ── 시계 정합 ──
    clock_check([fnum(r["timestamp"]) for r in mrows],
                [fnum(r["t_ros"]) for r in lrows])

    # ── trial 구간 + 귀속 ──
    ranges = trial_ranges(mrows, phases, a.max_gap)
    if not ranges:
        sys.exit(f"\n[중단] phase={a.phase} 인 marker_frames 행이 없다. "
                 f"있는 phase: {sorted({r.get('phase') for r in mrows})}")
    unassigned = assign(lrows, ranges, a.window)

    print(f"\n── trial {len(ranges)}개 ──")
    print(f"  라이다 행 {len(lrows)} 중 {len(lrows) - unassigned} 배정 / "
          f"{unassigned} 미배정 (trial 밖이거나 경계에 걸침)")

    # ── stats 병합 (선택) ──
    stats_by_uid = {}
    if a.stats:
        srows = read_csv(a.stats)
        if srows and "trial_uid" in srows[0]:
            for r in srows:
                try:
                    stats_by_uid[int(r["trial_uid"])] = r
                except (TypeError, ValueError):
                    pass
            print(f"  stats {a.stats}: {len(srows)}행, trial_uid {len(stats_by_uid)}개")
        else:
            print(f"  [주의] stats 에 trial_uid 컬럼이 없다 (옛 스키마) — 병합 건너뜀")

    # ── 집계 ──
    out = []
    for d in ranges:
        row = {"seq": d["seq"], "trial_uid": d["uid"],
               "t_start": f"{d['t0']:.3f}", "t_end": f"{d['t1']:.3f}",
               "dur_s": f"{d['t1'] - d['t0']:.2f}"}
        row.update(agg_marker(d["rows"], a.marker_filter))
        row.update(agg_lidar(d["lidar"]))
        # uid 가 중복이면 어느 stats 행이 이 구간인지 알 수 없다 — 붙이지 않는다
        n_same = sum(1 for e in ranges if e["uid"] == d["uid"])
        s = stats_by_uid.get(d["uid"]) if n_same == 1 else None
        if s:
            # 실험이 실제로 보고하는 값. 위 m_* 는 프레임에서 재계산한 교차검증용.
            for k in ("condition", "block_idx", "warmup", "d_lat_rms",
                      "d_lat_bias", "d_lat_resid_sd", "reason"):
                if k in s:
                    row["stats_" + k] = s[k]
        out.append(row)

    # ── 표 ──
    print(f"\n{'seq':>3} {'uid':>4} {'조건':>4} {'dur':>6} {'마커검출':>8} "
          f"{'마커d_lat':>10} "
          f"{'라이다창':>8} {'유효율':>7} {'라이다d_lat':>11} {'차이':>8}")
    for r in out:
        md, ld = r["m_dlat_mean"], r["l_dlat_mean"]
        diff = (ld - md) * 100 if not (math.isnan(md) or math.isnan(ld)) else NAN
        print(f"{r['seq']:>3} {r['trial_uid']:>4} "
              f"{str(r.get('stats_condition', '-')):>4} "
              f"{r['dur_s']:>6} "
              f"{r['m_detect_rate'] * 100 if not math.isnan(r['m_detect_rate']) else NAN:>7.1f}% "
              f"{md * 100:>9.2f}cm "
              f"{r['l_n_windows']:>8} "
              f"{r['l_valid_rate'] * 100 if not math.isnan(r['l_valid_rate']) else NAN:>6.1f}% "
              f"{ld * 100:>10.2f}cm "
              f"{diff:>7.2f}cm")

    # ── 비교 요약 ──
    md = [r["m_dlat_mean"] for r in out]
    ld = [r["l_dlat_mean"] for r in out]
    slope, icpt, r_, n = ols(md, ld)
    diffs = [(l - m) for m, l in zip(md, ld)
             if not (math.isnan(m) or math.isnan(l))]
    print(f"\n── 마커 vs 라이다 (trial {n}개 짝) ──")
    if n >= 3:
        print(f"  회귀  라이다 = {slope:.3f}·마커 + {icpt * 100:.2f}cm    r = {r_:.4f}")
        print(f"  차이  평균 {mean(diffs) * 100:+.2f}cm   sd {sd(diffs) * 100:.2f}cm   "
              f"|최대| {max(abs(x) for x in diffs) * 100:.2f}cm")
        if slope < 0:
            print("  [주의] 기울기가 음수다 — 두 계측계의 횡방향 부호 규약이 반대다.")
        elif not (0.8 <= slope <= 1.25):
            print(f"  [주의] 기울기가 1 에서 멀다 ({slope:.3f}) — 축·스케일 규약을 확인할 것.")
    else:
        print(f"  짝지은 trial 이 {n}개뿐 — 회귀는 3개부터 낸다.")
    print("  (절대값 차이는 두 센서의 장착 오프셋을 포함한다. 판정은 변화량으로 —"
          " 절편이 아니라 기울기와 차이의 sd 를 볼 것.)")

    # ── 저장 ──
    if out and a.out:
        keys = list(out[0])
        for r in out:                      # stats 병합이 trial 마다 다를 수 있다
            for k in r:
                if k not in keys:
                    keys.append(k)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(out)
        print(f"\n→ trial 별: {a.out}")

    if a.out_rows and lrows:
        tag = {}
        for d in ranges:
            for r in d["lidar"]:
                tag[id(r)] = (d["seq"], d["uid"])
        os.makedirs(os.path.dirname(os.path.abspath(a.out_rows)), exist_ok=True)
        with open(a.out_rows, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seq", "trial_uid"] + list(lrows[0]))
            w.writeheader()
            for r in lrows:
                s, u = tag.get(id(r), (-1, -1))
                w.writerow({"seq": s, "trial_uid": u, **r})
        print(f"→ 행 단위: {a.out_rows}  (미배정 행은 seq=-1)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
