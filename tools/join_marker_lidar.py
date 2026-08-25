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


def circular_mean_deg(xs):
    """각도 목록의 원형 평균(deg). ±180° 경계에서도 연속이다."""
    xs = finite(xs)
    if not xs:
        return NAN
    rs = [math.radians(x) for x in xs]
    return math.degrees(math.atan2(mean([math.sin(x) for x in rs]),
                                   mean([math.cos(x) for x in rs])))


def angle_delta_deg(final, initial):
    if math.isnan(final) or math.isnan(initial):
        return NAN
    return (final - initial + 180.0) % 360.0 - 180.0


def endpoint_comparison_ok(row):
    """동일 trial 종점 비교에 두 센서의 선/오차 표본이 모두 있는가."""
    if row.get("comparison_time_source") != "stats_motion_settle":
        return False
    if fnum(row.get("m_departure_line_valid")) != 1.0:
        return False
    if fnum(row.get("l_departure_line_valid")) != 1.0:
        return False
    if (fnum(row.get("m_start_n")) < 2 or
            fnum(row.get("l_start_n")) < 2 or
            fnum(row.get("m_endpoint_n")) < 2 or
            fnum(row.get("l_endpoint_n")) < 2):
        return False
    return all(math.isfinite(fnum(row.get(k))) for k in (
        "m_dlat_end", "l_dlat_end", "m_heading_error_deg",
        "l_heading_error_deg", "l_x_end"))


def official_comparison_required(row):
    """공식 성공 trial만 센서 비교 계약의 필수 행으로 삼는다."""
    return (row.get("stats_condition") in ("A", "B", "C") and
            row.get("stats_warmup", "0") == "0" and
            row.get("stats_reason") == "lidar_stop_success")


def time_window(rows, time_key, lo, hi):
    return [r for r in rows if lo <= fnum(r.get(time_key)) <= hi]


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


def read_many(paths, what):
    """중단·재개 로그를 헤더가 같은지 확인한 뒤 시간 분석용으로 합친다."""
    out = []
    expected_fields = None
    for path in paths:
        with open(path, newline="") as f:
            reader = csv.DictReader(x.replace("\0", "") for x in f)
            fields = reader.fieldnames or []
            if expected_fields is None:
                expected_fields = fields
            elif fields != expected_fields:
                sys.exit(f"[중단] {what} 분할 파일 헤더가 다르다: {path}\n"
                         f"        기대: {expected_fields}\n        실제: {fields}")
            out.extend(reader)
    return out


def unique_uid_index(rows, what):
    """stats처럼 trial당 한 행이어야 하는 로그의 UID 중복을 차단한다."""
    out = {}
    for row in rows:
        try:
            uid = int(float(row.get("trial_uid", -1)))
        except (TypeError, ValueError):
            continue
        if uid in out:
            sys.exit(f"[중단] {what}에 중복 trial_uid={uid}가 있다")
        out[uid] = row
    return out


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
            t0 = d.get("measure_t0", d["t0"])
            t1 = d.get("measure_t1", d["t1"])
            if t0 <= t - window and t <= t1:
                d["lidar"].append(r)
                break
        else:
            unassigned += 1
    return unassigned


# ── 4) trial 별 집계 ─────────────────────────────────────────

def agg_marker(rows, filt, departure_time=None, endpoint_time=None,
               endpoint_window=1.0):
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
    times = finite([fnum(r.get("timestamp")) for r in src])
    t0 = (departure_time if departure_time is not None else
          (min(times) if times else NAN))
    t1 = endpoint_time if endpoint_time is not None else (max(times) if times else NAN)
    start = time_window(src, "timestamp", t0, t0 + endpoint_window)
    end = time_window(src, "timestamp", t1 - endpoint_window, t1)

    def marker_yaw(r):
        hx = fnum(r.get("robot_heading_marker_x"))
        hz = fnum(r.get("robot_heading_marker_z"))
        return math.degrees(math.atan2(hx, hz)) if not (math.isnan(hx) or math.isnan(hz)) else NAN

    yaw0 = circular_mean_deg([marker_yaw(r) for r in start])
    yaw1 = circular_mean_deg([marker_yaw(r) for r in end])
    p0x = mean([fnum(r.get("robot_pos_marker_x")) for r in start])
    p0z = mean([fnum(r.get("robot_pos_marker_z")) for r in start])
    p1x = mean([fnum(r.get("robot_pos_marker_x")) for r in end])
    p1z = mean([fnum(r.get("robot_pos_marker_z")) for r in end])
    line_dlat = NAN
    if not any(math.isnan(v) for v in (p0x, p0z, p1x, p1z, yaw0)):
        # 실제 forward 출발 창의 평균 pose를 지나고 그 heading을 따르는 직선.
        h0x, h0z = math.sin(math.radians(yaw0)), math.cos(math.radians(yaw0))
        line_dlat = h0x * (p1z - p0z) - h0z * (p1x - p0x)
    logged_ref_dlat = mean([fnum(r.get("d_lateral_raw")) for r in end])
    def raw_pose_valid(r):
        return all(not math.isnan(fnum(r.get(k))) for k in (
            "robot_pos_marker_x", "robot_pos_marker_z",
            "robot_heading_marker_x", "robot_heading_marker_z"))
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
        "m_start_n": sum(raw_pose_valid(r) for r in start),
        "m_endpoint_n": sum(raw_pose_valid(r) for r in end),
        "m_dlat_end": line_dlat,
        "m_dlat_end_logged_ref": logged_ref_dlat,
        "m_departure_line_valid": int(not math.isnan(line_dlat)),
        "m_heading_start_deg": yaw0,
        "m_heading_end_deg": yaw1,
        "m_heading_error_deg": angle_delta_deg(yaw1, yaw0),
        "m_start_delay_sec": ((min(times) - t0) if times else NAN),
    }


def agg_lidar(rows, departure_time=None, endpoint_time=None,
              endpoint_window=1.0):
    """라이다 쪽 trial 요약. 통계는 유효 창만, 유효율은 전체 대비."""
    n = len(rows)
    ok = [r for r in rows if r.get("valid") == "1"]
    d = [fnum(r["d_lat"]) for r in ok]
    times = finite([fnum(r.get("t_ros")) for r in ok])
    t0 = (departure_time if departure_time is not None else
          (min(times) if times else NAN))
    t1 = endpoint_time if endpoint_time is not None else (max(times) if times else NAN)
    start = time_window(ok, "t_ros", t0, t0 + endpoint_window)
    end = time_window(ok, "t_ros", t1 - endpoint_window, t1)
    yaw0 = circular_mean_deg([fnum(r.get("yaw_delta")) for r in start])
    yaw1 = circular_mean_deg([fnum(r.get("yaw_delta")) for r in end])
    x0 = mean([fnum(r.get("x")) for r in start])
    x1 = mean([fnum(r.get("x")) for r in end])
    d0 = mean([fnum(r.get("d_lat")) for r in start])
    d1 = mean([fnum(r.get("d_lat")) for r in end])
    line_dlat = NAN
    if not any(math.isnan(v) for v in (x0, x1, d0, d1, yaw0)):
        yaw0r = math.radians(yaw0)
        line_dlat = (math.cos(yaw0r) * (d1 - d0)
                     - math.sin(yaw0r) * (x1 - x0))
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
        "l_start_n": len(finite([fnum(r.get("d_lat")) for r in start])),
        "l_endpoint_n": len(finite([fnum(r.get("d_lat")) for r in end])),
        "l_x_end": x1,
        "l_dlat_end": line_dlat,
        "l_dlat_end_logged_ref": d1,
        "l_departure_line_valid": int(not math.isnan(line_dlat)),
        "l_heading_start_deg": yaw0,
        "l_heading_end_deg": yaw1,
        "l_heading_error_deg": angle_delta_deg(yaw1, yaw0),
        "l_start_delay_sec": ((min(times) - t0) if times else NAN),
        # 벽 피팅 잔차 — 이 trial 동안 벽이 얼마나 깨끗했나 (층화용)
        "l_rms0": mean([fnum(r.get("rms0")) for r in ok]),
        "l_rms1": mean([fnum(r.get("rms1")) for r in ok]),
    }


# ── 5) 본체 ──────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="marker_frames 와 lidar_room 로그를 trial 단위로 조인한다.")
    ap.add_argument("--marker", required=True, nargs="+",
                    help="marker_frames_*.csv (중단·재개 시 여러 개)")
    ap.add_argument("--lidar", required=True, nargs="+",
                    help="lidar_room_*.csv (여러 개 가능 — 노드를 재시작했으면)")
    ap.add_argument("--stats", nargs="+",
                    help="training_stats_*.csv (중단·재개 시 여러 개)")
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
    ap.add_argument("--require-endpoint-comparison", action="store_true",
                    help="모든 공식 성공 trial에 센서 종점 비교가 없으면 비정상 종료")
    a = ap.parse_args()

    phases = None if a.phase == "all" else set(a.phase.split(","))

    # ── 읽기 ──
    mrows = read_many(a.marker, "marker_frames")
    need_cols(mrows, ["timestamp", "episode_id", "phase", "marker_detected",
                      "d_lateral_raw"], "marker_frames", " ".join(a.marker))
    lrows = []
    for p in a.lidar:
        rs = read_csv(p)
        need_cols(rs, ["t_ros", "valid", "x", "y", "yaw", "d_lat"],
                  "lidar_room", p)
        lrows += rs
    lrows.sort(key=lambda r: fnum(r["t_ros"]))
    for p in a.marker:
        print(f"마커  {p}")
    print(f"마커 합계 {len(mrows)}행")
    for p in a.lidar:
        print(f"라이다 {p}")
    print(f"라이다 합계 {len(lrows)}행,  창 {a.window}s,  phase={a.phase},  "
          f"마커 필터={a.marker_filter}\n")

    # ── 시계 정합 ──
    clock_check([fnum(r["timestamp"]) for r in mrows],
                [fnum(r["t_ros"]) for r in lrows])

    # ── stats 읽기 ──
    # 실제 forward Twist 시각과 정착 판정 시각이 센서 비교 구간의 권위다.
    # marker_frames의 마지막 시각을 endpoint로 쓰면 ZED가 일찍 종료됐을 때
    # 오래된 프레임을 정상 endpoint처럼 오인할 수 있다.
    stats_by_uid = {}
    srows = []
    if a.stats:
        srows = read_many(a.stats, "training_stats")
        if srows and "trial_uid" in srows[0]:
            stats_by_uid = unique_uid_index(srows, "training_stats")
            print(f"  stats {len(a.stats)}개 파일: {len(srows)}행, "
                  f"trial_uid {len(stats_by_uid)}개")
        else:
            print(f"  [주의] stats 에 trial_uid 컬럼이 없다 (옛 스키마) — 병합 건너뜀")

    # ── trial 구간 + 귀속 ──
    ranges = trial_ranges(mrows, phases, a.max_gap)
    if not ranges:
        sys.exit(f"\n[중단] phase={a.phase} 인 marker_frames 행이 없다. "
                 f"있는 phase: {sorted({r.get('phase') for r in mrows})}")
    for d in ranges:
        n_same = sum(1 for e in ranges if e["uid"] == d["uid"])
        s = stats_by_uid.get(d["uid"]) if n_same == 1 else None
        start_t = fnum(s.get("lidar_forward_start_t")) if s else NAN
        final_t = fnum(s.get("lidar_final_t")) if s else NAN
        if (math.isfinite(start_t) and math.isfinite(final_t)
                and final_t > start_t):
            d["measure_t0"] = start_t
            d["measure_t1"] = final_t
            d["comparison_time_source"] = "stats_motion_settle"
        else:
            d["measure_t0"] = d["t0"]
            d["measure_t1"] = d["t1"]
            d["comparison_time_source"] = "marker_fallback"
    unassigned = assign(lrows, ranges, a.window)

    print(f"\n── trial {len(ranges)}개 ──")
    print(f"  라이다 행 {len(lrows)} 중 {len(lrows) - unassigned} 배정 / "
          f"{unassigned} 미배정 (trial 밖이거나 경계에 걸침)")

    # ── 집계 ──
    out = []
    for d in ranges:
        n_same = sum(1 for e in ranges if e["uid"] == d["uid"])
        s = stats_by_uid.get(d["uid"]) if n_same == 1 else None
        departure_time = d["measure_t0"]
        endpoint_time = d["measure_t1"]
        row = {"seq": d["seq"], "trial_uid": d["uid"],
               "t_start": f"{d['t0']:.3f}", "t_end": f"{d['t1']:.3f}",
               "dur_s": f"{d['t1'] - d['t0']:.2f}",
               "comparison_time_source": d["comparison_time_source"],
               "comparison_departure_t": departure_time,
               "comparison_endpoint_t": endpoint_time}
        # 두 센서 모두 실제 정착 판정 시각 기준 마지막 1초 창으로 endpoint를 낸다.
        row.update(agg_marker(
            d["rows"], a.marker_filter,
            departure_time=departure_time, endpoint_time=endpoint_time))
        row.update(agg_lidar(
            d["lidar"], departure_time=departure_time, endpoint_time=endpoint_time))
        # uid 가 중복이면 어느 stats 행이 이 구간인지 알 수 없다 — 붙이지 않는다
        if s:
            # 실험이 실제로 보고하는 값. 위 m_* 는 프레임에서 재계산한 교차검증용.
            for k in ("condition", "block_idx", "warmup", "d_lat_rms",
                      "d_lat_bias", "d_lat_resid_sd", "reason",
                      "lidar_stop_command_x", "lidar_final_x",
                      "lidar_final_dlat", "lidar_heading_error_deg",
                      "lidar_start_x", "lidar_start_dlat",
                      "lidar_start_yaw_deg", "lidar_forward_start_t",
                      "lidar_final_t"):
                if k in s:
                    row["stats_" + k] = s[k]
            online = {k: fnum(s.get(k)) for k in (
                "lidar_start_x", "lidar_start_dlat", "lidar_start_yaw_deg",
                "lidar_final_x", "lidar_final_dlat",
                "lidar_heading_error_deg")}
            if all(not math.isnan(v) for v in online.values()):
                row["l_dlat_end_offline"] = row["l_dlat_end"]
                row["l_heading_error_deg_offline"] = row["l_heading_error_deg"]
                row["l_x_end_offline"] = row["l_x_end"]
                row["l_dlat_end"] = online["lidar_final_dlat"]
                row["l_heading_error_deg"] = online["lidar_heading_error_deg"]
                row["l_x_end"] = online["lidar_final_x"]
                row["l_departure_line_valid"] = 1
        md_end, ld_end = row["m_dlat_end"], row["l_dlat_end"]
        mh, lh = row["m_heading_error_deg"], row["l_heading_error_deg"]
        row["endpoint_abs_dlat_diff_m"] = (
            abs(ld_end) - abs(md_end)
            if not (math.isnan(md_end) or math.isnan(ld_end)) else NAN)
        row["endpoint_abs_heading_diff_deg"] = (
            abs(lh) - abs(mh) if not (math.isnan(mh) or math.isnan(lh)) else NAN)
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

    print("\n── 동일 trial 종점(마지막 1초 정착 창) ──")
    print(f"{'seq':>3} {'uid':>4} {'marker dlat':>12} {'LiDAR dlat':>12} "
          f"{'marker hdg':>12} {'LiDAR hdg':>12}")
    for r in out:
        print(f"{r['seq']:>3} {r['trial_uid']:>4} "
              f"{r['m_dlat_end'] * 100:>+11.2f}cm "
              f"{r['l_dlat_end'] * 100:>+11.2f}cm "
              f"{r['m_heading_error_deg']:>+11.2f}° "
              f"{r['l_heading_error_deg']:>+11.2f}°")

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

    if a.require_endpoint_comparison:
        required = [r for r in out if official_comparison_required(r)]
        skipped = len(out) - len(required)
        if not required:
            print("\n[FAIL] 공식 성공 trial이 없어 종점 센서 비교를 판정할 수 없다")
            return 1
        bad = [r["trial_uid"] for r in required if not endpoint_comparison_ok(r)]
        if skipped:
            print(f"\n진단 전용 warm-up/실패 trial {skipped}개는 공식 비교 게이트에서 제외")
        if bad:
            print(f"\n[FAIL] 종점 센서 비교 불완전 trial_uid={bad}")
            return 1
        print("\nPASS: 모든 trial의 LiDAR·마커 종점 비교 완전")
    return 0


if __name__ == "__main__":
    sys.exit(main())
