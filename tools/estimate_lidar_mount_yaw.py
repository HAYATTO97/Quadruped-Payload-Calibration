#!/usr/bin/env python3
"""4m trial 들에서 라이다 장착 yaw 를 마커 기준으로 재추정한다.

**왜 필요한가** — 라이다 종점 지표의 기준선은 "출발점을 지나 출발 heading 을 따르는
직선"이다. 그 heading 을 라이다만으로 얻으려면 로봇 정면이 센서 프레임에서 어느
방향인지(장착 yaw)를 알아야 한다. 현재 값 22.4° 는 벽 fit 을 성공시키려고 잡은
값이고 섹터 반폭이 ±15° 라 3° 틀려도 fit 은 똑같이 잘 된다 — **1° 이하로 검증된 적이
없다**. 기준선 용도로는 1° 가 8m 에서 14cm 다.

**어떻게** — 마커가 유효한 4m trial 마다:

1. 라이다 경로를 회전각 theta 로 돌려가며 마커 d_lateral 시계열과 가장 잘 맞는
   theta* 를 찾는다. 두 센서의 횡축 부호가 반대이므로 LiDAR 값과 `-Marker` 값을
   비교한다 (진행 거리 격자에서 비교 — 센서 Hz가 달라 시간으로 맞추면 안 된다).
2. 같은 trial 의 `yaw_room` 출발값에서 기하학적 theta_geo 를 계산한다.
3. `mount_yaw = 180 - (-theta* - yaw_room_start)` 로 trial 별 장착 yaw 를 얻는다.

**평균이 장착각, 산포가 게걸음(crab walk) 성분이다.** 둘을 분리하려면 표본이 여러
개 필요하다 — trial 1개로는 구분되지 않는다. 산포가 크면 그 자체가 물리 결과이고,
조건(A/B/C)별로 갈리는지 함께 본다.

사용:
    python tools/estimate_lidar_mount_yaw.py \
      --session results/payload_rl/lidar_stop_4.0m_YYYYMMDD_HHMMSS \
      --room results/payload_rl/lidar_room/lidar_room_*_brake_v3_4m.csv
"""
import argparse
import csv
from datetime import datetime, timezone
import glob
import hashlib
import json
import math
import os
import statistics
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "payload_rl"))
from payload_rl.lidar_wall_guard import departure_heading_deg  # noqa: E402

MIN_TRAVEL_M = 1.0          # 이보다 짧으면 각 추정이 잡음에 지배된다
GRID_STEP_M = 0.1


def _evidence_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": os.path.realpath(path), "sha256": digest.hexdigest()}


def build_calibration_record(session, marker_paths, room_paths, official_ids,
                             good):
    """4m bridge 결과와 입력 파일을 묶은 불변 mount-yaw 교정 증거."""
    implied = [float(row["implied_mount_yaw"]) for row in good]
    if len(implied) < 2:
        raise ValueError("at least two valid trials are required")
    mean = statistics.fmean(implied)
    sd = statistics.stdev(implied)
    used_ids = [str(row["trial_uid"]) for row in good if "trial_uid" in row]
    return {
        "schema": "payload_rl.lidar_mount_yaw_calibration.v1",
        "lateral_coordinate": "reference_normal_cartesian_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "site": "site_b", "distance_m": 4.0,
        "source_session": os.path.realpath(session),
        "official_trial_uids": sorted(map(str, official_ids), key=int),
        "valid_trial_uids": sorted(used_ids, key=int) if used_ids else [],
        "n_valid_trials": len(good),
        "mount_yaw_deg": mean, "sd_deg": sd,
        "se_deg": sd / math.sqrt(len(good)),
        "match_rms_cm_mean": statistics.fmean(
            float(row["match_rms_cm"]) for row in good),
        "evidence": {
            "marker_csv": [_evidence_file(path) for path in marker_paths],
            "room_csv": [_evidence_file(path) for path in room_paths],
        },
    }


def _official_trial_ids(session):
    """Return successful non-warmup A/B/C UIDs; calibration fails closed."""
    paths = sorted(glob.glob(os.path.join(
        session, "*", "stats", "training_stats_*.csv")))
    official = set()
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            rows = csv.DictReader(line.replace("\0", "") for line in f)
            for row in rows:
                if (row.get("condition") in ("A", "B", "C") and
                        row.get("warmup", "0") == "0" and
                        row.get("reason") == "lidar_stop_success"):
                    official.add(str(int(float(row["trial_uid"]))))
    return official


def _marker_line(rows):
    """init 프레임 평균으로 기준 pose/heading 을 잡고 forward 계열을 낸다."""
    init = [r for r in rows if r["phase"] == "init" and r["marker_detected"] == "1"]
    fwd = [r for r in rows if r["phase"] == "forward" and r["marker_detected"] == "1"]
    if len(init) < 3 or len(fwd) < 8:
        return None
    xz = lambda r: np.array([float(r["robot_pos_marker_x"]),
                             float(r["robot_pos_marker_z"])])
    hz = lambda r: np.array([float(r["robot_heading_marker_x"]),
                             float(r["robot_heading_marker_z"])])
    p0 = np.mean([xz(r) for r in init], axis=0)
    h0 = np.mean([hz(r) for r in init], axis=0)
    h0 = h0 / np.linalg.norm(h0)
    f = np.array([float(np.dot(h0, xz(r) - p0)) for r in fwd])
    d = np.array([float(h0[0] * (xz(r) - p0)[1] - h0[1] * (xz(r) - p0)[0])
                  for r in fwd])
    t = np.array([float(r["timestamp"]) for r in fwd])
    # 조작자가 로봇을 회수하며 뒤로 끌면 f 가 되돌아간다 — 최대 지점까지만 쓴다.
    cut = int(np.argmax(f)) + 1
    return t[:cut], f[:cut], d[:cut]


def _lidar_path(room_rows, t0, t1):
    rows = [r for r in room_rows
            if t0 <= float(r["t_ros"]) <= t1 and r["valid"] == "1"]
    if len(rows) < 20:
        return None
    x = np.array([float(r["dist0"]) for r in rows])
    d = np.array([float(r["d_lat"]) for r in rows])
    # 출발 yaw 는 **정지 구간 중앙값**으로 잡는다. 한 프레임만 쓰면 보행 진동이
    # 그대로 들어와 1° 넘게 흔들리고, 1° 는 8m 에서 14cm 다.
    pre = [float(r["yaw"]) for r in room_rows
           if t0 - 1.5 <= float(r["t_ros"]) <= t0 and r["valid"] == "1"]
    yaw_room = statistics.median(pre) if len(pre) >= 3 else float(rows[0]["yaw"])
    return x[0] - x, d - d[0], yaw_room


def _best_theta(along, cross, mf, md):
    """마커 계열과 가장 잘 맞는 회전각(도)과 그 때의 RMS(cm)."""
    order = np.argsort(along)
    a_s, c_s = along[order], cross[order]
    hi = min(mf.max(), a_s.max()) - 0.05
    if hi <= 0.4 + GRID_STEP_M:
        return None
    grid = np.arange(0.4, hi, GRID_STEP_M)
    # MarkerTracker와 LiDAR room 좌표계는 횡축의 양의 방향이 반대다.  부호를
    # 맞추지 않으면 2026-08-14 자료에서 실제 장착각 대신 14.4±9.3°의 불안정한
    # 값이 나왔다. 같은 물리 편차를 비교하도록 Marker 값을 한 번 반전한다.
    mi = -np.interp(grid, mf, md)

    def rms(theta_deg):
        th = math.radians(theta_deg)
        corrected = math.cos(th) * cross - math.sin(th) * along
        return float(np.sqrt(np.mean(
            (np.interp(grid, a_s, corrected[order]) - mi) ** 2)) * 100.0)

    coarse = np.arange(-20.0, 20.0, 0.05)
    values = [rms(t) for t in coarse]
    best = float(coarse[int(np.argmin(values))])
    return best, rms(best)


def analyze_trial(marker_rows, room_rows, mount_yaw_deg):
    m = _marker_line(marker_rows)
    if m is None:
        return None, "마커 프레임 부족"
    mt, mf, md = m
    if mf.max() < MIN_TRAVEL_M:
        return None, f"주행 거리 부족 ({mf.max():.2f}m)"
    lp = _lidar_path(room_rows, mt.min(), mt.max())
    if lp is None:
        return None, "라이다 유효 프레임 부족"
    along, cross, yaw_room = lp
    fit = _best_theta(along, cross, mf, md)
    if fit is None:
        return None, "겹치는 주행 구간 부족"
    theta_star, rms_cm = fit
    theta_geo = departure_heading_deg(yaw_room, mount_yaw_deg)
    # theta = -(180 - mount) - yaw_room  →  mount = 180 + theta + yaw_room
    implied = ((180.0 + theta_star + yaw_room) + 180.0) % 360.0 - 180.0
    return {
        "travel_m": float(mf.max()), "yaw_room_start": yaw_room,
        "theta_star": theta_star, "theta_geo": theta_geo,
        "delta_deg": theta_star - theta_geo,
        "implied_mount_yaw": implied, "match_rms_cm": rms_cm,
    }, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True,
                    help="lidar_stop_4.0m_* 세션 디렉터리")
    ap.add_argument("--room", required=True, nargs="+",
                    help="같은 세션의 lidar_room CSV (여러 개면 시간순)")
    ap.add_argument("--mount-yaw", type=float, default=22.4,
                    help="현재 설정값 — 이것과 비교한다")
    ap.add_argument("--output",
                    help="공식 8m manifest에 연결할 교정 JSON (기존 파일 덮어쓰기 금지)")
    ap.add_argument("--min-trials", type=int, default=6,
                    help="교정 JSON 생성에 필요한 최소 유효 bridge trial 수")
    a = ap.parse_args()

    marker_csvs = sorted(glob.glob(os.path.join(
        a.session, "*", "log", "marker_frames_*.csv")))
    if not marker_csvs:
        print(f"마커 로그를 찾지 못했다: {a.session}")
        return 1
    marker_rows = []
    for path in marker_csvs:
        marker_rows += list(csv.DictReader(open(path)))
    room_rows = []
    for path in a.room:
        room_rows += list(csv.DictReader(open(path)))
    room_rows.sort(key=lambda r: float(r["t_ros"]))

    official_ids = _official_trial_ids(a.session)
    if not official_ids:
        print("공식 성공 stats UID가 없다 — warm-up/실패를 섞어 장착각을 추정하지 않는다.")
        return 1
    episodes = sorted(
        {str(int(float(r["episode_id"]))) for r in marker_rows if r["episode_id"]}
        & official_ids, key=int)
    print(f"trial {len(episodes)}개 검사 (현재 설정 mount_yaw={a.mount_yaw}°)\n")
    print(f"{'trial':>6} {'주행m':>6} {'theta*':>8} {'theta_geo':>10} "
          f"{'차이':>7} {'함의 mount':>11} {'마커RMS':>8}")
    good = []
    for ep in episodes:
        rows = [r for r in marker_rows if r["episode_id"] == ep]
        res, why = analyze_trial(rows, room_rows, a.mount_yaw)
        if res is None:
            print(f"{ep:>6} {'—':>6}  건너뜀: {why}")
            continue
        res["trial_uid"] = int(ep)
        good.append(res)
        print(f"{ep:>6} {res['travel_m']:6.2f} {res['theta_star']:+8.2f} "
              f"{res['theta_geo']:+10.2f} {res['delta_deg']:+7.2f} "
              f"{res['implied_mount_yaw']:11.2f} {res['match_rms_cm']:8.2f}")

    if len(good) < 2:
        print("\n유효 trial 이 2개 미만 — 장착각과 게걸음을 분리할 수 없다.")
        return 1
    implied = [g["implied_mount_yaw"] for g in good]
    delta = [g["delta_deg"] for g in good]
    mean = statistics.fmean(implied)
    sd = statistics.stdev(implied)
    print(f"\n유효 trial {len(good)}개")
    print(f"  함의 장착 yaw : 평균 {mean:.2f}°  표준편차 {sd:.2f}°  "
          f"(현재 설정 {a.mount_yaw}°)")
    print(f"  기하각과의 차이: 평균 {statistics.fmean(delta):+.2f}°  "
          f"표준편차 {statistics.stdev(delta):.2f}°")
    print(f"  SE = {sd/math.sqrt(len(good)):.2f}°  "
          f"→ 8m 환산 {abs(sd/math.sqrt(len(good)))*8*math.pi/180*100:.1f}cm")
    print("\n평균 = 장착각 보정값(상수), 표준편차 = 게걸음 성분.")
    print(f"config 의 ss_lidar_mount_yaw_deg 를 {mean:.1f} 로 두는 것을 검토하라.")
    if a.output:
        if len(good) < a.min_trials:
            print(f"교정 JSON 생성 거부: 유효 trial {len(good)}/{a.min_trials}")
            return 1
        record = build_calibration_record(
            a.session, marker_csvs, a.room, official_ids, good)
        with open(a.output, "x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(f"교정 manifest 저장: {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
