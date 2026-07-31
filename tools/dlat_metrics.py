#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""marker_frames CSV 에서 trial 단위 d_lateral 지표를 계산한다.

왜 필요한가 — 공식 지표 `d_lat_mean`(= 평균 |d_lateral|) 하나로는 구분되지 않는 것들이 있다.

  · **치우침 vs 흔들림**: |평균| 은 둘을 뭉갠다. 06-12 실측에서 A 는 8/8 전부 음수
    (−9.2~−18.7cm), B 는 9/9 전부 양수(+2.8~+14.4cm)로 계통적으로 밀렸고, C 는
    음수 6/양수 2 로 최적점 부근에서 부호가 무작위였다. 같은 3cm 라도 의미가 다르다 —
    치우침은 보정으로 줄일 수 있고 흔들림은 못 줄인다.
  · **경로 모양**: 평균 3cm 는 (a) 처음부터 3cm 평행이동 (b) 0→6cm 선형 드리프트
    (c) ±5cm 지그재그 에서 모두 나온다.
  · **구간 길이 의존**: 선형 드리프트면 평균 = 종점편차/2 이므로 구간이 짧으면 평균이 작아진다.
    조기 종료 trial 이 좋아 보이는 편향이 생긴다. 드리프트 기울기(cm/m)는 이에 둔감하다.

`payload_rl/marker_tracker.get_forward_phase_metrics()` 와 같은 정의를 쓴다. 차이는
진행축뿐이다 — 노드는 기준선 방향 forward 거리를, 여기서는 프레임 CSV 에 그 컬럼이 없어
`distance_to_marker` 의 감소분(= 출발 시 거리 − 현재 거리)을 진행거리로 쓴다.

주의
  · `used_in_average=1` 필터가 필수다. 빼면 pose-flip outlier 와 다음 trial 복귀 프레임이
    섞여 ±30cm 로 보인다.
  · 06-12 데이터의 `episode_id` 는 세션 재시작 때문에 겹친다([1,2,3,4,8,2,5,6]).
    이 모듈은 **시각순으로 나타난 순서대로** trial 을 끊는다(같은 id 가 다시 나오면 새 trial).

사용:
    python3 tools/dlat_metrics.py <marker_frames.csv> [--stats <training_stats.csv>]
      --stats 를 주면 stats CSV 의 d_lat_mean / d_lat_max 와 비교해 재현 여부를 검증한다.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

NAN = float("nan")
METRIC_KEYS = ("n", "mean_abs", "rms", "max_abs", "bias", "sd",
               "resid_sd", "drift_cm_per_m", "d_lat_end", "span_m")


def load_forward_trials(path, phase="forward"):
    """[(episode_id, [(d_lateral, distance_to_marker), ...]), ...] — 시각순.

    같은 episode_id 가 떨어져서 다시 나오면 별도 trial 로 끊는다 (06-12 id 충돌 대응).
    """
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("phase") != phase:
                continue
            if str(r.get("used_in_average", "0")).strip() not in ("1", "True", "true"):
                continue
            try:
                d = float(r["d_lateral_raw"])
                dist = float(r["distance_to_marker"])
                ep = int(r["episode_id"])
                ts = float(r["timestamp"])
            except (KeyError, ValueError):
                continue
            if math.isnan(d) or math.isnan(dist):
                continue
            rows.append((ts, ep, d, dist))
    rows.sort(key=lambda x: x[0])

    trials, cur_ep, cur = [], None, []
    for _ts, ep, d, dist in rows:
        if cur_ep is None or ep != cur_ep:
            if cur:
                trials.append((cur_ep, cur))
            cur_ep, cur = ep, []
        cur.append((d, dist))
    if cur:
        trials.append((cur_ep, cur))
    return trials


def metrics(samples):
    """[(d_lateral, distance_to_marker)] → 지표 dict (단위: m, 드리프트만 cm/m)."""
    if not samples:
        return {k: (0 if k == "n" else NAN) for k in METRIC_KEYS}
    d = np.array([s[0] for s in samples], dtype=float)
    dist = np.array([s[1] for s in samples], dtype=float)
    # 진행거리 — 마커까지 거리가 줄어드는 만큼 전진한 것으로 본다
    prog = dist[0] - dist
    n = len(d)
    out = {
        "n": n,
        "mean_abs": float(np.mean(np.abs(d))),
        "rms": float(np.sqrt(np.mean(d ** 2))),
        "max_abs": float(np.max(np.abs(d))),
        "bias": float(np.mean(d)),
        "sd": float(np.std(d, ddof=1)) if n > 1 else NAN,
        "span_m": float(np.max(prog) - np.min(prog)),
        "drift_cm_per_m": NAN,
        "resid_sd": NAN,
        "d_lat_end": NAN,
    }
    if n >= 3 and out["span_m"] >= 0.5:
        slope, intercept = np.polyfit(prog, d, 1)
        out["drift_cm_per_m"] = float(slope) * 100.0
        resid = d - (slope * prog + intercept)
        out["resid_sd"] = float(np.std(resid, ddof=1))
    tail = prog >= (np.max(prog) - 0.25)
    if int(tail.sum()) > 0:
        out["d_lat_end"] = float(np.mean(d[tail]))
    return out


def trial_metrics(frames_csv):
    """[(episode_id, metrics dict), ...] — 시각순."""
    return [(ep, metrics(s)) for ep, s in load_forward_trials(frames_csv)]


def _load_stats(stats_csv):
    out = []
    with open(stats_csv) as f:
        for r in csv.DictReader(f):
            if str(r.get("reason", "")) != "success":
                continue
            try:
                out.append((float(r["d_lat_mean"]), float(r["d_lat_max"])))
            except (KeyError, ValueError):
                continue
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_csv")
    ap.add_argument("--stats", default=None,
                    help="training_stats CSV — d_lat_mean/d_lat_max 재현 검증")
    args = ap.parse_args()

    tm = trial_metrics(args.frames_csv)
    if not tm:
        print("forward 프레임이 없다 (used_in_average=1 필터 확인)")
        return 1

    print(f"{os.path.basename(args.frames_csv)} — trial {len(tm)}개\n")
    hdr = (f"{'ep':>4} {'n':>4} {'평균|d|':>8} {'RMS':>7} {'최대':>7} "
           f"{'치우침':>8} {'잔차sd':>7} {'드리프트':>9} {'종점':>8} {'구간':>6}")
    print(hdr)
    print("-" * len(hdr))
    for ep, m in tm:
        print(f"{ep:>4} {m['n']:>4} {m['mean_abs']*100:>8.2f} {m['rms']*100:>7.2f} "
              f"{m['max_abs']*100:>7.2f} {m['bias']*100:>+8.2f} "
              f"{m['resid_sd']*100:>7.2f} {m['drift_cm_per_m']:>+9.2f} "
              f"{m['d_lat_end']*100:>+8.2f} {m['span_m']:>6.2f}")
    print("\n(cm 단위, 드리프트는 cm/m. 치우침·종점은 부호 있음)")

    if args.stats:
        st = _load_stats(args.stats)
        print(f"\nstats CSV 대조 ({len(st)} success 행 vs {len(tm)} trial):")
        n_cmp = min(len(st), len(tm))
        n_mean_ok = n_rms_ok = 0
        for i in range(n_cmp):
            s_mean, s_max = st[i]
            m = tm[i][1]
            dm = abs(s_mean - m["mean_abs"]) * 100
            dr = abs(s_max - m["rms"]) * 100
            n_mean_ok += dm < 0.05
            n_rms_ok += dr < 0.05
            print(f"  [{i+1}] d_lat_mean {s_mean*100:6.2f} vs 계산 {m['mean_abs']*100:6.2f} "
                  f"(Δ{dm:4.2f})   d_lat_max(=RMS) {s_max*100:6.2f} vs RMS "
                  f"{m['rms']*100:6.2f} (Δ{dr:4.2f})")
        print(f"  일치(<0.05cm): 평균 {n_mean_ok}/{n_cmp}, RMS {n_rms_ok}/{n_cmp}")
        print("  * 어긋나는 건 06-12 episode_id 충돌 trial 이다 (시각순 조인의 한계).")
        print("  * RMS 열이 일치하면 stats 의 'd_lat_max' 컬럼이 실제로 RMS 라는 증거다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
