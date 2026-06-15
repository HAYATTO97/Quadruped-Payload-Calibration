#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-way 평가 그래프(eval3way png)를 소스 데이터에서 다시 그린다.

라벨을 영어로 둬서 CJK 폰트가 없는 환경에서도 글자가 깨지지 않게 했다.

데이터는 results/eval_3way_20260612/ 아래:
  - stats/training_stats_*.csv : trial별 공식 지표 (d_lat_mean = 마커 좌표계
    횡편차, README 표와 동일)
  - log/marker_frames_*.csv    : 프레임 단위 궤적. 직진 궤적과 드리프트율
    (부호) 분석에 쓴다

세 세션 (각각 10 trial 돌렸고 success 만 기록됨):
  A = 무보정      (offset_x, offset_y, mass) = (0, 0, 8.0)
  B = GP theta-hat                            (0, -0.03, 9.0)
  C = SAC clean82 actor (deterministic)
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "results", "eval_3way_20260612")
OUT = os.path.join(HERE, os.pardir, "docs", "eval3way_20260612.png")

START_DIST_M = 4.0  # 마커에서 약 4m 떨어진 지점에서 출발

# (조건 라벨, 세션 timestamp, 색)
SESSIONS = [
    ("A no-cal\n(0, 0, 8.0)", "205918", "tab:red"),
    ("B GP est.\n(0, -0.03, 9.0)", "211148", "tab:blue"),
    ("C SAC clean82\n(deterministic)", "211751", "tab:green"),
]


def _stats_path(ts):
    return os.path.join(DATA, "stats", f"training_stats_20260612_{ts}.csv")


def _frames_path(ts):
    return os.path.join(DATA, "log", f"marker_frames_20260612_{ts}.csv")


def load_trial_metrics(ts):
    """stats CSV 에서 trial 별 d_lat_mean(m) 과 offset_y 를 읽는다."""
    d_lat, off_y = [], []
    with open(_stats_path(ts)) as f:
        for r in csv.DictReader(f):
            d_lat.append(float(r["d_lat_mean"]))
            off_y.append(float(r["offset_y"]))
    return np.array(d_lat), np.array(off_y)


def load_trajectories(ts):
    """marker_frames 에서 에피소드별 (전진거리_m, 횡편차_cm) 배열을 만든다."""
    eps = {}
    with open(_frames_path(ts)) as f:
        for r in csv.DictReader(f):
            if r["phase"] != "forward" or r["marker_detected"] != "1":
                continue
            dl = r["d_lateral_raw"]
            if dl in ("", None):
                continue
            e = int(r["episode_id"])
            eps.setdefault(e, []).append(
                (START_DIST_M - float(r["distance_to_marker"]), float(dl) * 100.0))
    return [np.array(sorted(v)) for v in eps.values() if len(v) > 2]


def drift_rate_cm_per_m(traj):
    """한 에피소드에서 횡편차(cm) 대 전진거리(m) 의 1차 기울기."""
    x, y = traj[:, 0], traj[:, 1]
    if x.ptp() < 0.1:
        return None
    return float(np.polyfit(x, y, 1)[0])


def main():
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Stage-1 stationary calibration — 3-way eval A/B/C "
                 "(2026-06-12, ~1.5 m stop, success trials)", fontsize=13)

    metrics = [load_trial_metrics(ts) for _, ts, _ in SESSIONS]
    trajs = [load_trajectories(ts) for _, ts, _ in SESSIONS]
    labels = [s[0] for s in SESSIONS]
    colors = [s[2] for s in SESSIONS]

    # 패널 1: trial 별 평균 |횡편차| (cm)
    ax = axs[0, 0]
    for i, ((d_lat, _), c) in enumerate(zip(metrics, colors)):
        cm = d_lat * 100.0
        ax.scatter(np.full_like(cm, i) + np.random.uniform(-0.07, 0.07, len(cm)),
                   cm, color=c, alpha=0.55, s=28, zorder=2)
        m, se = cm.mean(), cm.std(ddof=1) / np.sqrt(len(cm))
        ax.errorbar(i, m, yerr=se, fmt="D", color="k", ms=7, capsize=5, zorder=3)
        ax.annotate(f"{m:.2f}±{se:.2f}", (i, m), textcoords="offset points",
                    xytext=(12, 0), fontsize=9, va="center")
    a_cm = metrics[0][0] * 100.0
    sub = []
    for i in (1, 2):
        b_cm = metrics[i][0] * 100.0
        # Welch t (scipy 안 쓰고 직접 계산)
        t = (a_cm.mean() - b_cm.mean()) / np.sqrt(
            a_cm.var(ddof=1) / len(a_cm) + b_cm.var(ddof=1) / len(b_cm))
        sub.append(f"A vs {labels[i][0]}: t≈{t:.1f}")
    ax.set_xticks(range(3))
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], fontsize=8)
    ax.set_ylabel("mean |lateral error|  (cm)")
    ax.set_title("Per-trial lateral error  (lower = better)\n" + "   ".join(sub),
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # 패널 2: 직진 궤적 (횡편차 vs 전진거리)
    ax = axs[0, 1]
    for traj_list, c, lab in zip(trajs, colors, labels):
        for k, traj in enumerate(traj_list):
            ax.plot(traj[:, 0], traj[:, 1], color=c, alpha=0.4, lw=1,
                    label=lab.replace("\n", " ") if k == 0 else None)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("forward travel from start  (m)")
    ax.set_ylabel("lateral deviation  (cm)")
    ax.set_title("Forward-run trajectories (raw marker-frame lateral)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 패널 3: 조건별 trial 드리프트율
    ax = axs[1, 0]
    drift_by_cond = []
    for i, (traj_list, c) in enumerate(zip(trajs, colors)):
        rates = [r for r in (drift_rate_cm_per_m(t) for t in traj_list)
                 if r is not None]
        drift_by_cond.append(np.array(rates))
        ax.scatter(np.full(len(rates), i)
                   + np.random.uniform(-0.07, 0.07, len(rates)),
                   rates, color=c, alpha=0.55, s=28, zorder=2)
        ax.errorbar(i, np.mean(rates),
                    yerr=np.std(rates, ddof=1) / np.sqrt(len(rates)),
                    fmt="D", color="k", ms=7, capsize=5, zorder=3)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels([l.replace("\n", " ") for l in labels], fontsize=8)
    ax.set_ylabel("drift rate  (cm lateral / m forward)")
    ax.set_title("Per-trial drift rate  (sign = drift direction)", fontsize=10)
    ax.grid(True, alpha=0.3)

    # 패널 4: offset_y 대 드리프트율 → 0 교차점이 최적 y*
    ax = axs[1, 1]
    xs = np.array([metrics[i][1].mean() for i in range(3)])          # offset_y
    ys = np.array([drift_by_cond[i].mean() for i in range(3)])       # 드리프트율
    yerr = np.array([drift_by_cond[i].std(ddof=1)
                     / np.sqrt(len(drift_by_cond[i])) for i in range(3)])
    for i, c in enumerate(colors):
        ax.errorbar(xs[i], ys[i], yerr=yerr[i], fmt="o", color=c, ms=9,
                    capsize=5, label=labels[i].replace("\n", " "))
    slope, intercept = np.polyfit(xs, ys, 1)
    y_star = -intercept / slope
    xline = np.linspace(min(xs.min(), y_star) - 0.005, xs.max() + 0.005, 50)
    ax.plot(xline, slope * xline + intercept, "k--", lw=1.2, alpha=0.7)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axvline(y_star, color="magenta", lw=1.5)
    ax.annotate(f"y* ≈ {y_star:.4f} m", (y_star, 0),
                textcoords="offset points", xytext=(8, 12),
                color="magenta", fontsize=10, fontweight="bold")
    ax.set_xlabel("offset_y  (m)")
    ax.set_ylabel("drift rate  (cm / m)")
    ax.set_title("offset_y vs drift rate → optimal y*", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=130)
    print(f"wrote {OUT}")
    print(f"  panel1 means (cm): "
          f"{[round(m[0].mean()*100, 2) for m in metrics]}")
    print(f"  y* = {y_star:.4f} m  (slope={slope:.1f}, intercept={intercept:.2f})")


if __name__ == "__main__":
    main()
