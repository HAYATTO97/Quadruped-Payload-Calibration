#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""온라인(수집 세션) · 오프라인(재학습) 강화학습 성능 그래프.

두 학습은 성격이 다르므로 그림도 나눈다:

  online   로봇이 실제로 걸으며 trial 마다 정책을 갱신한다. 성능 = 걸을 때의
           횡편차 |d_lateral| 이고, x 축은 episode 다.
  offline  버퍼를 놓고 책상에서 돌린다. 성능 = 손실 곡선이고 x 축은 step 이다.

라벨은 전부 영어다 — CJK 폰트가 없는 환경에서 글자가 깨지기 때문
(tools/plot_eval3way.py 와 같은 이유).

**y 축을 두 개 쓰지 않는다.** 단위가 다른 두 양은 패널을 나눈다. 한 축에 겹치면
눈금 배치만으로 아무 상관관계나 만들어 보일 수 있다.

사용:
    # 최신 세션 + 최신 오프라인 로그 2개
    python3 tools/plot_learning.py

    # 특정 세션 / 특정 학습 태그 비교
    python3 tools/plot_learning.py --session 20260805 --tags full100,full99
    python3 tools/plot_learning.py --mode online
    python3 tools/plot_learning.py --mode offline --tags full100,full99

환경: matplotlib 이 있는 ~/torch_env 로 돌린다 (시스템 python3 는 numpy ABI 충돌).
출력: results/payload_rl/learning_curves/<stamp>/*.png
"""
import argparse
import csv
import glob
import os
import re
import sys
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)

# 참조 팔레트 categorical slot 1~3 (light). 값을 바꾸지 않고 그대로 쓴다 —
# 이 3개는 all-pairs 로 검증된 조합이라 재검증 대상이 아니다. 순서를 고정해
# 쓰고 절대 순환시키지 않는다 (계열이 늘면 색이 아니라 패널을 늘린다).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK = "#0b0b0b"        # text-primary
INK2 = "#52514e"       # text-secondary
GRID = "#d8d7d2"
LIMIT_MARK = "#e34948"  # status: 실패 trial 표시 (계열색 아님)

plt.rcParams.update({
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK2,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "grid.color": GRID, "grid.linewidth": 0.6,
    "legend.frameon": False, "legend.fontsize": 8,
    "font.size": 9,
    "lines.linewidth": 2.0,
})


def _f(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return float("nan")


def resolve_session(session=""):
    if session:
        return session
    days = [d for d in os.listdir(BASE)
            if re.fullmatch(r"\d{8}", d) and os.path.isdir(f"{BASE}/{d}/stats")]
    if not days:
        raise FileNotFoundError(f"세션 폴더가 없다: {BASE}/YYYYMMDD/stats/")
    return max(days)


def load_session(session):
    """세션에서 **가장 긴** stats CSV 를 고른다.

    한 날짜 폴더에 짧게 죽은 세션 파일이 여러 개 섞여 있다(08-05 는 7개 중 6개가
    1~3 trial). 가장 최근이 아니라 가장 긴 것이 그 날의 본 세션이다.
    """
    files = sorted(glob.glob(f"{BASE}/{session}/stats/training_stats_*.csv"))
    if not files:
        raise FileNotFoundError(f"stats CSV 가 없다: {BASE}/{session}/stats/")
    best, best_rows = None, []
    for p in files:
        rows = list(csv.DictReader(open(p)))
        if len(rows) > len(best_rows):
            best, best_rows = p, rows
    return best, best_rows


def rolling_median(x, w):
    """중심 정렬 이동 중앙값. 평균이 아니라 중앙값인 이유 — 실패 trial 의 |d_lat| 이
    수십 배라 평균은 그 한 점을 따라 튀어 추세선이 데이터를 설명하지 못한다."""
    n = len(x)
    out = np.full(n, np.nan)
    h = w // 2
    for i in range(n):
        lo, hi = max(0, i - h), min(n, i + h + 1)
        seg = x[lo:hi]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = np.median(seg)
    return out


def plot_online(rows, session, src, out_dir, warmup_steps=32):
    ep = np.array([_f(r, "episode") for r in rows])
    step = np.array([_f(r, "total_steps") for r in rows])
    dlat = np.array([_f(r, "d_lat_mean") for r in rows])
    ox = np.array([_f(r, "offset_x") for r in rows])
    oy = np.array([_f(r, "offset_y") for r in rows])
    ok = np.array([r.get("reason") == "success" for r in rows])
    n_lim = int((~ok).sum())

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))

    # ── A: episode 별 성능 ──────────────────────────────────────────────
    ax = axes[0]
    ax.axvspan(ep.min() - 0.5, warmup_steps + 0.5, color="#000000", alpha=0.045,
               lw=0, zorder=0)
    ax.annotate(f"random exploration\n(first {warmup_steps} steps)",
                xy=(warmup_steps / 2, dlat[~np.isnan(dlat)].max()),
                ha="center", va="top", fontsize=7.5, color=INK2)
    ax.scatter(ep[ok], dlat[ok], s=22, color=SERIES[0], alpha=0.75,
               edgecolors="none", zorder=3, label="success")
    if n_lim:
        ax.scatter(ep[~ok], dlat[~ok], s=34, facecolors="none",
                   edgecolors=LIMIT_MARK, linewidths=1.4, zorder=4,
                   label="d_lateral limit")
    # 추세선은 **success 만** 쓴다. 실패 trial 의 |d_lat| 은 한계값 0.5 에서 잘린
    # "0.5 이상" 이라는 뜻이지 실제 편차의 측정치가 아니다. 섞어서 중앙값을 내면
    # 걷기 품질이 아니라 실패율을 절반쯤 그리는 선이 된다.
    d_succ = np.where(ok, dlat, np.nan)
    trend = rolling_median(d_succ, 11)
    ax.plot(ep, trend, color=INK, lw=2.0, zorder=5,
            label="rolling median (11, success only)")
    ax.set_yscale("log")
    ax.set_xlabel("episode")
    ax.set_ylabel("|d_lateral| per episode  (m, log)")
    ax.set_title("Online RL — walking performance", color=INK, loc="left")
    ax.grid(True, which="major", axis="y", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="upper right")

    # ── B: 액션 공간 커버리지 ───────────────────────────────────────────
    ax = axes[1]
    warm = step <= warmup_steps
    ax.scatter(ox[warm] * 100, oy[warm] * 100, s=26, color=SERIES[1],
               alpha=0.8, edgecolors="none", label="random exploration")
    ax.scatter(ox[~warm] * 100, oy[~warm] * 100, s=26, color=SERIES[0],
               alpha=0.8, edgecolors="none", label="policy")
    ax.axhline(0, color=GRID, lw=1.0, zorder=0)
    ax.axvline(0, color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("offset_x applied  (cm)")
    ax.set_ylabel("offset_y applied  (cm)")
    ax.set_title("Action coverage", color=INK, loc="left")
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="best")

    fig.suptitle(f"Session {session}   n={len(rows)}   "
                 f"success {int(ok.sum())} / limit {n_lim}",
                 x=0.008, ha="left", fontsize=10, color=INK)
    fig.text(0.008, -0.02, f"source: {os.path.basename(src)}",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = os.path.join(out_dir, f"online_{session}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


def plot_online_learning(rows, session, src, out_dir,
                         warmup_steps=32, batch_size=16):
    """온라인 학습 자체의 곡선 — critic/actor loss 와 엔트로피 온도 alpha.

    성능 그림(plot_online)과 다른 것을 본다. 저쪽은 "로봇이 얼마나 똑바로 걸었나",
    이쪽은 "학습기가 어떻게 움직였나" 다.

    **경계가 두 개다.** 하나로 착각하기 쉬워서 둘 다 그린다:
      episode = batch_size  그래디언트 갱신 시작 (버퍼가 batch 만큼 모인 시점)
      episode = warmup_steps + 1  정책이 액션을 내기 시작 (그 전엔 랜덤)
    그 사이 구간은 **행동은 랜덤인데 학습은 돌아가는** 구간이다.
    """
    ep = np.array([_f(r, "episode") for r in rows])
    critic = np.array([_f(r, "critic_loss") for r in rows])
    actor = np.array([_f(r, "actor_loss") for r in rows])
    alpha = np.array([_f(r, "alpha") for r in rows])

    # 갱신 전 구간은 0 이 기록된다 — 측정값이 아니라 "아직 안 했음" 이므로
    # 로그 축에서 빼야 한다. 0 을 그대로 두면 로그 축이 그 점을 버리면서
    # 선이 조용히 끊기거나 축 범위가 무너진다.
    started = ep >= batch_size
    critic_m = np.where(started & (critic > 0), critic, np.nan)
    actor_m = np.where(started, actor, np.nan)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.8))
    panels = [
        (axes[0], critic_m, "critic loss", "Critic loss (TD error)", True),
        (axes[1], actor_m, "actor loss", "Actor loss (policy objective)", False),
        (axes[2], alpha, "alpha", "Entropy temperature (alpha)", False),
    ]
    for i, (ax, y, ylab, title, logy) in enumerate(panels):
        ax.plot(ep, y, color=SERIES[i], lw=2.0, zorder=4)
        # 두 경계. 색이 아니라 선 모양으로 구분한다 — 계열색이 아니라 주석이다.
        ax.axvline(batch_size, color=INK2, lw=1.0, ls=":", zorder=2)
        ax.axvline(warmup_steps + 1, color=INK2, lw=1.0, ls="--", zorder=2)
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("episode")
        ax.set_ylabel(ylab)
        ax.set_title(title, color=INK, loc="left")
        ax.grid(True, which="major", axis="y", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # 경계 설명은 패널 안이 아니라 캡션에 한 번만 둔다. 패널마다 쓰면 곡선과 겹치고,
    # 세 번 쓰면 잉크만 늘고 알려주는 건 같다.
    fig.suptitle(f"Online RL — learning dynamics   session {session}   "
                 f"n={len(rows)}", x=0.006, ha="left", fontsize=10, color=INK)
    fig.text(0.006, -0.03,
             f"source: {os.path.basename(src)}     "
             f"dotted line = updates start (buffer reaches batch {batch_size})     "
             f"dashed line = policy actions start (after {warmup_steps} random)",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p = os.path.join(out_dir, f"online_learning_{session}.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


def find_offline_logs(tags):
    """태그별 최신 offline 로그. 태그를 안 주면 최신 2개 실행을 고른다."""
    all_logs = sorted(glob.glob(f"{BASE}/offline_logs/*.csv"),
                      key=os.path.getmtime, reverse=True)
    if not all_logs:
        return []
    if not tags:
        return all_logs[:2][::-1]
    picked = []
    for t in tags:
        hit = [p for p in all_logs
               if os.path.basename(p).startswith(f"{t}_")]
        if hit:
            picked.append(hit[0])
        else:
            print(f"[warn] 태그 '{t}' 로그를 못 찾았다 — 건너뛴다", file=sys.stderr)
    return picked


def plot_offline(log_paths, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for i, path in enumerate(log_paths):
        name = os.path.basename(path).replace(".csv", "")
        rows = list(csv.DictReader(open(path)))
        if not rows:
            continue
        step = np.array([_f(r, "step") for r in rows])
        critic = np.array([_f(r, "critic_loss") for r in rows])
        v1 = np.array([_f(r, "val_q1_mse") for r in rows])
        v2 = np.array([_f(r, "val_q2_mse") for r in rows])
        val = np.nanmean(np.vstack([v1, v2]), axis=0)
        c = SERIES[i % len(SERIES)]

        axes[0].plot(step, critic, color=c, label=name)
        axes[1].plot(step, val, color=c, label=name)
        # early stopping 이 고른 지점 — 저장된 정책이 어느 step 인지가 핵심 정보다
        b = int(np.nanargmin(val))
        axes[1].scatter([step[b]], [val[b]], s=46, color=c, zorder=5,
                        edgecolors="#fcfcfb", linewidths=1.5)
        axes[1].annotate(f"best @ {int(step[b])}", (step[b], val[b]),
                         textcoords="offset points", xytext=(6, -12),
                         fontsize=7.5, color=INK2)

    axes[0].set_xlabel("gradient step")
    axes[0].set_ylabel("critic loss (train)")
    axes[0].set_title("Offline RL — training loss", color=INK, loc="left")
    axes[1].set_xlabel("gradient step")
    axes[1].set_ylabel("Q MSE on held-out set")
    axes[1].set_title("Offline RL — validation (drives early stopping)",
                      color=INK, loc="left")
    for ax in axes:
        ax.set_yscale("log")
        ax.grid(True, which="major", axis="y", zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    # 범례는 한 번만. 같은 계열이 두 패널에 같은 색으로 있으므로 두 번 찍으면
    # 잉크만 늘고 알려주는 게 없다.
    if len(log_paths) > 1:
        axes[0].legend(loc="upper right")
    fig.tight_layout()
    p = os.path.join(out_dir, "offline_learning.png")
    fig.savefig(p, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["online", "offline", "both"],
                    default="both")
    ap.add_argument("--session", default="", help="YYYYMMDD (생략 시 최신)")
    ap.add_argument("--tags", default="",
                    help="오프라인 학습 태그 쉼표 구분 (생략 시 최신 2개)")
    ap.add_argument("--warmup-steps", type=int, default=32,
                    help="랜덤 탐색 구간 (config warmup_steps 와 같게)")
    ap.add_argument("--batch-size", type=int, default=16,
                    help="온라인 갱신이 시작되는 버퍼 크기 (config batch_size 와 같게)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out or os.path.join(REPO, "results", "payload_rl",
                                       "learning_curves", stamp)
    os.makedirs(out_dir, exist_ok=True)
    made = []

    if args.mode in ("online", "both"):
        session = resolve_session(args.session)
        src, rows = load_session(session)
        print(f"[online]  세션 {session}  {os.path.basename(src)}  n={len(rows)}")
        made.append(plot_online(rows, session, src, out_dir, args.warmup_steps))
        made.append(plot_online_learning(rows, session, src, out_dir,
                                         args.warmup_steps, args.batch_size))

    if args.mode in ("offline", "both"):
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        logs = find_offline_logs(tags)
        if not logs:
            print("[offline] 로그가 없다 — 먼저 scripts/s3_offline.sh 를 돌릴 것",
                  file=sys.stderr)
        else:
            for p in logs:
                print(f"[offline] {os.path.basename(p)}")
            made.append(plot_offline(logs, out_dir))

    for p in made:
        print(f"[save] {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
