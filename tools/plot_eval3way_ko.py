#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-way 평가(A/B/C) 결과를 사람이 한눈에 보는 한글 그림 한 장으로 그린다.

기존 그림들과의 관계
--------------------
`plot_eval3way.py`(4패널, 영어)와 `plot_topdown.py`(조건별 8패널 × 6장, 영어)는
**진단용**이다 — 시행 하나하나의 궤적·산포·마커 위치를 다 보여준다. 발표나 보고에서
"그래서 결론이 뭔가" 를 묻는 사람에게는 패널이 48개면 아무것도 안 보인다.

이 스크립트는 그 질문 하나만 답한다:
  1) 보정이 횡편차를 줄였는가 — 조건별 시행 산포 (위 패널)
  2) 걸어가면서 어떻게 벌어지는가 — 조건별 궤적 (아래 3패널)

뺀 것: 시행별 점 번호, 마커 M 위치, 마커 좌표계, 드리프트율 패널, offset_y 회귀.
전부 진단에는 필요하지만 결론을 읽는 데는 방해가 된다. 필요하면 위 두 도구를 쓴다.

부호 규약: 아래 패널의 y 는 **부호 있는** d_lateral (기준선 대비). 0 이 목표다.
위 패널은 공식 지표인 시행 평균 |횡편차| (stats CSV 의 `d_lat_mean`) 라서 항상 양수다.

한글 라벨을 쓰므로 CJK 폰트가 필요하다. 없으면 경고를 내고 영어로 떨어진다
(`plot_topdown.py` 가 영어를 고수하는 이유가 그거다).

사용:
    ~/torch_env/bin/python3 tools/plot_eval3way_ko.py
    ~/torch_env/bin/python3 tools/plot_eval3way_ko.py --out /경로/그림.png
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
DATA = os.path.join(ROOT, "results", "eval_3way_20260612")
OUT = os.path.join(ROOT, "results", "payload_rl", "docs",
                   "eval3way_ABC_20260612_ko.png")

START_DIST_M = 4.0        # 출발선은 마커에서 약 4 m
SPLIT_BACK_M = 1.0        # 전진 거리가 이만큼 되돌아가면 다른 시행 (plot_topdown 과 동일)
MATCH_TOL_CM = 0.5        # 프레임 로그 ↔ stats 시행 정합 허용 오차

# 범주형 색 — 정해진 순서대로 배정한다(순환 금지). 3색 전 쌍이 색각 이상에서도
# 분리된다(OKLab ΔE 9.2 / 정상시 24.0, light surface 기준).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, MUTED = "#1a1a1a", "#4a4a4a", "#8a8a8a"
GRID = "#dcdcdc"

# (키, 세션 timestamp). 표시 이름은 L[lang]["cond"] 에 있다 — 영어 대체 경로가
# 한글을 흘리면 폰트 없는 환경에서 라벨이 통째로 깨진다(그게 이 인자의 존재 이유다).
COND = [("A", "205918"), ("B", "211148"), ("C", "211751")]

L = dict(  # 한글 / 영어 대체
    ko=dict(
        title="페이로드 보정 3-way 평가 — A(무보정) · B(GP 추정) · C(SAC 정책)",
        sub="2026-06-12 · 조건당 8 시행 · 마커 4 m 앞에서 출발해 약 2.7 m 직진",
        p1="① 시행별 평균 횡편차 — 0 에 가까울수록 똑바로 걸었다",
        p1x="시행 평균 |횡편차|  (cm)",
        p2="② 걸어가면서 어느 쪽으로 벌어졌나 — 굵은 선이 조건 평균",
        p2y="기준선 대비 횡편차  (cm)",
        p2x="출발점에서 전진한 거리  (m)",
        mean="평균", se="표준오차", first="1번 시행",
        ref="기준선(목표)", each="개별 시행", other="다른 조건 평균",
        cond={"A": ("A 무보정", "보정 없음 · 8.0 kg"),
              "B": ("B GP 추정", "offset_y −3 cm · 9.0 kg"),
              "C": ("C SAC 정책", "정책이 매 시행 결정")},
    ),
    en=dict(
        title="Payload calibration 3-way eval - A / B / C",
        sub="2026-06-12, 8 trials per condition, ~2.7 m walk from 4 m",
        p1="1) Per-trial mean lateral error - closer to 0 is better",
        p1x="per-trial mean |lateral error|  (cm)",
        p2="2) Where it drifted while walking - thick line = condition mean",
        p2y="lateral deviation from reference line  (cm)",
        p2x="forward travel from start  (m)",
        mean="mean", se="s.e.", first="trial 1",
        ref="reference (target)", each="each trial", other="other conditions",
        cond={"A": ("A no-cal", "no calibration, 8.0 kg"),
              "B": ("B GP est.", "offset_y -3 cm, 9.0 kg"),
              "C": ("C SAC policy", "policy decides each trial")},
    ),
)


def setup_font():
    """CJK 폰트를 찾아 rcParams 에 건다. 없으면 False 를 돌려 영어로 떨어진다."""
    want = ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic",
            "Malgun Gothic", "AppleGothic", "Noto Sans KR")
    have = {f.name for f in fm.fontManager.ttflist}
    for name in want:
        if name in have:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False   # −(U+2212) 깨짐 방지
            return True
    print("경고: CJK 폰트를 못 찾아 영어 라벨로 그린다. "
          "설치: sudo apt install fonts-noto-cjk", file=sys.stderr)
    return False


def load_trials(ts):
    """stats CSV → 시행별 평균 |횡편차| (cm). CSV 행 순서 = 시행 순서."""
    p = os.path.join(DATA, "stats", f"training_stats_20260612_{ts}.csv")
    with open(p) as f:
        return np.array([float(r["d_lat_mean"]) * 100.0 for r in csv.DictReader(f)])


def load_paths(ts, trials, key):
    """marker_frames CSV → 시행별 (전진거리 m, 부호 있는 횡편차 cm) 배열.

    `used_in_average=1` 프레임만 쓴다 — 나머지엔 pose-flip 오측이 섞여 있다.

    시행 분리는 `plot_topdown.load_runs` 와 같은 규칙이다: **시각 순으로 읽고**
    episode_id 가 바뀌거나 전진 거리가 SPLIT_BACK_M 이상 되돌아가면 새 시행으로 본다.
    06-12 C 세션은 노드 재시작으로 episode_id 가 겹쳐서, id 로만 묶으면 서로 다른 두
    시행이 한 궤적으로 합쳐진다(실제로 ep2·ep5 가 각각 두 번 나온다).

    그렇게 나눈 시행을 stats CSV 의 시행 순서에 **평균 |횡편차| 로 맞춰** 붙인다.
    프레임 로그에는 stats 에 없는 시행(중단분)이 섞여 있어서, 두 파일의 시행 수가
    다를 수 있다 — 공식 지표가 있는 것만 그린다.
    """
    p = os.path.join(DATA, "log", f"marker_frames_20260612_{ts}.csv")
    rows = []
    with open(p) as f:
        for r in csv.DictReader(f):
            if r.get("phase") != "forward" or r.get("marker_detected") != "1":
                continue
            if r.get("used_in_average") not in ("1", "True", "true"):
                continue
            dl = r.get("d_lateral_raw")
            if dl in ("", None):
                continue
            rows.append((float(r["timestamp"]), int(r["episode_id"]),
                         START_DIST_M - float(r["distance_to_marker"]),
                         float(dl) * 100.0))
    rows.sort()

    runs, cur, cur_ep = [], [], None
    for _, ep, x, y in rows:
        if cur_ep is not None and (ep != cur_ep or x < cur[-1][0] - SPLIT_BACK_M):
            runs.append(cur)
            cur = []
        cur_ep = ep
        cur.append((x, y))
    if cur:
        runs.append(cur)
    runs = [np.array(v) for v in runs if len(v) > 2]

    # stats 시행 순서에 순차 정합. 어긋나면 조용히 틀리지 않게 경고를 낸다.
    out, i = [], 0
    for a in runs:
        if i < len(trials) and abs(np.abs(a[:, 1]).mean() - trials[i]) <= MATCH_TOL_CM:
            out.append(a)
            i += 1
    if len(out) != len(trials):
        print(f"경고: 조건 {key} — stats {len(trials)} 시행 중 {len(out)}개만 "
              f"프레임 로그와 맞았다 (프레임 로그 시행 {len(runs)}개). "
              "궤적 패널은 맞은 것만 그린다.", file=sys.stderr)
    return out


def mean_path(paths, grid, min_n=4):
    """시행들을 공통 격자에 올려 평균 궤적을 만든다. 표본이 min_n 미만인 구간은 NaN."""
    stack = np.full((len(paths), len(grid)), np.nan)
    for i, a in enumerate(paths):
        inside = (grid >= a[0, 0]) & (grid <= a[-1, 0])
        stack[i, inside] = np.interp(grid[inside], a[:, 0], a[:, 1])
    n = np.sum(~np.isnan(stack), axis=0)
    m = np.full(len(grid), np.nan)
    ok = n >= min_n
    m[ok] = np.nanmean(stack[:, ok], axis=0)
    return m


def beeswarm(vals, span=0.30, gap=None):
    """가로 strip 용 세로 오프셋. 난수 대신 결정적으로 배치해 실행마다 같은 그림이 나온다.

    값이 가까운 점들만 위아래로 벌린다 — 겹쳐서 개수를 못 세는 걸 막는 게 목적이다.
    """
    if gap is None:
        gap = (vals.max() - vals.min()) * 0.08 + 1e-9
    slots = [0.0]
    for k in range(1, len(vals)):
        s = span * ((k + 1) // 2) / max(1, len(vals) // 2)
        slots.append(s if k % 2 else -s)
    off = np.zeros(len(vals))
    placed = []                                   # (값, 오프셋)
    for i in np.argsort(vals):                    # 작은 값부터 자리 잡는다
        for s in slots:
            if all(abs(vals[i] - pv) > gap or abs(s - ps) > 1e-6
                   for pv, ps in placed):
                off[i] = s
                placed.append((vals[i], s))
                break
    return off


def panel_strip(ax, trials, t):
    """위 패널 — 조건별 시행 산포 + 평균±표준오차."""
    for i, (vals, col) in enumerate(zip(trials, SERIES)):
        y = len(COND) - 1 - i                     # A 가 맨 위
        off = beeswarm(vals)
        ax.scatter(vals[1:], y + off[1:], s=52, color=col, alpha=0.75,
                   edgecolors="white", linewidths=1.2, zorder=3)
        # 1번 시행 — 설정 전환 버그(07-28 규명)의 영향권. 빼지 않고 표시만 한다.
        ax.scatter(vals[:1], y + off[:1], s=62, facecolors="white",
                   edgecolors=col, linewidths=1.8, zorder=4)

        m = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(len(vals))
        ax.errorbar(m, y - 0.36, xerr=se, fmt="D", ms=8, color=INK,
                    ecolor=INK, elinewidth=2, capsize=4, zorder=5)
        gain = ""                                 # A 대비 개선율
        if i:
            pct = (1 - m / trials[0].mean()) * 100
            gain = (f"   (A 대비 −{pct:.0f}%)" if t is L["ko"]
                    else f"   (-{pct:.0f}% vs A)")
        ax.annotate(f"{m:.1f} cm{gain}", (m + se, y - 0.36),
                    textcoords="offset points", xytext=(10, 0), ha="left",
                    va="center", fontsize=11, fontweight="bold", color=INK)

    ax.set_yticks(range(len(COND)))
    ax.set_yticklabels(["{}\n{}".format(*t["cond"][k]) for k, _ in reversed(COND)],
                       fontsize=11)
    for tick, col in zip(ax.get_yticklabels(), reversed(SERIES)):
        tick.set_color(col)
    ax.set_ylim(-0.7, len(COND) - 0.4)
    ax.set_xlim(0, max(v.max() for v in trials) * 1.12)
    ax.set_xlabel(t["p1x"], fontsize=10, color=INK2)
    ax.set_title(t["p1"], fontsize=12.5, color=INK, pad=10, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)

    # 범례를 색에만 기대지 않게: 마름모·빈 원이 뭔지 글로 적는다
    ax.scatter([], [], s=52, color=MUTED, alpha=0.75, edgecolors="white",
               linewidths=1.2, label=t["each"])
    ax.scatter([], [], s=62, facecolors="white", edgecolors=MUTED,
               linewidths=1.8, label=t["first"])
    ax.plot([], [], "D", ms=8, color=INK, label=f"{t['mean']} ± {t['se']}")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), fontsize=9,
              frameon=False, ncol=3, handletextpad=0.4, columnspacing=1.4,
              labelcolor=INK2)


def panel_paths(axs, paths, t):
    """아래 패널 — 조건별 궤적. 다른 조건 평균을 회색으로 깔아 비교가 되게 한다."""
    grid = np.linspace(0, max(a[-1, 0] for ps in paths for a in ps), 120)
    means = [mean_path(ps, grid) for ps in paths]
    ylim = max(np.nanmax(np.abs(a[:, 1])) for ps in paths for a in ps) * 1.08

    for i, (ax, (key, _), ps, col) in enumerate(zip(axs, COND, paths, SERIES)):
        ax.axhline(0, color=INK2, lw=1.2, zorder=2)
        for j, other in enumerate(means):          # 다른 조건 평균(회색)
            if j == i:
                continue
            ax.plot(grid, other, color=MUTED, lw=1.4, alpha=0.55, zorder=3,
                    label=t["other"] if j == (1 if i == 0 else 0) else None)
            # 회색 선이 어느 조건인지 끝에 직접 적는다 (색만으로 구분하지 않는다)
            last = np.flatnonzero(~np.isnan(other))[-1]
            ax.annotate(COND[j][0], (grid[last], other[last]),
                        textcoords="offset points", xytext=(4, -1),
                        fontsize=9, color=MUTED, va="center", zorder=6)
        for a in ps:                               # 개별 시행
            ax.plot(a[:, 0], a[:, 1], color=col, lw=1.0, alpha=0.35, zorder=4)
        ax.plot(grid, means[i], color=col, lw=2.6, zorder=5,
                label=f"{t['cond'][key][0]} {t['mean']}")

        # 패널 제목은 따로 두지 않는다 — 아래 범례가 이미 조건 이름을 색과 함께 말한다
        ax.set_ylim(-ylim, ylim)
        ax.set_xlim(0, grid[-1])
        ax.set_xlabel(t["p2x"], fontsize=9.5, color=INK2)
        if i == 0:
            ax.set_ylabel(t["p2y"], fontsize=9.5, color=INK2)
            ax.annotate(t["ref"], (grid[-1], 0), textcoords="offset points",
                        xytext=(-4, 5), ha="right", fontsize=8.5, color=INK2)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, length=0)
        leg = ax.legend(loc="upper left", fontsize=9, frameon=False,
                        labelcolor=INK2, handlelength=1.6)
        leg.get_texts()[-1].set_color(col)      # 조건 이름은 그 조건 색으로
        leg.get_texts()[-1].set_fontweight("bold")
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--lang", choices=["ko", "en"], default="ko")
    args = ap.parse_args()

    lang = args.lang
    if lang == "ko" and not setup_font():
        lang = "en"
    t = L[lang]

    trials = [load_trials(ts) for _, ts in COND]
    paths = [load_paths(ts, tr, k) for (k, ts), tr in zip(COND, trials)]

    fig = plt.figure(figsize=(12.5, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.9, 1.3], hspace=0.45,
                          wspace=0.09, left=0.185, right=0.975,
                          top=0.835, bottom=0.145)
    ax1 = fig.add_subplot(gs[0, :])
    panel_strip(ax1, trials, t)
    axs2 = [fig.add_subplot(gs[1, i]) for i in range(3)]
    panel_paths(axs2, paths, t)

    fig.text(0.5, 0.955, t["title"], ha="center", fontsize=15,
             fontweight="bold", color=INK)
    fig.text(0.5, 0.918, t["sub"], ha="center", fontsize=10.5, color=INK2)
    # ② 절 제목은 아래 3패널 묶음 위에 한 번만 (패널마다 반복하면 소음이다)
    fig.text(axs2[0].get_position().x0, axs2[0].get_position().y1 + 0.018,
             t["p2"], ha="left", va="bottom", fontsize=12.5, color=INK)

    if lang == "ko":
        a, b, c = (v.mean() for v in trials)
        fig.text(0.5, 0.055,
                 f"읽는 법 — 보정이 횡편차를 {a:.1f} cm 에서 "
                 f"{b:.1f}·{c:.1f} cm 로 줄였다(A 대비 효과는 통계적으로 견고). "
                 "다만 B 와 C 의 우열은 이 8 시행으로 갈리지 않는다.\n"
                 "빈 원으로 그린 각 조건 1번 시행은 설정 전환 버그의 영향권이다"
                 "(2026-07-28 원인 규명, C 의 10.2 cm 가 그 예). "
                 "빼지 않고 원 데이터 그대로 그렸다 — 54 시행 재검증에서 확인한다.",
                 ha="center", va="center", fontsize=9.5, color=INK2,
                 linespacing=1.55)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor="white")
    print(f"저장: {args.out}")
    for (k, _), v, ps in zip(COND, trials, paths):
        print(f"  {k}: {len(v)} 시행, 평균 {v.mean():.2f} ± {v.std(ddof=1):.2f} cm, "
              f"궤적 {len(ps)}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
