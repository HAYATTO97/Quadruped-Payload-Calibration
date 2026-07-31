#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""로봇 궤적을 위에서 내려다본 그림으로 그린다 (마커 위치 M + 기준선 표시).

핵심은 **기준선이 마커 중심선이 아니라는 것**이다. 매 trial 출발 시 4초간 정지해 측정한
위치 p0 와 헤딩 h0 로 가상의 직선을 만들고, 그 선에서의 수직 거리가 공식 지표다:

    d_lateral = cross2d(h0, p_t - p0)        (marker_tracker.py:11, :354)
      p0 = init phase 평균 위치 (마커 좌표계)
      h0 = init phase 평균 헤딩 (x-z 평면 정규화)

로봇을 출발선에 놓을 때 마커 중심에 정확히 정렬할 수 없으므로 마커는 이 기준선 위에 없다
(06-12 데이터에서 5~40cm 벗어나 있다). 그래서 좌표계를 두 가지로 그릴 수 있게 했다.

부호 규약: h0 가 거의 (0, +1) 이므로 +x 변위에 대해 d_lateral = -h0_z·δx ≈ -δx 다.
즉 **양수 d_lateral 은 마커 좌표계의 -x 쪽**이고, 두 좌표계 그림은 좌우가 반전된다.
(검증: 기준선 재구성으로 구한 좌우 간격의 크기가 CSV d_lateral 과 0.1~0.3cm 내로 일치,
부호만 반대.) marker 모드에는 +d_lateral 방향을 보라색 화살표로 표시한다.

--frame marker  마커 좌표계. 마커가 원점(M), 회색 점선이 마커 중심선.
                기준선은 **기울어진 진한 초록 선**으로 같이 그린다 → 둘이 다른 걸 눈으로 본다.
                로봇을 어디에 놓았는지·헤딩이 얼마나 틀어졌는지가 그대로 보인다.
--frame ref     기준선 좌표계 = 공식 지표. 기준선이 x=0 (진한 초록 실선)이고 로봇은 항상 0 에서
                출발한다. 마커(M)는 x=0 이 아닌 자기 위치에 찍힌다. 조건 비교용은 이쪽.

점은 거리 구간마다 하나씩만 뽑아 번호를 붙이고, 전체 프레임 경로는 옅은 선으로 깐다.
대표점만 그리면 프레임 단위 산포(±2cm 수준)가 경로의 지그재그처럼 보인다.

기본으로 `used_in_average=1` 프레임만 쓴다 (나머지엔 pose-flip outlier 가 섞여 있다).
라벨은 영어로 둔다 — CJK 폰트 없는 환경에서 깨진 적이 있다.

사용:
    ~/torch_env/bin/python3 tools/plot_topdown.py <marker_frames.csv>
    ~/torch_env/bin/python3 tools/plot_topdown.py <csv> --frame ref --step 0.3
    ~/torch_env/bin/python3 tools/plot_topdown.py <csv> --episodes 3,4 --mode overlay

matplotlib 은 torch_env 쪽을 쓴다 (시스템 python3 는 numpy 2.x 와 ABI 충돌).

주의: 06-12 C 세션처럼 `episode_id` 가 겹치는 로그가 있다 (세션 재시작으로 trial 번호가 0 부터
다시 붙은 경우). 거리가 크게 되돌아가면 다른 시행으로 보고 자동 분리한다.
"""
import argparse
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

NAN = float("nan")
REF_COLOR = "#146b3a"


def _cross2d(a, b):
    """marker_tracker._cross2d 와 동일: a[0]*b[1] - a[1]*b[0]."""
    return float(a[0] * b[1] - a[1] * b[0])


def _f(row, key):
    v = row.get(key)
    if v in (None, ""):
        return NAN
    try:
        return float(v)
    except ValueError:
        return NAN


def load_runs(path, phases, split_jump_m, used_only=True):
    """CSV → 시행(dict) 목록.

    시행 분리: episode_id 가 바뀌거나 마커까지 거리가 split_jump_m 이상 되돌아가면
    새 시행으로 본다 (episode_id 중복 로그 대응).
    """
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            if r.get("marker_detected") not in ("1", "True", "true"):
                continue
            if used_only and r.get("used_in_average") not in ("1", "True", "true"):
                continue
            d = _f(r, "distance_to_marker")
            px, pz = _f(r, "robot_pos_marker_x"), _f(r, "robot_pos_marker_z")
            if math.isnan(d) or math.isnan(px) or math.isnan(pz):
                continue
            try:
                ep = int(r["episode_id"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append(dict(
                t=_f(r, "timestamp"), ep=ep, phase=r.get("phase", ""),
                d=d, px=px, pz=pz,
                hx=_f(r, "robot_heading_marker_x"), hz=_f(r, "robot_heading_marker_z"),
                dl=_f(r, "d_lateral_raw")))
    rows.sort(key=lambda v: v["t"])

    groups, cur, cur_ep = [], [], None
    for r in rows:
        if cur_ep is not None and (r["ep"] != cur_ep
                                   or (cur and r["d"] > cur[-1]["d"] + split_jump_m)):
            groups.append((cur_ep, cur))
            cur = []
        cur_ep = r["ep"]
        cur.append(r)
    if cur:
        groups.append((cur_ep, cur))

    runs, skipped = [], []
    for seq, (ep, g) in enumerate(groups, start=1):
        path_pts = [r for r in g if not phases or r["phase"] in phases]
        if len(path_pts) < 3:
            skipped.append((ep, seq, len(path_pts)))
            continue
        run = dict(label=f"ep{ep}", seq=seq,
                   x_marker=np.array([r["px"] for r in path_pts]),
                   dist=np.array([r["d"] for r in path_pts]),
                   d_lat=np.array([r["dl"] for r in path_pts]),
                   p0=None, h0=None, marker_lat_ref=NAN,
                   n_ref_windows=0, ref_from_refresh=False)

        # 기준선 재구성 — 코드 경로를 그대로 흉내낸다.
        #   1) _standstill_finish 에서 standstill 수집분으로 finalize
        #   2) _begin_forward 에서 walk 진입 후 ss_ref_refresh_sec 동안 다시 수집해 finalize
        # 두 창 모두 phase="init" 으로 기록되고, start_collecting 이 직전 수집분을 비우므로
        # 실제 기준선 = **마지막으로 3프레임 이상 모인 창**이다 (3프레임 미만이면 finalize 가
        # 실패하고 이전 기준선이 유지된다). 전체 init 을 한 번에 평균내면 두 창이 섞여 틀린다.
        ini_all = [r for r in g if r["phase"] == "init"
                   and not math.isnan(r["hx"]) and not math.isnan(r["hz"])]
        wins, prev_t = [], None
        for r in ini_all:
            if prev_t is not None and r["t"] - prev_t > 1.0:
                wins.append([])
            if not wins:
                wins.append([])
            wins[-1].append(r)
            prev_t = r["t"]
        ok_wins = [w for w in wins if len(w) >= 3]
        run["n_ref_windows"] = len(wins)
        run["ref_from_refresh"] = len(ok_wins) > 1 and ok_wins[-1] is not wins[0]
        ini = ok_wins[-1] if ok_wins else []
        if len(ini) >= 3:
            p0 = np.array([np.mean([r["px"] for r in ini]),
                           np.mean([r["pz"] for r in ini])])
            h0 = np.array([np.mean([r["hx"] for r in ini]),
                           np.mean([r["hz"] for r in ini])])
            nrm = np.linalg.norm(h0)
            if nrm > 1e-4:
                h0 = h0 / nrm
                v = -p0                      # 마커 원점을 기준선 기준으로 본 벡터
                lat = _cross2d(h0, v)        # 마커의 기준선 대비 횡편차
                along = float(h0 @ v)        # 기준선 방향으로 마커까지 거리
                # init 프레임이 오염되면 값이 터진다 → 그때는 재구성 실패로 둔다
                if abs(lat) < 1.0 and along > 2.0:
                    run.update(p0=p0, h0=h0, marker_lat_ref=lat)
        runs.append(run)
    if skipped:
        print(f"프레임 3개 미만으로 제외한 시행 {len(skipped)}개: "
              + ", ".join(f"ep{e}(run {s}, {n}프레임)" for e, s, n in skipped))
    return runs


def downsample_by_distance(x, d, step):
    """거리 구간(step m)마다 한 점씩. 시작·끝은 항상 포함."""
    if len(x) == 0:
        return x, d
    keep = []
    for e in np.arange(d.max(), d.min() - step, -step):
        c = int(np.argmin(np.abs(d - e)))
        if c not in keep:
            keep.append(c)
    last = int(np.argmin(d))
    if last not in keep:
        keep.append(last)
    keep = sorted(set(keep), key=lambda i: -d[i])
    return x[keep], d[keep]


def ref_line_in_marker_frame(p0, h0, dmax):
    """기준선(p0 + t·h0)을 '횡좌표 vs 마커까지 거리' 평면 위의 곡선으로 변환.

    marker 모드에서 기준선을 그리려면 이 변환이 필요하다. 기준선은 마커 중심선과
    나란하지 않으므로 기울어진 선으로 나타난다 — 그게 이 그림의 요점이다.
    """
    along_max = float(h0 @ (-p0)) + 0.5
    ts = np.linspace(0.0, max(along_max, 0.1), 200)
    pts = p0[None, :] + ts[:, None] * h0[None, :]
    dist = np.linalg.norm(pts, axis=1)
    # 기준선은 마커 옆을 지나가므로 최근접점을 지나면 거리가 다시 늘어난다. 그대로 그리면
    # 선이 접혀 V 자로 보이니 최근접점에서 끊는다.
    stop = int(np.argmin(dist)) + 1
    x, dist = pts[:stop, 0], dist[:stop]
    ok = dist <= dmax * 1.05
    return x[ok], dist[ok]


def annotate_dlat_direction(ax, h0, xlim_cm, dmax):
    """marker 모드에 '+d_lateral 이 어느 쪽인가' 를 화살표로 표시.

    d_lateral = cross2d(h0, v) 이고 h0 는 거의 (0, +1) 이므로 +x 변위에 대해
    d_lateral = -h0_z·δx ≈ -δx 가 된다. 즉 양수 d_lateral 은 마커 좌표계의 -x 쪽이다.
    두 좌표계 그림이 좌우 반전이라는 걸 그림 안에서 알 수 있게 해 둔다.
    """
    sign = -1.0 if h0[1] >= 0 else 1.0          # +d_lateral 이 향하는 x 방향
    y = dmax * 0.55
    x0 = 0.62 * xlim_cm * (1 if sign > 0 else -1)
    ax.annotate("", xy=(x0, y), xytext=(x0 - sign * 0.22 * xlim_cm, y),
                arrowprops=dict(arrowstyle="->", color="tab:purple", lw=1.4))
    ax.annotate("+d_lateral", (x0, y), color="tab:purple", fontsize=7,
                ha="center", va="bottom",
                textcoords="offset points", xytext=(0, 4))


def draw_marker_M(ax, x_cm, ms=13, color="crimson", fs=8):
    ax.plot([x_cm], [0.0], marker="o", ms=ms, color=color, zorder=7,
            mec="k", mew=0.6)
    ax.annotate("M", (x_cm, 0.0), color="white", fontsize=fs, fontweight="bold",
                ha="center", va="center", zorder=8)


def draw_run(ax, run, xvals, step, cmap, annotate_every, show_raw, is_ref,
             dmax, xlim_cm):
    d = run["dist"]
    xs, ds = downsample_by_distance(xvals, d, step)
    n = len(xs)

    # ── 기준선 (가상의 선) ──
    if is_ref:
        ax.axvline(0.0, color=REF_COLOR, ls="-", lw=2.4, zorder=2, alpha=0.95)
    else:
        ax.axvline(0.0, color="0.55", ls=":", lw=1.3, zorder=0)   # 마커 중심선
        if run["p0"] is not None:
            rx, rd = ref_line_in_marker_frame(run["p0"], run["h0"], dmax)
            ax.plot(rx * 100.0, rd, "-", color=REF_COLOR, lw=2.4, zorder=2,
                    alpha=0.95)
            annotate_dlat_direction(ax, run["h0"], xlim_cm, dmax)

    # ── 전체 프레임 경로(옅게) + 거리 구간 대표점 ──
    if show_raw and len(xvals) > n:
        ax.plot(xvals * 100.0, d, "-", color="0.85", lw=0.8, zorder=1)
    ax.plot(xs * 100.0, ds, "-", color="0.5", lw=1.2, zorder=3)
    ax.scatter(xs * 100.0, ds, c=cmap(np.linspace(0.15, 0.95, n)), s=46,
               zorder=4, edgecolors="k", linewidths=0.4)
    for i, (xi, di) in enumerate(zip(xs, ds), start=1):
        if annotate_every > 1 and i % annotate_every != 0 and i not in (1, n):
            continue
        ax.annotate(str(i), (xi * 100.0, di), fontsize=7, zorder=6,
                    textcoords="offset points", xytext=(6, -3))

    # ── 마커 M ──
    mx = 0.0 if not is_ref else run["marker_lat_ref"]
    if not math.isnan(mx):
        draw_marker_M(ax, mx * 100.0)
    return n, xs, ds


def setup_axes(ax, xlim_cm, dmax, title, xlabel):
    ax.set_xlim(-xlim_cm, xlim_cm)
    ax.set_ylim(dmax * 1.05, -0.4)           # 마커(거리 0)가 위, 출발점이 아래
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("distance to marker (m)", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="marker_frames_*.csv 경로")
    ap.add_argument("--frame", choices=["marker", "ref"], default="marker",
                    help="marker=마커 좌표계(마커 원점 M, 기준선은 기울어진 진한 선) / "
                         "ref=기준선 좌표계(기준선이 x=0, 공식 지표 d_lateral)")
    ap.add_argument("--episodes", default="", help="그릴 시행 (예 1,2,5). 비우면 전부")
    ap.add_argument("--step", type=float, default=0.25, help="점 간격(m)")
    ap.add_argument("--phases", default="forward",
                    help="경로로 쓸 phase. init 은 기준선 재구성용으로 항상 읽는다")
    ap.add_argument("--mode", choices=["grid", "overlay"], default="grid")
    ap.add_argument("--split-jump", type=float, default=1.0,
                    help="거리가 이만큼 되돌아가면 다른 시행으로 분리(m)")
    ap.add_argument("--annotate-every", type=int, default=1)
    ap.add_argument("--no-raw", action="store_true", help="전체 프레임 옅은 선 생략")
    ap.add_argument("--all-frames", action="store_true",
                    help="used_in_average=0 프레임까지 포함 (pose-flip outlier 포함)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        print(f"파일 없음: {args.csv}")
        return 1
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    runs = load_runs(args.csv, phases, args.split_jump,
                     used_only=not args.all_frames)
    if not runs:
        print(f"그릴 데이터 없음 (phase={phases})")
        return 1
    if args.episodes:
        want = {f"ep{t.strip()}" for t in args.episodes.split(",") if t.strip()}
        runs = [r for r in runs if r["label"] in want]
        if not runs:
            print(f"선택한 episode 없음: {args.episodes}")
            return 1

    is_ref = args.frame == "ref"
    if is_ref:
        keep = []
        for r in runs:
            ok = ~np.isnan(r["d_lat"])
            if ok.sum() < 3:
                print(f"  {r['label']}/r{r['seq']}: d_lateral_raw 부족 — 제외")
                continue
            r["xvals"] = r["d_lat"][ok]
            r["dist"] = r["dist"][ok]
            keep.append(r)
        runs = keep
        if not runs:
            print("ref 좌표계로 그릴 데이터 없음")
            return 1
        xlabel = "d_lateral — deviation from reference line (cm)"
    else:
        for r in runs:
            r["xvals"] = r["x_marker"]
        xlabel = "lateral position in marker frame (cm)"

    no_ref = [f"{r['label']}/r{r['seq']}" for r in runs if r["p0"] is None]
    if no_ref:
        what = "M 위치" if is_ref else "기준선"
        print(f"기준선 재구성 실패(init 프레임 부족·오염) {len(no_ref)}개: "
              + ", ".join(no_ref) + f"  → 이 패널은 {what}를 표시하지 못한다")

    xs_all = [np.abs(r["xvals"]).max() for r in runs]
    if is_ref:
        xs_all += [abs(r["marker_lat_ref"]) for r in runs
                   if not math.isnan(r["marker_lat_ref"])]
    xlim = max(3.0, max(xs_all) * 100.0 * 1.2)
    dmax = max(r["dist"].max() for r in runs)
    cmap = plt.get_cmap("viridis")
    base = os.path.basename(args.csv).replace(".csv", "")
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.csv)),
                                   f"topdown_{base}.png")

    if is_ref:
        note = ("Dark green = REFERENCE LINE (per trial: start position + start "
                "heading). Here it IS x=0, so every run starts at 0.\n"
                "M (red) = marker. M is NOT on the reference line — the robot cannot "
                "be placed perfectly aligned, so M sits off-axis by a per-trial amount.\n"
                "Sign note: +d_lateral points toward -x of the marker frame, so this "
                "panel is mirrored left-right vs the --frame marker view.")
    else:
        note = ("Dark green = REFERENCE LINE (per trial: start position + start "
                "heading) — the line d_lateral is measured from. Dotted grey = marker "
                "centerline.\nM (red) = marker at this frame's origin. The green line "
                "is tilted away from M: that tilt is placement/heading error, not drift. "
                "Purple arrow = +d_lateral direction.")
    note += ("\nFaint line = all frames; dots = one sample per distance bin; "
             "numbers = order of travel. Lateral axis magnified.")

    if args.mode == "overlay":
        fig, ax = plt.subplots(figsize=(7.5, 9))
        cols = plt.get_cmap("tab10")
        for i, r in enumerate(runs):
            xs, ds = downsample_by_distance(r["xvals"], r["dist"], args.step)
            c = cols(i % 10)
            if not args.no_raw:
                ax.plot(r["xvals"] * 100.0, r["dist"], "-", color=c, lw=0.7,
                        alpha=0.3, zorder=1)
            ax.plot(xs * 100.0, ds, "-o", color=c, ms=5, lw=1.2, zorder=3,
                    label=f"{r['label']}/r{r['seq']}")
            if not is_ref and r["p0"] is not None:
                rx, rd = ref_line_in_marker_frame(r["p0"], r["h0"], dmax)
                ax.plot(rx * 100.0, rd, "-", color=c, lw=1.6, alpha=0.45, zorder=2)
            if is_ref and not math.isnan(r["marker_lat_ref"]):
                draw_marker_M(ax, r["marker_lat_ref"] * 100.0, ms=11, color=c, fs=7)
        if is_ref:
            ax.axvline(0.0, color=REF_COLOR, ls="-", lw=2.4, zorder=2)
        else:
            ax.axvline(0.0, color="0.55", ls=":", lw=1.3, zorder=0)
            draw_marker_M(ax, 0.0)
        setup_axes(ax, xlim, dmax, args.title or f"Top-down paths — {base}", xlabel)
        ax.legend(fontsize=7, loc="upper right")
        fig.suptitle(note, fontsize=8, y=0.998)
    else:
        n = len(runs)
        ncol = min(4, n)
        nrow = int(np.ceil(n / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(3.7 * ncol, 4.9 * nrow),
                                squeeze=False)
        for i, r in enumerate(runs):
            ax = axs[i // ncol][i % ncol]
            _n, xs, ds = draw_run(ax, r, r["xvals"], args.step, cmap,
                                  args.annotate_every, not args.no_raw, is_ref,
                                  dmax, xlim)
            bins = np.arange(r["dist"].min(), r["dist"].max() + args.step, args.step)
            bi = np.digitize(r["dist"], bins)
            sds = [r["xvals"][bi == k].std(ddof=1) * 100.0
                   for k in set(bi) if (bi == k).sum() >= 3]
            sd_txt = f"  scatter ±{np.mean(sds):.1f}" if sds else ""
            mtxt = ("" if math.isnan(r["marker_lat_ref"])
                    else f"  M@{r['marker_lat_ref']*100:+.0f}cm")
            setup_axes(ax, xlim, dmax,
                       f"{r['label']}/r{r['seq']}  end {xs[-1]*100:+.1f}{sd_txt}{mtxt}",
                       xlabel)
        for j in range(len(runs), nrow * ncol):
            axs[j // ncol][j % ncol].axis("off")
        fig.suptitle((args.title or f"Top-down paths — {base}") + "\n" + note,
                     fontsize=9)

    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print(f"저장: {out}")
    print(f"시행 {len(runs)}개, 좌표계={args.frame}, 점 간격 {args.step}m")
    for r in runs:
        xs, _ = downsample_by_distance(r["xvals"], r["dist"], args.step)
        m = r["marker_lat_ref"]
        print(f"  {r['label']}/r{r['seq']}: {len(r['xvals'])}프레임 → {len(xs)}점, "
              f"거리 {r['dist'].max():.2f}→{r['dist'].min():.2f}m, "
              f"종료 {xs[-1]*100:+.1f}cm"
              + ("" if math.isnan(m) else f", 마커의 기준선 편차 {m*100:+.1f}cm"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
