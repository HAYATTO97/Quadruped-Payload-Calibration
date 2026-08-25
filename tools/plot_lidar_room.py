#!/usr/bin/env python3
"""라이다 방 좌표 로그(`lidar_room_*.csv` + 사이드카 JSON)로 벽·궤적·오차를 그린다.

**왜 rosbag 이 필요 없나** — `lidar_room_node` 가 이미 필요한 걸 다 남긴다:
  CSV      : t_ros, valid, x, y, yaw, d_lat, ref_epoch, fsm_state/label (5Hz)
  사이드카 : epoch 마다 walls[{az0, ang0, d0, rms, npts}], corner_xy, yaw0, ortho_deg
원시 점군(`/unilidar/cloud`)은 프레임당 ~45,000점이라 시간당 수십 GB 인데, 벽 피팅
결과가 이미 위에 있으므로 재현에 불필요하다. Foxglove 재생이 목적이면 파생 토픽만
(`/lidar_room/pose`, `/lidar_room/walls`, `/lidar_room/state`) 담으면 분당 1MB 미만이다.

**좌표 관례 (실측 확인 2026-08-11)** — 방 프레임은 **벽이 정의**하므로 라이다 장착
회전과 무관하게 세계 고정이다:
  x = walls[0](로봇 정면) 까지 거리 → **벽0 은 x=0 선**. 전진하면 x 가 준다 (4.05→1.21 실측)
  y = walls[1](로봇 왼쪽) 까지 거리 → **벽1 은 y=0 선**. 횡방향이 이 축이다
  d_lat = y - y0  (y0 = 그 epoch 기준 시점의 y)

**`ref_epoch` 을 반드시 존중할 것** — `--ref-each-trial` 이면 trial 마다 기준을 다시
잡는다. d_lat 의 원점(y0)이 epoch 마다 바뀌므로 **epoch 을 섞으면 조용히 틀린다.**
다만 x·y 자체는 벽 기준 절대 위치라 **모든 epoch 이 같은 프레임을 공유한다** —
그래서 전 세션을 한 그림에 그릴 수 있고, 출발점 산포가 그대로 보인다.

**부호 규약** — 라이다 d_lat 과 마커 d_lateral 은 **부호가 반대**다 (방 프레임 sB vs
마커 횡부호, 2026-08-11 n=43 으로 확정). 마커와 겹쳐 그릴 때 `--flip` (기본 ON) 이
라이다 쪽을 뒤집는다. 끄면 원시 부호 그대로다.

라벨은 영어다 — 진단용 도구는 CJK 폰트 없는 환경에서도 떠야 한다 (보고용 한글 그림은
`plot_eval3way_ko.py` 가 따로 있다. `rl_run_guide.md` §5 의 진단/보고 구분).

사용:
    ~/torch_env/bin/python3 tools/plot_lidar_room.py \
        --lidar results/payload_rl/lidar_room/lidar_room_20260811_155522_eval3way_b_0811.csv \
        --events ~/chamdog_ws/results/payload_rl_stationary/20260811/log/sac_20260811_155605.csv \
        --marker ~/chamdog_ws/results/payload_rl_stationary/20260811/log/marker_frames_20260811_155605.csv
"""
import argparse
import bisect
import csv
import json
import math
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAN = float("nan")
# 조건 색은 모니터·plot_eval3way 계열과 같은 순서를 쓴다 (두 화면을 번갈아 본다)
COND_COLOR = {"A": "#d62728", "B": "#1f77b4", "C": "#2ca02c", "?": "#888888"}
COND_NAME = {"A": "A (no corr.)", "B": "B (GP fixed)", "C": "C (SAC)", "?": "unassigned"}


def read_csv_nul(path):
    """NUL 을 걸러 읽는다 — 노드가 쓰는 중에 죽으면 마지막 블록에 NUL 이 남는다."""
    txt = open(path, errors="replace").read().replace("\x00", "")
    return list(csv.DictReader(txt.splitlines()))


def fnum(row, key):
    try:
        return float(row[key])
    except (KeyError, ValueError, TypeError):
        return NAN


def load_trials_from_events(path):
    """sac 이벤트 로그에서 (t_start, cond, trial, warmup) 목록. 조건 귀속의 권위다.

    라이다 CSV 의 `fsm_label` 로도 대충 되지만, 그 라벨은 0.5s 스로틀된
    `/payload_rl/marker_state` 산물이라 경계가 뭉개진다. 이벤트 로그는 FSM 이 직접 쓴다.
    """
    import datetime
    out = []
    for line in open(path, errors="replace").read().replace("\x00", "").splitlines():
        p = line.split(",")
        if len(p) < 3 or p[1] != "SS_TRIAL_START":
            continue
        try:
            t = datetime.datetime.fromisoformat(p[0]).timestamp()
        except ValueError:
            continue
        note = p[-1]
        m_c = re.search(r"cond=(\S+)", note)
        m_t = re.search(r"trial=(\d+)", note)
        m_w = re.search(r"warmup=(\d)", note)
        out.append({
            "t": t,
            "cond": (m_c.group(1) if m_c and m_c.group(1) != "-" else "?"),
            "trial": int(m_t.group(1)) if m_t else -1,
            "warmup": (m_w.group(1) == "1") if m_w else False,
        })
    out.sort(key=lambda d: d["t"])
    return out


def assign_cond(t, trials, tstarts):
    """시각 t 를 직전에 시작한 trial 에 귀속시킨다."""
    if not trials:
        return "?", -1, False
    i = bisect.bisect_right(tstarts, t) - 1
    if i < 0:
        return "?", -1, False
    tr = trials[i]
    return tr["cond"], tr["trial"], tr["warmup"]


def marker_forward_dlat(path):
    """marker_frames 에서 trial(episode_id) 별 forward 구간의 평균 |d_lat| (m).

    `used_in_average=1` 만 센다 — `compute_forward_metrics` 가 `_collecting` 만 끄고
    `_current_phase` 는 "forward" 로 남기므로, phase 만 보면 전진 종료 후 복귀 중
    프레임까지 섞인다 (2026-08-11 확인).

    **부호 있는 평균**을 쓴다. mean|d_lat| 은 참값이 0 근처일 때 잡음이 정류돼
    (rectification) 값이 부풀고, 잡음이 큰 계측계가 조직적으로 커 보인다 —
    실제로 2026-08-11 에 mean|.| 로 비교하니 절편 +7.05cm 가 나왔다. 부호 있는 평균은
    잡음이 상쇄되므로 두 계측계 대조에는 이쪽이 맞다.
    """
    per = defaultdict(list)
    for r in read_csv_nul(path):
        if r.get("phase") != "forward" or r.get("used_in_average") != "1":
            continue
        v = fnum(r, "d_lateral_raw")
        if v == v:
            per[r["episode_id"]].append(v)
    return {k: float(np.mean(v)) for k, v in per.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lidar", required=True, help="lidar_room_*.csv")
    ap.add_argument("--json", default="", help="사이드카 (기본: --lidar 의 .json)")
    ap.add_argument("--events", default="", help="sac_*.csv — 조건 귀속용 (없으면 조건 미표시)")
    ap.add_argument("--marker", default="", help="marker_frames_*.csv — 마커 대조 패널")
    ap.add_argument("--out", default="", help="PNG 경로 (기본: --lidar 옆)")
    ap.add_argument("--flip", action="store_true", default=True,
                    help="마커 대조 시 라이다 d_lat 부호를 뒤집는다 (기본 ON)")
    ap.add_argument("--no-flip", dest="flip", action="store_false")
    ap.add_argument("--full-room", action="store_true", default=False,
                    help="벽1 까지 다 보이게 그린다 (기본은 궤적 영역으로 자름)")
    ap.add_argument("--skip-warmup", action="store_true", default=True,
                    help="warm-up trial 을 궤적에서 제외 (기본 ON)")
    ap.add_argument("--no-skip-warmup", dest="skip_warmup", action="store_false")
    a = ap.parse_args()

    lid_path = os.path.expanduser(a.lidar)
    js_path = os.path.expanduser(a.json) if a.json else lid_path.replace(".csv", ".json")
    rows = read_csv_nul(lid_path)
    if not rows:
        raise SystemExit(f"라이다 CSV 가 비었다: {lid_path}")

    meta = json.load(open(js_path)) if os.path.isfile(js_path) else {}
    refs = meta.get("references") or ([meta["reference"]] if meta.get("reference") else [])
    ortho = [r["ortho_deg"] for r in refs if "ortho_deg" in r]
    args_meta = meta.get("args", {})

    trials = load_trials_from_events(os.path.expanduser(a.events)) if a.events else []
    tstarts = [t["t"] for t in trials]

    # ── epoch 별로 모은다. epoch = 기준 세대 = (--ref-each-trial 이면) trial 하나 ──
    segs = defaultdict(lambda: {"t": [], "x": [], "y": [], "d": [], "state": []})
    n_valid = 0
    for r in rows:
        if r.get("valid") != "1":
            continue
        n_valid += 1
        ep = r.get("ref_epoch", "0")
        s = segs[ep]
        s["t"].append(fnum(r, "t_ros"))
        s["x"].append(fnum(r, "x"))
        s["y"].append(fnum(r, "y"))
        s["d"].append(fnum(r, "d_lat"))
        s["state"].append(r.get("fsm_state", ""))

    for ep, s in segs.items():
        for k in ("t", "x", "y", "d"):
            s[k] = np.asarray(s[k], float)
        s["state"] = np.asarray(s["state"], object)
        t0 = s["t"][0] if len(s["t"]) else NAN
        s["cond"], s["trial"], s["warmup"] = assign_cond(t0, trials, tstarts)

    print(f"[입력] {os.path.basename(lid_path)}  {len(rows)}행 중 valid {n_valid} "
          f"({100 * n_valid / len(rows):.1f}%)")
    print(f"[기준] epoch {len(refs)}개"
          + (f"  ortho {min(ortho):.2f}~{max(ortho):.2f}°" if ortho else "")
          + f"  fit={args_meta.get('azs')} pick={args_meta.get('pick')}")
    if not trials:
        print("[주의] --events 없음 → 조건 색 없이 그린다")

    use = {ep: s for ep, s in segs.items()
           if len(s["x"]) and not (a.skip_warmup and s["warmup"])}
    print(f"[궤적] epoch {len(use)}개 사용 (warm-up 제외 {len(segs) - len(use)}개)")

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.28, wspace=0.24)

    # ── 패널 1: 방 top-down (벽 + 궤적) ──────────────────────────────────
    ax = fig.add_subplot(gs[0, :])
    for ep, s in sorted(use.items(), key=lambda kv: int(kv[0])):
        c = COND_COLOR.get(s["cond"], COND_COLOR["?"])
        fwd = s["state"] == "SS_FORWARD"
        if fwd.any():
            ax.plot(s["x"][fwd], s["y"][fwd], "-", color=c, lw=1.1, alpha=0.75)
            ax.plot(s["x"][fwd][0], s["y"][fwd][0], "o", color=c, ms=4, alpha=0.9)
    ally = np.concatenate([s["y"] for s in use.values()]) if use else np.array([0.0])
    xmax = max(4.6, max((s["x"].max() for s in use.values()), default=4.6) * 1.05)
    # 벽0 = x=0 (로봇 정면), 벽1 = y=0 (로봇 왼쪽). 실측으로 확인한 관례.
    # 벽1 은 보통 2.8m 쯤 떨어져 있어 다 그리면 횡방향 세부가 눌린다 (aspect equal).
    # 기본은 궤적 영역으로 자르고 벽1 은 거리를 글자로 알려준다. --full-room 이면 다 그린다.
    ax.axvline(0.0, color="k", lw=3.5)
    if a.full_room:
        ymax = float(ally.max()) * 1.12
        ax.axhline(0.0, color="k", lw=3.5)
        ax.text(xmax * 0.60, 0.06, "wall[1] (robot left)", fontsize=9)
        ax.set_ylim(-0.15, ymax)
    else:
        pad = max(0.25, (float(ally.max()) - float(ally.min())) * 0.35)
        ax.set_ylim(float(ally.min()) - pad, float(ally.max()) + pad)
        ymax = float(ally.max()) + pad
        ax.annotate(f"wall[1] (robot left) at y=0 — {float(np.median(ally)):.2f} m below "
                    f"(off-panel; --full-room to show)",
                    xy=(0.5, 0.02), xycoords="axes fraction", ha="center",
                    fontsize=8, color="#555")
    ax.text(0.06, ymax, "wall[0] (robot front)", fontsize=9, rotation=90, va="top")
    ax.set_xlim(-0.15, xmax)
    ax.invert_xaxis()          # 전진 방향(x 감소)을 오른쪽→왼쪽 대신 왼쪽→오른쪽으로
    ax.set_xlabel("x = distance to wall[0]  [m]   (forward walk: x decreases)")
    ax.set_ylabel("y = distance to wall[1]  [m]   (lateral)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    seen = []
    for k in ("A", "B", "C", "?"):
        if any(s["cond"] == k for s in use.values()):
            seen.append(plt.Line2D([], [], color=COND_COLOR[k], lw=2, label=COND_NAME[k]))
    if seen:
        ax.legend(handles=seen, loc="upper right", fontsize=9)
    ax.set_title("Room top-down — walls fixed, robot trajectory per trial "
                 "(dot = trial start; all epochs share this wall-referenced frame)")

    # ── 패널 2: 전진 진행 대비 d_lat ────────────────────────────────────
    ax2 = fig.add_subplot(gs[1, 0])
    for ep, s in use.items():
        fwd = s["state"] == "SS_FORWARD"
        if not fwd.any():
            continue
        x, d = s["x"][fwd], s["d"][fwd]
        ax2.plot(x[0] - x, d * 100.0, "-", color=COND_COLOR.get(s["cond"], "#888"),
                 lw=1.0, alpha=0.7)
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set_xlabel("forward progress  [m]")
    ax2.set_ylabel("lidar d_lat  [cm]   (raw sign)")
    ax2.grid(alpha=0.25)
    ax2.set_title("Lateral deviation vs forward progress")

    # ── 패널 3: 조건별 |d_lat| 또는 마커 대조 ───────────────────────────
    ax3 = fig.add_subplot(gs[1, 1])
    per_trial = {}
    for ep, s in use.items():
        fwd = s["state"] == "SS_FORWARD"
        if not fwd.any():
            continue
        per_trial[ep] = {"cond": s["cond"], "trial": s["trial"],
                         "lid_abs": float(np.mean(np.abs(s["d"][fwd]))),
                         "lid": float(np.mean(s["d"][fwd]))}   # 부호 있는 평균 = 대조용

    mk = marker_forward_dlat(os.path.expanduser(a.marker)) if a.marker else {}
    paired = []
    if mk:
        for ep, v in per_trial.items():
            key = str(v["trial"])
            if key in mk:
                lid = v["lid"] * (-1.0 if a.flip else 1.0)
                paired.append((mk[key] * 100.0, lid * 100.0, v["cond"]))
    if len(paired) >= 3:
        M = np.array([p[0] for p in paired])
        L = np.array([p[1] for p in paired])
        for m, l, c in paired:
            ax3.plot(m, l, "o", color=COND_COLOR.get(c, "#888"), ms=5, alpha=0.85)
        lim = max(np.abs(M).max(), np.abs(L).max()) * 1.15
        ax3.plot([-lim, lim], [-lim, lim], "k--", lw=1, label="1:1")
        ax3.axhline(0, color="k", lw=0.6); ax3.axvline(0, color="k", lw=0.6)
        sl, ic = np.polyfit(M, L, 1)
        rr = np.corrcoef(M, L)[0, 1]
        xs = np.linspace(-lim, lim, 10)
        ax3.plot(xs, sl * xs + ic, "-", color="#666", lw=1.4,
                 label=f"fit: {sl:+.3f}x{ic:+.2f}  r={rr:+.3f}")
        ax3.set_xlabel("marker signed mean d_lat  [cm]")
        ax3.set_ylabel("lidar signed mean d_lat  [cm]"
                       + ("  (sign flipped)" if a.flip else "  (raw sign)"))
        ax3.set_title(f"Lidar vs marker, n={len(paired)}  — signed means "
                      f"(|.| would inflate via noise rectification)")
        ax3.legend(fontsize=8)
        ax3.grid(alpha=0.25)
        print(f"[대조] n={len(paired)}  기울기 {sl:+.3f}  절편 {ic:+.2f}cm  r={rr:+.4f}")
        print(f"       평균차 {np.mean(L - M):+.2f}cm  차이sd {np.std(L - M, ddof=1):.2f}cm")
    else:
        order = [k for k in ("A", "B", "C", "?")
                 if any(v["cond"] == k for v in per_trial.values())]
        for i, k in enumerate(order):
            v = [d["lid_abs"] * 100.0 for d in per_trial.values() if d["cond"] == k]
            ax3.plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, "o",
                     color=COND_COLOR[k], ms=5, alpha=0.85)
            if v:
                ax3.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, "k-", lw=2)
                print(f"[조건 {k}] n={len(v):>3}  라이다 평균 |d_lat| "
                      f"{np.mean(v):.2f}cm  sd {np.std(v, ddof=1) if len(v) > 1 else NAN:.2f}")
        ax3.set_xticks(range(len(order)))
        ax3.set_xticklabels([COND_NAME[k] for k in order], fontsize=9)
        ax3.set_ylabel("lidar mean |d_lat| per trial  [cm]")
        ax3.set_title("Per-condition spread (lidar)")
        ax3.grid(alpha=0.25, axis="y")
        if a.marker:
            print("[주의] 마커 짝이 3개 미만 — 대조 패널 대신 조건별 산포를 그렸다")

    ttl = os.path.basename(lid_path).replace(".csv", "")
    fig.suptitle(f"lidar room — {ttl}", fontsize=12)
    out = os.path.expanduser(a.out) if a.out else lid_path.replace(".csv", "_room.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[저장] {out}")


if __name__ == "__main__":
    main()
