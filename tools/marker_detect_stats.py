#!/usr/bin/env python3
"""마커 검출률을 `marker_frames_*.csv` 에서 산출하고 **게이트 통과 여부**로 판정한다.

07-31 에 검출 실패 원인이 흰 여백(quiet zone) 0.17셀로 규명됐고(AprilTag 요구 ≥1셀,
태그 50cm÷8셀 = 6.25cm/셀), 2026-08-03 에 물리 수정(흰 여백 확대)이 완료됐다.
이 도구는 그 수정이 **충분한지**를 판정한다.

**판정 기준은 "좋아졌나" 가 아니라 데이터를 버리는 게이트를 넘느냐다.**
검출률이 40%든 60%든 그 자체로는 의미가 없다 — 아래 두 게이트를 못 넘으면 trial 이
폐기되고, 넘으면 폐기되지 않는다.

  ss_min_frames_forward = 20      전진 구간에서 이만큼 못 모으면 **trial 폐기**
  ss_ref_refresh_min_frames = 5   기준선 수집에서 못 모으면 **trial 폐기**

참고 산식 (기본 파라미터 기준): 전진 4.0→1.5m = 2.5m ÷ 0.3m/s ≈ 8.3s, marker_frames
실측 5.9행/s → 약 49회 시도. 20/49 ≈ **41%** 가 전진 게이트의 최소 검출률이다.
기준선은 4.0s × 5.9 ≈ 24회 중 5 → **21%**. 06-12 실측 22~36% 는 전자를 못 넘는다.

**미검출 행은 거리가 빈칸이다** (`marker_tracker.note_missed_detection` 이 전부 NaN).
거리별 층화를 하려면 검출된 이웃에서 보간해야 한다 — 로봇이 일정 속도로 움직이므로
선형 보간이 타당하지만, 공백이 길면 신뢰할 수 없어 `--max-interp` 를 넘으면 미분류로 뺀다.

사용:
    python3 tools/marker_detect_stats.py fixed=marker_frames_new.csv
    # 대조 비교 (흰 여백을 어두운 종이로 덮은 런과 짝지어):
    python3 tools/marker_detect_stats.py fixed=new.csv control=masked.csv

라벨 없이 경로만 줘도 된다 (파일 이름이 라벨이 된다).
"""
import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from join_marker_lidar import fnum, read_csv, trial_ranges     # noqa: E402

NAN = float("nan")
TRUE = ("1", "True", "true")


def is_det(r):
    return r.get("marker_detected") in TRUE


def interp_dist(rows, max_gap):
    """미검출 행의 마커까지 거리를 검출된 이웃에서 선형 보간한다.

    Returns: 행과 같은 길이의 거리 리스트 (보간 불가면 nan).
    """
    known = [(fnum(r["timestamp"]), fnum(r["distance_to_marker"]))
             for r in rows if is_det(r) and not math.isnan(fnum(r.get("distance_to_marker")))]
    known.sort()
    out = []
    for r in rows:
        t = fnum(r["timestamp"])
        d = fnum(r.get("distance_to_marker"))
        if not math.isnan(d):
            out.append(d)
            continue
        # t 를 사이에 두는 검출 프레임 두 개를 찾는다
        lo = hi = None
        for kt, kd in known:
            if kt <= t:
                lo = (kt, kd)
            elif hi is None:
                hi = (kt, kd)
                break
        if lo and hi and (hi[0] - lo[0]) <= max_gap:
            w = (t - lo[0]) / (hi[0] - lo[0]) if hi[0] > lo[0] else 0.0
            out.append(lo[1] + w * (hi[1] - lo[1]))
        else:
            out.append(NAN)
    return out


def rate(rows):
    n = len(rows)
    d = sum(1 for r in rows if is_det(r))
    return n, d, (d / n if n else NAN)


def pct(x):
    return "  n/a" if math.isnan(x) else f"{x * 100:5.1f}%"


def analyze(path, label, a):
    rows = read_csv(path)
    if not rows:
        print(f"[{label}] 빈 파일: {path}")
        return None
    need = ("timestamp", "episode_id", "phase", "marker_detected")
    miss = [c for c in need if c not in rows[0]]
    if miss:
        print(f"[{label}] 컬럼 없음 {miss}: {path}")
        return None
    rows.sort(key=lambda r: fnum(r["timestamp"]))

    n, d, r_all = rate(rows)
    print(f"\n{'=' * 68}\n[{label}]  {os.path.basename(path)}")
    print(f"  전체 {n}행, 검출 {d}, 검출률 {pct(r_all)}")

    # ── phase 별 ──
    print("\n  phase 별")
    phases = {}
    for r in rows:
        phases.setdefault(r.get("phase", "?"), []).append(r)
    for ph, rs in sorted(phases.items(), key=lambda kv: -len(kv[1])):
        pn, pd, pr = rate(rs)
        print(f"    {ph:<10} {pn:5d}행  검출 {pd:5d}  {pct(pr)}")

    # ── trial 별 + 게이트 판정 ──
    # 번호로 묶지 않고 시간순 연속 구간으로 자른다 (join_marker_lidar 와 같은 이유 —
    # 카운터가 리셋되면 group-by 가 서로 다른 trial 을 조용히 합친다).
    fwd = trial_ranges(rows, {"forward"}, a.max_gap)
    print(f"\n  전진 구간 {len(fwd)}개 — 게이트 ss_min_frames_forward={a.min_forward}")
    print(f"  {'seq':>3} {'uid':>4} {'dur':>6} {'시도':>5} {'검출':>5} {'검출률':>7}  판정")
    n_pass = 0
    for t in fwd:
        tn, td, tr = rate(t["rows"])
        ok = td >= a.min_forward
        n_pass += ok
        print(f"  {t['seq']:>3} {t['uid']:>4} {t['t1'] - t['t0']:6.1f} "
              f"{tn:>5} {td:>5} {pct(tr):>7}  "
              + ("통과" if ok else f"**폐기** ({td} < {a.min_forward})"))
    gate_rate = n_pass / len(fwd) if fwd else NAN
    print(f"  → 전진 게이트 통과 {n_pass}/{len(fwd)} ({pct(gate_rate)})")

    # ── 기준선(init) 게이트 ──
    ini = trial_ranges(rows, {"init"}, a.max_gap)
    if ini:
        n_ok = sum(1 for t in ini if rate(t["rows"])[1] >= a.min_ref)
        print(f"  → 기준선 게이트(≥{a.min_ref}) 통과 {n_ok}/{len(ini)} "
              f"({pct(n_ok / len(ini))})")

    # ── 거리별 ──
    dist = interp_dist(rows, a.max_interp)
    bins = {}
    unk = 0
    for r, dd in zip(rows, dist):
        if math.isnan(dd):
            unk += 1
            continue
        k = int(dd / a.bin_m) * a.bin_m
        bins.setdefault(k, []).append(r)
    print(f"\n  거리별 (미검출 행은 이웃에서 보간, 공백 >{a.max_interp}s 는 제외 {unk}행)")
    for k in sorted(bins):
        bn, bd, br = rate(bins[k])
        bar = "#" * int((br if not math.isnan(br) else 0) * 40)
        print(f"    {k:4.1f}~{k + a.bin_m:4.1f}m  {bn:5d}행  {pct(br)}  {bar}")

    return {"label": label, "n": n, "det": d, "rate": r_all,
            "fwd_pass": n_pass, "fwd_total": len(fwd),
            "fwd_rates": [rate(t["rows"])[2] for t in fwd]}


def main():
    ap = argparse.ArgumentParser(
        description="marker_frames 에서 검출률을 내고 게이트 통과로 판정한다.")
    ap.add_argument("inputs", nargs="+",
                    help="marker_frames CSV. 'label=path' 로 이름을 붙일 수 있다")
    ap.add_argument("--min-forward", type=int, default=20,
                    help="ss_min_frames_forward — 전진 구간 최소 검출 프레임")
    ap.add_argument("--min-ref", type=int, default=5,
                    help="ss_ref_refresh_min_frames — 기준선 최소 프레임")
    ap.add_argument("--bin-m", type=float, default=0.5, help="거리 구간 폭(m)")
    ap.add_argument("--max-interp", type=float, default=2.0,
                    help="미검출 행 거리 보간을 포기할 공백(s)")
    ap.add_argument("--max-gap", type=float, default=5.0,
                    help="이만큼 끊기면 다른 trial 로 자른다(초)")
    a = ap.parse_args()

    out = []
    for tok in a.inputs:
        label, _, path = tok.rpartition("=")
        if not path:
            path = tok
        if not label:
            label = os.path.basename(path).replace("marker_frames_", "").replace(".csv", "")
        r = analyze(path, label, a)
        if r:
            out.append(r)

    if len(out) >= 2:
        print(f"\n{'=' * 68}\n대조 비교")
        print(f"  {'라벨':<14} {'검출률':>8} {'전진게이트':>12}")
        for r in out:
            print(f"  {r['label']:<14} {pct(r['rate']):>8} "
                  f"{r['fwd_pass']:>5}/{r['fwd_total']:<5}")
        base, *rest = out
        for r in rest:
            if not (math.isnan(base["rate"]) or math.isnan(r["rate"])):
                d = (r["rate"] - base["rate"]) * 100
                print(f"  {r['label']} − {base['label']} = {d:+.1f}%p")
        print("  (같은 자리·같은 조명에서 짝지어 돌린 경우에만 인과로 읽을 것. "
              "다른 세션끼리 비교하면 거리·조명이 교락된다.)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
