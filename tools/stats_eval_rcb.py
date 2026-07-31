#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RCB 3-way 평가 분석 — 프로토콜 §9 의 사전확정 분석 계획을 그대로 실행한다.

설계: `results/payload_rl/docs/payload_rl_eval_protocol_20260728.md`
scipy 를 쓰지 않는다 (numpy 2.x 와 ABI 충돌). 검정은 순열/전수열거로 낸다.
`tools/stats_eval3way.py` 의 Welch t / 정확 순열 / CI / Cohen d 를 재사용한다.

실행 순서대로 내는 것:
  0. 세션 무결성 — 성공/폐기 집계, 중단·재개·리셋 횟수
  1. 조건별 지표 요약 (평균|d| 외에 치우침·잔차sd·드리프트·종점·최대)
  2. 주 분석 — 블록 대응: Friedman(순열) + 쌍별 Wilcoxon signed-rank(전수열거), Bonferroni
  3. 보조 분석 — Welch t + 정확 순열 + Cohen d + 95% CI (06-12 비교용)
  4. 설계 타당성 (§9-7) — 직전 조건(이월) / 전환 크기 상관 / 블록 내 위치 효과
  5. 기준선 출처 층화 (§9-8) — ref_refreshed 별 분포
  6. 추세 — 블록 인덱스 상관

사용:
    # RCB 세션 (condition/block_idx 컬럼이 있는 단일 파일)
    python3 tools/stats_eval_rcb.py --stats <training_stats.csv>

    # 06-12 형식 (조건별 파일 3개, 블록 없음 → 블록 검정은 건너뛴다)
    python3 tools/stats_eval_rcb.py \
        --stats A=results/.../training_stats_20260612_205918.csv \
                B=..._211148.csv C=..._211751.csv \
        --frames A=results/.../marker_frames_20260612_205918.csv ...

`--frames` 를 주면 확장 지표(치우침·드리프트·종점)를 프레임 CSV 에서 계산해 붙인다.
06-12 처럼 stats CSV 에 확장 컬럼이 없는 데이터를 같은 지표로 보려면 필요하다.
**주의**: 06-12 의 `episode_id` 는 세션 재시작으로 겹쳐서 시각순 위치 조인만 가능하다
(그래서 RCB 에서는 `trial_uid` 를 도입했다). 조인이 어긋난 trial 수를 경고로 알린다.

matplotlib 은 쓰지 않는다. 그림은 tools/plot_topdown.py 담당.
"""
import argparse
import csv
import math
import os
import sys
from itertools import combinations

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from dlat_metrics import trial_metrics  # noqa: E402
from stats_eval3way import (  # noqa: E402
    cohen_d, perm_pvalue, t_crit_975, welch)

CONDS = ("A", "B", "C")
# (컬럼, 라벨, 배율, 부호 있음) — 배율은 표시 단위 변환 (m→cm)
METRICS = [
    ("d_lat_mean", "평균|d| (cm)", 100.0, False),
    ("d_lat_rms", "RMS (cm)", 100.0, False),
    ("d_lat_max_abs", "최대|d| (cm)", 100.0, False),
    ("d_lat_bias", "치우침 (cm)", 100.0, True),
    ("d_lat_resid_sd", "잔차sd (cm)", 100.0, False),
    ("drift_cm_per_m", "드리프트 (cm/m)", 1.0, True),
    ("d_lat_end", "종점편차 (cm)", 100.0, True),
]
PRIMARY = "d_lat_mean"      # 주 지표 (06-12 와 비교 가능하도록 고정)
ALPHA_PAIR = 0.05 / 3.0     # Bonferroni (3쌍)


# ══════════════════════════════════════════════════════════
# 검정 (scipy 없이)
# ══════════════════════════════════════════════════════════

def friedman_stat(mat):
    """mat: (n_block, k) → Friedman 통계량 (동순위 평균순위 처리)."""
    ranks = np.apply_along_axis(_rankdata, 1, mat)
    n, k = mat.shape
    rbar = ranks.mean(axis=0)
    return 12.0 * n / (k * (k + 1)) * float(np.sum((rbar - (k + 1) / 2.0) ** 2))


def _rankdata(v):
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v), dtype=float)
    r[order] = np.arange(1, len(v) + 1, dtype=float)
    # 동순위 평균
    uniq, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    for i, c in enumerate(cnt):
        if c > 1:
            m = inv == i
            r[m] = r[m].mean()
    return r


def friedman_perm_p(mat, trials=20000, seed=0):
    """블록 안에서 값을 무작위로 섞어 얻는 순열 p (chi2 근사 대신)."""
    rng = np.random.default_rng(seed)
    obs = friedman_stat(mat)
    hit = 0
    for _ in range(trials):
        sh = np.array([rng.permutation(row) for row in mat])
        if friedman_stat(sh) >= obs - 1e-12:
            hit += 1
    return obs, (hit + 1) / (trials + 1)


def wilcoxon_signed_rank(x, y, max_exact=20):
    """대응 표본 Wilcoxon. n<=max_exact 면 부호 전수열거로 정확 p.

    Returns (W, p, n_used). 0 차이는 제외한다(Pratt 아님, Wilcoxon 원안).
    """
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[np.isfinite(d)]
    d = d[d != 0.0]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan"), 0
    r = _rankdata(np.abs(d))
    w_plus = float(np.sum(r[d > 0]))
    w_minus = float(np.sum(r[d < 0]))
    w = min(w_plus, w_minus)
    if n <= max_exact:
        # 모든 부호 조합 (2^n) 열거
        total = 0
        hit = 0
        for bits in range(1 << n):
            mask = np.array([(bits >> i) & 1 for i in range(n)], dtype=bool)
            wp = float(np.sum(r[mask]))
            wm = float(np.sum(r[~mask]))
            if min(wp, wm) <= w + 1e-12:
                hit += 1
            total += 1
        return w, hit / total, n
    rng = np.random.default_rng(0)
    hit = trials = 20000
    hit = 0
    for _ in range(trials):
        mask = rng.random(n) < 0.5
        if min(float(np.sum(r[mask])), float(np.sum(r[~mask]))) <= w + 1e-12:
            hit += 1
    return w, (hit + 1) / (trials + 1), n


def kruskal_perm(groups, trials=20000, seed=0):
    """Kruskal-Wallis H + 순열 p. groups: list of 1-D arrays."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g) > 0]
    if len(groups) < 2:
        return float("nan"), float("nan")
    allv = np.concatenate(groups)
    sizes = [len(g) for g in groups]
    N = len(allv)

    def _H(v):
        r = _rankdata(v)
        pos = 0
        s = 0.0
        for m in sizes:
            rs = r[pos:pos + m].sum()
            s += rs * rs / m
            pos += m
        return 12.0 / (N * (N + 1)) * s - 3.0 * (N + 1)

    obs = _H(allv)
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(trials):
        if _H(rng.permutation(allv)) >= obs - 1e-12:
            hit += 1
    return obs, (hit + 1) / (trials + 1)


def spearman_perm(x, y, trials=20000, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4:
        return float("nan"), float("nan"), len(x)
    rx, ry = _rankdata(x), _rankdata(y)
    obs = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    hit = 0
    for _ in range(trials):
        if abs(float(np.corrcoef(rx, rng.permutation(ry))[0, 1])) >= abs(obs) - 1e-12:
            hit += 1
    return obs, (hit + 1) / (trials + 1), len(x)


def wilson_ci(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - half), min(1.0, c + half)


# ══════════════════════════════════════════════════════════
# 데이터 로드
# ══════════════════════════════════════════════════════════

def _f(row, key):
    try:
        v = float(row[key])
        return v if math.isfinite(v) else float("nan")
    except (KeyError, ValueError, TypeError):
        return float("nan")


def load_stats(spec):
    """spec: "path" 또는 "COND=path". → rows(list of dict, 파일 순서 유지)."""
    if "=" in spec and not os.path.exists(spec):
        label, path = spec.split("=", 1)
    else:
        label, path = None, spec
    rows = []
    with open(path) as f:
        for i, r in enumerate(csv.DictReader(f)):
            cond = (r.get("condition") or "").strip().upper() or (label or "")
            rows.append({
                "src": os.path.basename(path),
                "order": i,
                "condition": cond,
                "block_idx": int(_f(r, "block_idx")) if math.isfinite(_f(r, "block_idx")) else -1,
                "warmup": int(_f(r, "warmup")) if math.isfinite(_f(r, "warmup")) else 0,
                "reason": (r.get("reason") or "").strip(),
                "trial_uid": int(_f(r, "trial_uid")) if math.isfinite(_f(r, "trial_uid")) else -1,
                "offset_y": _f(r, "offset_y"),
                "mass": _f(r, "mass"),
                "roll_deg": _f(r, "roll_deg"),
                "ref_refreshed": _f(r, "ref_refreshed"),
                "ref_n_frames": _f(r, "ref_n_frames"),
                "d_lat_mean": _f(r, "d_lat_mean"),
                "d_lat_rms": _f(r, "d_lat_rms") if "d_lat_rms" in r else _f(r, "d_lat_max"),
                "d_lat_max_abs": _f(r, "d_lat_max_abs"),
                "d_lat_bias": _f(r, "d_lat_bias"),
                "d_lat_resid_sd": _f(r, "d_lat_resid_sd"),
                "drift_cm_per_m": _f(r, "drift_cm_per_m"),
                "d_lat_end": _f(r, "d_lat_end"),
                "span_m": _f(r, "span_m"),
            })
    return label, rows


def attach_frame_metrics(rows, frames_csv, label):
    """확장 지표가 없는 데이터(06-12)에 프레임 CSV 계산값을 위치 조인으로 붙인다."""
    tm = trial_metrics(frames_csv)
    succ = [r for r in rows if r["reason"] == "success"]
    n = min(len(succ), len(tm))
    mismatched = 0
    for i in range(n):
        m = tm[i][1]
        r = succ[i]
        if abs(r["d_lat_mean"] - m["mean_abs"]) > 0.0005:
            mismatched += 1
            continue                      # 조인이 어긋난 trial 은 붙이지 않는다
        r["d_lat_max_abs"] = m["max_abs"]
        r["d_lat_bias"] = m["bias"]
        r["d_lat_resid_sd"] = m["resid_sd"]
        r["drift_cm_per_m"] = m["drift_cm_per_m"]
        r["d_lat_end"] = m["d_lat_end"]
        r["span_m"] = m["span_m"]
    if mismatched or len(succ) != len(tm):
        print(f"  [경고] {label or os.path.basename(frames_csv)}: "
              f"stats success {len(succ)}행 vs 프레임 trial {len(tm)}개, "
              f"조인 불일치 {mismatched}건 → 그 trial 은 확장 지표 없음(NaN). "
              f"06-12 episode_id 충돌 때문이다.")
    return rows


# ══════════════════════════════════════════════════════════
# 리포트
# ══════════════════════════════════════════════════════════

def sec(title):
    print(f"\n{'═' * 72}\n{title}\n{'═' * 72}")


def report_integrity(rows):
    sec("0. 세션 무결성")
    n_all = len(rows)
    warm = [r for r in rows if r["warmup"]]
    body = [r for r in rows if not r["warmup"]]
    print(f"전체 {n_all}행 (warm-up {len(warm)} 제외 → 분석 대상 {len(body)})")

    kinds = {}
    for r in body:
        kinds[r["reason"]] = kinds.get(r["reason"], 0) + 1
    print("\nreason 별 건수:")
    for k in sorted(kinds, key=lambda x: -kinds[x]):
        print(f"  {k:<28} {kinds[k]}")

    interrupts = sum(v for k, v in kinds.items() if k.startswith("user_abort"))
    discards = sum(v for k, v in kinds.items() if k.startswith("user_discard"))
    if interrupts:
        print(f"\n  [주의] 세션 중단 {interrupts}건 — 재개 시 스케줄 위치가 유지됐는지"
              f" 이벤트 로그의 SS_SESSION_RESUME/RESET 을 확인할 것")
    if discards:
        print(f"  수동 폐기 {discards}건 (스케줄 미소비, 같은 조건 재시행)")

    print("\n조건별 성공률 (실패도 조건의 결과로 집계 — 프로토콜 §8):")
    for c in CONDS:
        g = [r for r in body if r["condition"] == c]
        if not g:
            continue
        # 계측 실패(폐기)는 분모에서 빼고, 조건 실패(d_lat 한계 초과)는 분모에 남긴다
        measured = [r for r in g if not r["reason"].startswith(
            ("marker_lost_skip", "user_discard", "user_abort"))]
        ok = [r for r in measured if r["reason"] == "success"]
        lo, hi = wilson_ci(len(ok), len(measured))
        print(f"  {c}: {len(ok)}/{len(measured)} = "
              f"{100.0 * len(ok) / max(1, len(measured)):5.1f}%  "
              f"95% CI [{lo * 100:.0f}, {hi * 100:.0f}]%   (기록 {len(g)}행)")
    return body


def report_summary(body):
    sec("1. 조건별 지표 요약 (success 만)")
    print("평균|d| 하나로는 치우침과 흔들림이 구분되지 않는다. 부호 있는 지표를 함께 본다.\n")
    succ = [r for r in body if r["reason"] == "success"]
    hdr = f"{'지표':<16}" + "".join(f"{c:>22}" for c in CONDS)
    print(hdr)
    print("-" * len(hdr))
    for key, label, scale, _signed in METRICS:
        line = f"{label:<16}"
        for c in CONDS:
            v = np.array([r[key] for r in succ if r["condition"] == c], dtype=float)
            v = v[np.isfinite(v)] * scale
            if len(v) == 0:
                line += f"{'—':>22}"
            else:
                line += f"{v.mean():>+11.2f} ± {v.std(ddof=1) if len(v) > 1 else 0:5.2f} (n{len(v):2d})"
        print(line)
    print("\n치우침·드리프트·종점은 부호가 방향이다 — A 와 B 가 반대 방향이면 과보정/미보정을 뜻한다.")
    return succ


def blocks_matrix(succ, key):
    """블록마다 3조건이 모두 있는 것만 골라 (n_block, 3) 행렬로."""
    per = {}
    for r in succ:
        b = r["block_idx"]
        if b < 0:
            continue
        v = r[key]
        if not math.isfinite(v):
            continue
        per.setdefault(b, {})[r["condition"]] = v
    blocks = sorted(b for b, d in per.items() if all(c in d for c in CONDS))
    if not blocks:
        return None, []
    mat = np.array([[per[b][c] for c in CONDS] for b in blocks], dtype=float)
    return mat, blocks


def report_primary(succ):
    sec("2. 주 분석 — 블록 대응 (Friedman + Wilcoxon signed-rank)")
    mat, blocks = blocks_matrix(succ, PRIMARY)
    if mat is None:
        print("block_idx 가 없다 (06-12 형식) → 블록 대응 검정을 건너뛴다.\n"
              "  이 데이터로는 §9-1 주 분석이 불가능하다. 3. 보조 분석만 유효하다.")
        return
    print(f"완전 블록 {len(blocks)}개 사용 (지표: {PRIMARY})")
    stat, p = friedman_perm_p(mat)
    print(f"\nFriedman  통계량 {stat:.3f}   순열 p = {p:.4f}  (블록 내 20000회 재배치)")
    print("\n쌍별 Wilcoxon signed-rank (블록 내 차이, 부호 전수열거):")
    print(f"  Bonferroni 기준 α = {ALPHA_PAIR:.4f}")
    for i, j in combinations(range(3), 2):
        x, y = mat[:, i], mat[:, j]
        w, pw, n = wilcoxon_signed_rank(x, y)
        d = (x - y) * 100.0
        star = "유의" if pw < ALPHA_PAIR else "유의 아님"
        print(f"  {CONDS[i]} vs {CONDS[j]}: 중앙차 {np.median(d):+.2f}cm  "
              f"평균차 {d.mean():+.2f}cm  W={w:.1f} n={n}  p={pw:.4f}  → {star}")
    print("\n유의하지 않은 쌍을 '동급' 으로 쓰지 않는다 (§9-10). CI·검정력을 함께 적는다.")


def report_secondary(succ):
    sec("3. 보조 분석 — Welch t + 정확 순열 + Cohen d (06-12 비교용)")
    for i, j in combinations(range(3), 2):
        a, b = CONDS[i], CONDS[j]
        x = np.array([r[PRIMARY] * 100 for r in succ
                      if r["condition"] == a and math.isfinite(r[PRIMARY])])
        y = np.array([r[PRIMARY] * 100 for r in succ
                      if r["condition"] == b and math.isfinite(r[PRIMARY])])
        if len(x) < 2 or len(y) < 2:
            continue
        t, df, p, diff, se = welch(x, y)
        crit = t_crit_975(df)
        line = (f"{a}({len(x)}) vs {b}({len(y)}): 평균차 {diff:+.2f}cm "
                f"95% CI [{diff - crit * se:+.2f}, {diff + crit * se:+.2f}]  "
                f"t={t:+.2f} df={df:.1f} p={p:.4f}  d={cohen_d(x, y):+.2f}")
        # 전수 순열은 조합 수가 폭발하므로 표본이 작을 때만
        if len(x) + len(y) <= 20:
            pp, total = perm_pvalue(x, y)
            line += f"  순열 p={pp:.4f}({total}분할)"
        print("  " + line)


def report_design_validity(body):
    sec("4. 설계 타당성 (§9-7) — 이월 효과 / 위치 효과")
    succ = [r for r in body if r["reason"] == "success"]
    ordered = sorted(body, key=lambda r: (r["src"], r["order"]))

    # ① 직전 조건(lag-1) 층화
    print("① 직전 trial 조건별 층화 — 잔재가 없으면 무관해야 한다")
    prev = {}
    for i in range(1, len(ordered)):
        cur, pv = ordered[i], ordered[i - 1]
        if cur["reason"] != "success" or not cur["condition"] or not pv["condition"]:
            continue
        if not math.isfinite(cur[PRIMARY]):
            continue
        prev.setdefault(cur["condition"], {}).setdefault(
            pv["condition"], []).append(cur[PRIMARY] * 100)
    any_lag = False
    for c in CONDS:
        if c not in prev:
            continue
        any_lag = True
        parts = []
        groups = []
        for p in CONDS:
            v = prev[c].get(p, [])
            if v:
                parts.append(f"{p}→{c}: {np.mean(v):5.2f}cm (n{len(v)})")
                groups.append(v)
        H, ph = kruskal_perm(groups) if len(groups) >= 2 else (float("nan"),) * 2
        print(f"  {c}: " + "   ".join(parts))
        if math.isfinite(ph):
            print(f"      Kruskal-Wallis H={H:.2f}  순열 p={ph:.4f}"
                  + ("  ← 이월 의심" if ph < 0.05 else ""))
    if not any_lag:
        print("  조건 라벨이 없어 계산 불가 (조건 모드 데이터가 아니다)")

    # ② 전환 크기 상관
    print("\n② 전환 크기와의 상관 — 잔재가 있으면 크게 바뀐 trial 이 나쁘다")
    if not any(r["block_idx"] > 0 for r in body):
        print("  [주의] 블록 정보가 없는 데이터(06-12 형식)에서 이 상관은 **해석 불가**다 —")
        print("         조건을 세션 단위로 몰아 했으므로 Δ≠0 인 trial 이 세션 경계에만 있고,")
        print("         조건 효과와 완전히 섞인다. RCB 데이터에서만 의미가 있다.")
    dy, dm, val, roll = [], [], [], []
    for i in range(1, len(ordered)):
        cur, pv = ordered[i], ordered[i - 1]
        if cur["reason"] != "success" or not math.isfinite(cur[PRIMARY]):
            continue
        if not (math.isfinite(cur["offset_y"]) and math.isfinite(pv["offset_y"])):
            continue
        dy.append(abs(cur["offset_y"] - pv["offset_y"]))
        dm.append(abs(cur["mass"] - pv["mass"]) if math.isfinite(cur["mass"]) else float("nan"))
        val.append(cur[PRIMARY] * 100)
        roll.append(cur["roll_deg"])
    for name, xs in (("|Δoffset_y|", dy), ("|Δmass|", dm)):
        rho, p, n = spearman_perm(xs, val)
        if math.isfinite(rho):
            print(f"  {name} vs {PRIMARY}: rho={rho:+.3f} p={p:.4f} (n={n})"
                  + ("  ← 이월 의심" if p < 0.05 else ""))
    rho, p, n = spearman_perm(dy, roll)
    if math.isfinite(rho):
        print(f"  |Δoffset_y| vs standstill roll: rho={rho:+.3f} p={p:.4f} (n={n})"
              "   ← roll 이 끌려가면 정착 대기가 짧았다는 직접 증거")

    # ③ 블록 내 위치 효과
    print("\n③ 블록 내 위치(1·2·3번째) 효과 — 유의하면 블록 안에 시간·이월 성분이 남았다")
    pos_per = {}
    for r in succ:
        if r["block_idx"] < 0 or not math.isfinite(r[PRIMARY]):
            continue
        pos_per.setdefault(r["block_idx"], []).append((r["order"], r[PRIMARY] * 100))
    mat = []
    for b, lst in sorted(pos_per.items()):
        if len(lst) != 3:
            continue
        lst.sort(key=lambda x: x[0])
        mat.append([v for _o, v in lst])
    if len(mat) >= 3:
        mat = np.array(mat, dtype=float)
        stat, p = friedman_perm_p(mat)
        means = mat.mean(axis=0)
        print(f"  위치별 평균: 1st {means[0]:.2f}  2nd {means[1]:.2f}  3rd {means[2]:.2f} cm")
        print(f"  Friedman 통계량 {stat:.3f}  순열 p={p:.4f} "
              f"({len(mat)} 블록)" + ("  ← 위치 효과 있음" if p < 0.05 else ""))
    else:
        print("  완전 블록이 부족해 계산 불가")

    print("\n  주의 — 각 셀 표본이 작아 검정력이 약하다. "
          "'유의하지 않음 = 이월 없음' 으로 쓰지 않는다 (§9-7).")


def report_ref_strat(body):
    sec("5. 기준선 출처 층화 (§9-8)")
    succ = [r for r in body if r["reason"] == "success"]
    got = [r for r in succ if math.isfinite(r["ref_refreshed"])]
    if not got:
        print("ref_refreshed 컬럼이 없다 (07-29 이전 데이터) → 층화 불가.\n"
              "  06-12 데이터는 재고정 성공/실패가 로그에 남지 않아 이 분석이 원리적으로 안 된다 —"
              " 그래서 컬럼을 추가했다.")
        return
    for flag, name in ((1, "재고정 성공"), (0, "재고정 실패/미달")):
        v = np.array([r[PRIMARY] * 100 for r in got if int(r["ref_refreshed"]) == flag])
        if len(v):
            print(f"  {name}: {v.mean():.2f} ± "
                  f"{v.std(ddof=1) if len(v) > 1 else 0:.2f} cm (n={len(v)})")
    a = np.array([r[PRIMARY] * 100 for r in got if int(r["ref_refreshed"]) == 1])
    b = np.array([r[PRIMARY] * 100 for r in got if int(r["ref_refreshed"]) == 0])
    if len(a) >= 2 and len(b) >= 2:
        t, df, p, diff, se = welch(a, b)
        print(f"  차이 {diff:+.2f}cm  p={p:.4f} → 두 층 차이가 조건 간 차이 규모면"
              " 기준선 문제가 남은 것이다")
    nf = np.array([r["ref_n_frames"] for r in got], dtype=float)
    nf = nf[np.isfinite(nf) & (nf >= 0)]
    if len(nf):
        print(f"  ref_n_frames: 중앙 {np.median(nf):.0f}  최소 {nf.min():.0f}  "
              f"최대 {nf.max():.0f}  (min_frames 재설정 근거 — 프로토콜 §6.1)")


def report_trend(succ):
    sec("6. 추세 — 블록 인덱스 상관")
    for c in CONDS:
        g = [(r["block_idx"], r[PRIMARY] * 100) for r in succ
             if r["condition"] == c and r["block_idx"] > 0 and math.isfinite(r[PRIMARY])]
        if len(g) < 4:
            continue
        b = [x for x, _ in g]
        v = [y for _, y in g]
        rho, p, n = spearman_perm(b, v)
        print(f"  {c}: 블록 vs {PRIMARY}  rho={rho:+.3f} p={p:.4f} (n={n})"
              + ("  ← 추세 있음" if p < 0.05 else ""))
    if not any(r["block_idx"] > 0 for r in succ):
        print("  block_idx 가 없어 계산 불가 (06-12 형식)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", nargs="+", required=True,
                    help="training_stats CSV. 조건 컬럼이 없으면 'A=path' 형식")
    ap.add_argument("--frames", nargs="*", default=[],
                    help="marker_frames CSV ('A=path' 형식 가능). 확장 지표 계산용")
    args = ap.parse_args()

    frames = {}
    for spec in args.frames:
        if "=" in spec and not os.path.exists(spec):
            k, v = spec.split("=", 1)
            frames[k] = v
        else:
            frames[None] = spec

    rows = []
    for spec in args.stats:
        label, rs = load_stats(spec)
        if frames:
            fpath = frames.get(label) or frames.get(None)
            if fpath and not any(math.isfinite(r["d_lat_bias"]) for r in rs):
                rs = attach_frame_metrics(rs, fpath, label)
        rows.extend(rs)

    if not rows:
        print("행이 없다")
        return 1
    body = report_integrity(rows)
    succ = report_summary(body)
    report_primary(succ)
    report_secondary(succ)
    report_design_validity(body)
    report_ref_strat(body)
    report_trend(succ)
    print("\n" + "─" * 72)
    print("주 지표는 d_lat_mean 으로 고정돼 있다 (06-12 비교 가능성). 다른 지표는 보조로만"
          " 쓰고, 결과를 보고 지표를 고르지 않는다 — 사전확정 위반이다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
