#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3-way 평가(A/B/C)의 유의성 검정을 소스 데이터에서 다시 계산한다.

README·보고서에 적는 t / p / CI 수치의 출처. plot_eval3way.py 는 A vs B, A vs C 만
그래프 부제에 넣기 때문에 B vs C 검정은 여기서 한다.

표본이 조건당 8 trial 뿐이라 정규성에 기대기 어렵다. 그래서 Welch t-test 와 함께
정확 순열검정(exact permutation test, C(16,8)=12870 전수)을 같이 낸다. scipy 는 이
장비에서 numpy 와 ABI 충돌이 있어 t 분포 p-value 는 직접 구현한다.

    python3 tools/stats_eval3way.py
"""
import csv
import math
import os
from itertools import combinations

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, os.pardir, "results", "eval_3way_20260612")

# (조건 라벨, 세션 timestamp) — plot_eval3way.py 의 SESSIONS 와 동일
SESSIONS = [
    ("A no-cal", "205918"),
    ("B GP est.", "211148"),
    ("C SAC clean82", "211751"),
]


def load_d_lat_cm(ts):
    """stats CSV 의 d_lat_mean(m) 을 cm 로 읽는다. README 표와 같은 지표."""
    vals = []
    with open(os.path.join(DATA, "stats", f"training_stats_20260612_{ts}.csv")) as f:
        for r in csv.DictReader(f):
            vals.append(float(r["d_lat_mean"]) * 100.0)
    return np.array(vals)


# ── t 분포 양측 p-value (regularized incomplete beta) ──────────────────────
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 200, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < FPMIN:
            d = FPMIN
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < FPMIN:
            d = FPMIN
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
          + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_pvalue_two_sided(t, df):
    return _betainc(df / 2.0, 0.5, df / (df + t * t))


def t_crit_975(df):
    """양측 95% 임계값을 이분법으로 역산 (scipy.stats.t.ppf 대체)."""
    lo, hi = 0.5, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_pvalue_two_sided(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ── 검정 ──────────────────────────────────────────────────────────────────
def welch(x, y):
    """Welch t-test → (t, df, p, 평균차, 차이의 표준오차)."""
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = math.sqrt(vx + vy)
    t = (x.mean() - y.mean()) / se
    df = se ** 4 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    return t, df, t_pvalue_two_sided(t, df), x.mean() - y.mean(), se


def perm_pvalue(x, y):
    """평균차에 대한 정확 순열검정(양측). 두 표본을 합쳐 모든 분할을 센다."""
    pool = np.concatenate([x, y])
    n = len(x)
    obs = abs(x.mean() - y.mean())
    hit = total = 0
    for idx in combinations(range(len(pool)), n):
        mask = np.zeros(len(pool), dtype=bool)
        mask[list(idx)] = True
        if abs(pool[mask].mean() - pool[~mask].mean()) >= obs - 1e-12:
            hit += 1
        total += 1
    return hit / total, total


def cohen_d(x, y):
    sp = math.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1))
                   / (len(x) + len(y) - 2))
    return (x.mean() - y.mean()) / sp


def report_pair(n1, x, n2, y):
    t, df, p, diff, se = welch(x, y)
    pp, total = perm_pvalue(x, y)
    crit = t_crit_975(df)
    print(f"{n1} vs {n2}")
    print(f"  평균차       {diff:+.2f} cm   95% CI [{diff - crit * se:+.2f}, "
          f"{diff + crit * se:+.2f}]")
    print(f"  Welch t      t = {t:+.2f}  (df = {df:.1f})   p = {p:.4f}")
    print(f"  순열검정     p = {pp:.4f}  ({total} 분할 전수)")
    print(f"  효과크기     Cohen d = {cohen_d(x, y):+.2f}")


def trend_vs_trial_order(v, trials=20000, seed=0):
    """trial 순서와 d_lat 의 상관 + 순열 p.

    세 조건을 블록으로 돌렸기 때문에(A 전량 → B 전량 → C 전량) 세션 내 추세가 있으면
    조건 효과와 시간 효과가 교락된다. 그 여부를 본다.
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(1, len(v) + 1, dtype=float)
    r = float(np.corrcoef(idx, v)[0, 1])
    slope = float(np.polyfit(idx, v, 1)[0])
    hit = 0
    for _ in range(trials):
        if abs(np.corrcoef(idx, rng.permutation(v))[0, 1]) >= abs(r) - 1e-12:
            hit += 1
    return r, slope, hit / trials


def main():
    data = [(label, load_d_lat_cm(ts)) for label, ts in SESSIONS]

    print("=== trial별 평균 |횡편차| (d_lat_mean, cm) ===")
    for label, v in data:
        print(f"{label:15s} n={len(v)}  mean={v.mean():.2f}  sd={v.std(ddof=1):.2f}  "
              f"median={np.median(v):.2f}  range=[{v.min():.2f}, {v.max():.2f}]")

    print("\n=== 쌍별 검정 ===")
    (la, A), (lb, B), (lc, C) = data
    report_pair(la, A, lb, B)
    report_pair(la, A, lc, C)
    report_pair(lb, B, lc, C)
    print(f"\nBonferroni 임계값 (3쌍, α=0.05) = {0.05 / 3:.4f}")

    # C 의 분산이 큰 것은 단일 trial 때문이다. 결론이 그 한 점에 얼마나 의존하는지 본다.
    worst = int(np.argmax(C))
    C_drop = np.delete(C, worst)
    print(f"\n=== 민감도: {lc} 최댓값 trial({worst + 1}번, {C[worst]:.2f}cm) 제외 ===")
    print(f"  {lc}(제외)  n={len(C_drop)}  mean={C_drop.mean():.2f}  "
          f"sd={C_drop.std(ddof=1):.2f}")
    report_pair(lb, B, f"{lc}(최댓값 제외)", C_drop)
    print("  주: 사후 제외라 공식 수치로는 쓸 수 없다. B/C 우열 판단이 단일 trial 에")
    print("      좌우된다는 점을 보이기 위한 것이다.")

    print("\n=== 세션 내 trial 순서 추세 (블록 설계 교락 확인) ===")
    for label, v in data:
        r, slope, p = trend_vs_trial_order(v)
        print(f"{label:15s} r = {r:+.3f}   기울기 = {slope:+.3f} cm/trial   순열 p = {p:.4f}")
    r, slope, p = trend_vs_trial_order(C_drop)
    print(f"{lc}(최댓값 제외)  r = {r:+.3f}   기울기 = {slope:+.3f} cm/trial   순열 p = {p:.4f}")
    print("  C 는 추세가 유의하고 이상치를 빼도 남는다 → C 의 trial 이 i.i.d. 가 아닐 수 있다.")
    print("  후속 평가는 조건 순서를 무작위·교차 배치할 것.")


if __name__ == "__main__":
    main()
