#!/usr/bin/env python3
"""보상 형태·탐색 box 설계의 판별력(SNR)을 동결 자료로 계산한다 (hardware-free).

Codex 2026-08-21 17:48 요청: 몬테카를로 상수·seed·출력표를 저장해 재실행 가능하게 만든다.

무엇을 재는가 — "보상 최적점과 box 왼쪽 끝을 구분하는 데 trial 이 몇 개 필요한가".
critic 처럼 유연한 학습기가 V 자의 **왼팔 곡률**을 볼 수 있는지의 대리 지표다.
n/팔 = 16/d² (두 표본 비교, d = Cohen's d, 대략 80% 검정력·양측 5% 기준의 통상 근사).

생성 모형은 동결 O100 자료에서 뽑는다:
  bias(y) = c0 + c1·y + eps,  eps ~ N(0, sigma)          # sigma = 회귀 잔차 sd
  trial 내부 산포 w 는 자료의 sqrt(rms²-bias²) 에서 재표집  # 경험 분포
  보상 = -alpha·(오차항) - beta·|y| ( - 100·max(0,|d|-0.25)² 는 이 범위에서 0 )

주의 — 이 계산은 **설계 비교용 대리 지표**다. 물리 검증이 아니고, 넓은 box 에서는
bias 의 2차항이 유의해지므로(08-10: +10.40, t=+2.81) 선형 생성모형은 근사다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

ALPHA, BETA = 14.0, 0.5          # sac_stationary_config.yaml: reward_alpha / reward_beta
REWARD_OPT = -0.0226             # 모형 보상 최적 y (bias 영점 -0.0246 을 행동비용이 당긴 값)
N_DRAWS = 200_000
SEEDS = (0, 1, 2, 3, 4)


def berhu(e: np.ndarray, delta: float) -> np.ndarray:
    return np.where(e <= delta, e, (e ** 2 + delta ** 2) / (2.0 * delta))


def load(stats_csv: str):
    rows = [r for r in csv.DictReader(open(stats_csv)) if r.get("reason") == "success"]
    g = lambda k: np.array([float(r[k]) for r in rows])
    y, bias, rms = g("offset_y"), g("d_lat_bias"), g("d_lat_rms")
    c0, c1 = np.linalg.lstsq(np.column_stack([np.ones(len(y)), y]), bias, rcond=None)[0]
    sigma = float(np.std(bias - (c0 + c1 * y), ddof=2))
    sd_in = np.sqrt(np.maximum(rms ** 2 - bias ** 2, 0.0))
    return dict(n=len(rows), c0=float(c0), c1=float(c1), sigma=sigma, sd_in=sd_in)


def cell(model, loss, y0, rng):
    b = model["c0"] + model["c1"] * y0 + rng.normal(0.0, model["sigma"], N_DRAWS)
    w = rng.choice(model["sd_in"], N_DRAWS)
    return loss(b, w, y0)


def compare(model, loss, y_a, y_b):
    """여러 seed 로 d 와 n/팔 을 구하고 중앙값·범위를 낸다 (MC 오차 노출)."""
    ds, dms = [], []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        a, b = cell(model, loss, y_a, rng), cell(model, loss, y_b, rng)
        dm = float(a.mean() - b.mean())
        sp = float(np.sqrt(0.5 * (a.var() + b.var())))
        ds.append(dm / sp)
        dms.append(dm)
    ds = np.asarray(ds)
    n = 16.0 / ds ** 2
    return dict(delta_mean=float(np.median(dms)), d=float(np.median(ds)),
                d_min=float(ds.min()), d_max=float(ds.max()),
                n_per_arm=float(np.median(n)),
                n_min=float(n.min()), n_max=float(n.max()))


def losses():
    return {
        "(a) 14*rms^2 (현행)": lambda b, w, yy: -ALPHA * (b ** 2 + w ** 2) - BETA * abs(yy),
        "(b) 14*bias^2": lambda b, w, yy: -ALPHA * b ** 2 - BETA * abs(yy),
        "(c) 1.4*|bias|": lambda b, w, yy: -1.4 * np.abs(b) - BETA * abs(yy),
        "(d) BerHu d=0.058": lambda b, w, yy: -1.4 * berhu(np.abs(b), 0.0579) - BETA * abs(yy),
        "(e) BerHu d=0.029": lambda b, w, yy: -1.4 * berhu(np.abs(b), 0.029) - BETA * abs(yy),
        "(f) BerHu d=0.010": lambda b, w, yy: -1.4 * berhu(np.abs(b), 0.010) - BETA * abs(yy),
    }


# (이름, 하한, 상한, 정당화)
BOXES = [
    ("현행 +-0.040", -0.040, 0.040, "O100 세션 프로토콜 (실집행 -0.0388~+0.0389)"),
    ("비대칭 [-0.078,+0.045]", -0.078, 0.045,
     "08-10 실패 경계: y<-0.05 40/40 success, d_lateral_limit 4건 모두 y>=+0.0508"),
    ("대칭 +-0.060 (사용자 확정)", -0.060, 0.060,
     "사용자 지시 2026-08-21: y 만 +-0.06 (x 는 +-0.04 유지). 최적점 무관한 사전 확대"),
    ("대칭 +-0.078", -0.078, 0.078, "음수쪽 실집행 최대를 대칭 적용 (양수쪽 위험 구간 포함)"),
]


def se_ystar(lo, hi, sigma, c1, n=100):
    """균등 설계에서 선형 영점 추정의 델타법 SE 근사."""
    sdy = (hi - lo) / np.sqrt(12.0)
    mean_y = 0.5 * (lo + hi)
    return float(sigma / (abs(c1) * np.sqrt(n))
                 * np.sqrt(1.0 + (REWARD_OPT - mean_y) ** 2 / sdy ** 2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", required=True, help="동결 세션의 training_stats CSV")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    m = load(os.path.expanduser(args.stats))
    L = [f"# 보상 형태·box 설계 판별력 (동결 자료 {m['n']} trial)", "",
         f"- 생성모형 `bias = {m['c0']:+.5f} {m['c1']:+.5f}·y + N(0,{m['sigma']:.4f})`, "
         f"내부 산포는 경험분포 재표집 (평균 {m['sd_in'].mean():.4f} m)",
         f"- `alpha={ALPHA}`, `beta={BETA}`, 보상 최적 y = {REWARD_OPT:+.4f}",
         f"- 몬테카를로 {N_DRAWS:,} draws × seed {list(SEEDS)}, n/팔 = 16/d² (중앙값[최소–최대])",
         "", "## 1. 손실 형태 — 현행 box(-0.040) 왼쪽 끝 대비", "",
         "| 보상 정의 | Δ평균 | d | n/팔 |", "|---|---|---|---|"]
    report = {"model": {k: v for k, v in m.items() if k != "sd_in"},
              "constants": {"alpha": ALPHA, "beta": BETA, "reward_opt": REWARD_OPT,
                            "n_draws": N_DRAWS, "seeds": list(SEEDS)},
              "loss_shapes": {}, "boxes": {}}
    for nm, f in losses().items():
        r = compare(m, f, REWARD_OPT, -0.040)
        report["loss_shapes"][nm] = r
        L.append("| %s | %.4f | %.3f | **%.0f** [%.0f–%.0f] |"
                 % (nm, r["delta_mean"], r["d"], r["n_per_arm"], r["n_min"], r["n_max"]))

    L += ["", "## 2. 탐색 box — 현행 보상 그대로", "",
          "| 설계 | 왼팔(cm) | 오른팔(cm) | (L/R)² | n/팔 | SE(y*) | 정당화 |",
          "|---|---|---|---|---|---|---|"]
    cur = losses()["(a) 14*rms^2 (현행)"]
    for nm, lo, hi, why in BOXES:
        r = compare(m, cur, REWARD_OPT, lo)
        se = se_ystar(lo, hi, m["sigma"], m["c1"])
        larm, rarm = abs(lo - REWARD_OPT), abs(hi - REWARD_OPT)
        report["boxes"][nm] = dict(lo=lo, hi=hi, justification=why, se_ystar=se,
                                   left_arm_cm=100 * larm, right_arm_cm=100 * rarm,
                                   arm_ratio_sq=(larm / rarm) ** 2, **r)
        L.append("| %s | %.1f | %.1f | %.2f | **%.0f** [%.0f–%.0f] | %.5f | %s |"
                 % (nm, 100 * larm, 100 * rarm, (larm / rarm) ** 2,
                    r["n_per_arm"], r["n_min"], r["n_max"], se, why))
    L += ["", "주의: 대리 지표이며 물리 검증이 아니다. 넓은 box 에서는 bias 의 2차항이",
          "유의해지므로(08-10 +10.40, t=+2.81) 선형 생성모형은 근사다.", ""]
    md = "\n".join(L)
    print(md)
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        json.dump(report, open(args.out_json, "w"), indent=2, ensure_ascii=False)
        print(f"[json] {args.out_json}")
    if args.out_md:
        os.makedirs(os.path.dirname(args.out_md) or ".", exist_ok=True)
        open(args.out_md, "w").write(md + "\n")
        print(f"[md] {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
