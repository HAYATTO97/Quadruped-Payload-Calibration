#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""클린 데이터에 GP 를 적합해 보정 파라미터 θ̂ 와 불확실성을 뽑는다.

BO 1단계에 해당하는 오프라인 처리. 수집한 (θ, |d_lateral|) 쌍에 GP 회귀면을
적합하고 박스 안의 argmin 을 θ̂ 로 잡는다. 단일 best trial 만 믿는 winner's
curse 를 피하기 위함이다.
입력 θ=(offset_x, offset_y, mass), 타깃은 d_lat_mean(평균 |횡편차|, ≥0).
marker_lost(19) 는 d_lat 이 0.5 placeholder 라 물리 추정을 오염시켜 제외한다.
"""
import csv
import glob
import os
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

AXES = ["offset_x", "offset_y", "mass"]
# 탐색 박스 (config: ±0.08 offset, mass 8.0±1.0)
BOX = [(-0.08, 0.08), (-0.08, 0.08), (7.0, 9.0)]


def load_data(reasons=("success", "d_lateral_limit")):
    X, y = [], []
    for f in sorted(glob.glob(os.path.expanduser(
            "~/chamdog_ws/results/payload_rl_stationary/"
            "20260612/stats/training_stats_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r.get("reason") not in reasons:
                continue
            try:
                X.append([float(r["offset_x"]), float(r["offset_y"]),
                          float(r["mass"])])
                y.append(float(r["d_lat_mean"]))
            except (KeyError, ValueError):
                continue
    return np.array(X), np.array(y)


def main():
    import sys
    success_only = "--success-only" in sys.argv
    reasons = ("success",) if success_only else ("success", "d_lateral_limit")
    X, y = load_data(reasons)
    print(f"[data] n={len(X)}  reasons={reasons}")
    print(f"       d_lat_mean: min={y.min():.4f} max={y.max():.4f} "
          f"mean={y.mean():.4f}")

    # ARD length scale 을 해석하기 쉽도록 표준화
    Xm, Xs = X.mean(0), X.std(0)
    Xn = (X - Xm) / Xs

    kernel = (ConstantKernel(1.0, (1e-2, 1e2))
              * Matern(length_scale=[1.0, 1.0, 1.0],
                       length_scale_bounds=(0.1, 1e2), nu=2.5)
              + WhiteKernel(noise_level=0.01,
                            noise_level_bounds=(1e-5, 1.0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=10, random_state=0)
    gp.fit(Xn, y)
    print(f"\n[GP] 적합 커널: {gp.kernel_}")
    print(f"     log-marginal-likelihood = {gp.log_marginal_likelihood_value_:.2f}")

    # ARD length scale 로 축별 민감도 파악 (짧을수록 그 축에 민감)
    ls = gp.kernel_.k1.k2.length_scale
    noise = gp.kernel_.k2.noise_level
    print(f"\n[민감도] ARD length scale (표준화 공간, 짧을수록 민감):")
    for ax, l in zip(AXES, np.atleast_1d(ls)):
        print(f"     {ax:>10}: {l:7.2f}  {'← 민감' if l < 3 else '← 둔감'}")
    # normalize_y=True 라 noise 는 표준화 공간 값 → y_std 로 되돌린다
    noise_m = np.sqrt(noise) * y.std()
    print(f"     관측 노이즈 std ≈ {noise_m:.4f} m (횡편차 측정 노이즈 바닥, "
          f"y_std={y.std():.4f})")

    # 박스 격자 argmin
    g = [np.linspace(lo, hi, n) for (lo, hi), n in zip(BOX, [17, 17, 21])]
    G = np.array(np.meshgrid(*g, indexing="ij")).reshape(3, -1).T
    Gn = (G - Xm) / Xs
    mu, std = gp.predict(Gn, return_std=True)
    i = int(np.argmin(mu))
    theta_hat = G[i]
    print(f"\n[θ̂] 적합면 최저점 (argmin |d_lateral|):")
    for ax, v, lo, hi in zip(AXES, theta_hat, *zip(*BOX)):
        edge = "  ⚠ 박스 경계!" if abs(v - lo) < 1e-6 or abs(v - hi) < 1e-6 else ""
        print(f"     {ax:>10} = {v:+.4f}{edge}")
    print(f"     예측 |d_lateral| @ θ̂ = {mu[i]:.4f} ± {std[i]:.4f} m (GP 사후)")

    # θ̂ 위치 불확실성: 사후 샘플 200개를 뽑아 각 샘플의 argmin 분포를 본다
    samples = gp.sample_y(Gn, n_samples=200, random_state=1)  # (n_grid, 200)
    arg = np.argmin(samples, axis=0)
    locs = G[arg]  # (200, 3)
    print(f"\n[θ̂ 위치 불확실성] 사후 200 샘플 argmin 분포 (μ ± σ):")
    for j, ax in enumerate(AXES):
        col = locs[:, j]
        print(f"     {ax:>10} = {col.mean():+.4f} ± {col.std():.4f}  "
              f"[{np.percentile(col,5):+.4f}, {np.percentile(col,95):+.4f}] (90%)")


if __name__ == "__main__":
    main()
