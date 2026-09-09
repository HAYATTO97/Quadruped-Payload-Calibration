#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fit_r120_gp_sensitivity 의 순수 로직 테스트 — 로봇·원본 자료 불필요.

  1. 합성 2차 응답(알려진 영점)에서 GP 단면 영점이 참값을 수 mm 안에서 회복한다.
  2. 영점이 상자 밖인 합성 자료에서 boundary_hit 이 True 로 뜬다 (경계값을 조용히 최적점으로 내지 않는다).
  3. Standardizer 는 열별 z-score 이고 sd=0 열을 1 로 보호한다.
  4. A3 상수·분리 문턱이 사전등록/복구 artifact 값과 같다.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fit_r120_gp_sensitivity as T  # noqa: E402


def _synthetic(root_y: float, n: int = 72, seed: int = 0, noise: float = 0.02):
    rng = np.random.default_rng(seed)
    y = rng.uniform(-0.06, 0.06, n)
    x = rng.uniform(-0.04, 0.04, n)
    m = rng.uniform(6, 10, n)
    ct = (np.arange(n) - 59.5) / np.std(np.arange(120))
    # 2차 부호편향: 영점 root_y, 곡률 양수, x/mass/ct 기울기 작게
    bias = 2.5 * (y - root_y) + 10.0 * (y - root_y) ** 2 - 10.0 * (0.06 - root_y) ** 2 * 0 \
        + 0.3 * x + 0.002 * (m - 8) + 0.005 * ct + rng.normal(0, noise, n)
    X = np.column_stack([y, x, m, ct])
    return X, bias


def test_slice_zero_recovers_known_root():
    root = -0.025
    X, b = _synthetic(root)
    std = T.Standardizer(X)
    gp, _ = T.fit_gp(std(X), b, n_restarts=3, random_state=0)
    gp_a, _ = T.fit_gp(std(X), np.abs(b), n_restarts=3, random_state=0)
    sl = T.analyze_slice(gp, gp_a, std)
    assert abs(sl["signed_zero"]["y_m"] - root) < 0.006, sl["signed_zero"]
    assert sl["signed_zero"]["boundary_hit"] is False
    assert sl["signed_zero"]["n_roots"] >= 1


def test_boundary_hit_flagged_when_root_outside_box():
    root = -0.12                       # 상자 [-0.06, 0.06] 밖
    X, b = _synthetic(root, noise=0.005)
    std = T.Standardizer(X)
    gp, _ = T.fit_gp(std(X), b, n_restarts=2, random_state=0)
    sl = T.analyze_slice(gp, None, std)
    assert sl["signed_zero"]["boundary_hit"] is True, sl["signed_zero"]
    assert sl["signed_zero"]["n_roots"] == 0


def test_standardizer_zscore_and_zero_sd_guard():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    std = T.Standardizer(X)
    Z = std(X)
    assert np.allclose(Z[:, 0].mean(), 0) and np.allclose(Z[:, 0].std(), 1)
    assert np.allclose(Z[:, 1], 0)           # sd=0 열은 0 으로, 나눗셈 오류 없음


def test_constants_match_recovery_artifact_and_prereg():
    art = os.path.join(ROOT, "results/payload_rl/analysis/sitea_4.0m_r120_20260828_v4_p_bias_recovery/p_bias_recovered.json")
    if os.path.exists(art):
        d = json.load(open(art, encoding="utf-8"))
        assert d["sensitivity"]["recovered_all_frames"]["y_star_m"] == T.A3_Y_STAR_M
    assert T.PREREG_SEPARATION_M == 0.01
    assert T.B_BOX == (-0.06, 0.06) and T.X_BOX == (-0.04, 0.04) and T.MASS_BOX == (6.0, 10.0)


def test_full3d_uncertainty_shapes_and_boundary_rates():
    X, b = _synthetic(-0.025, noise=0.01)
    std = T.Standardizer(X)
    u = T.full3d_argmin_uncertainty(std(X), b, std, n_boot=4, seed=1, n_restarts=0)
    s = u["bootstrap_argmin"]
    assert s["n"] == 4 and s["n_fail"] == 0
    for ax in ("y", "x", "mass"):
        assert 0.0 <= s["boundary_hit_rate"][ax] <= 1.0
    lo, med, hi = s["y_m_pct_2p5_50_97p5"]
    assert T.B_BOX[0] - 1e-9 <= lo <= med <= hi <= T.B_BOX[1] + 1e-9
    assert "surface" in u["objective"]
    assert u["latent_posterior_argmin"]["computed"] is False      # 잡음 포함 posterior argmin 은 내지 않는다


def test_conclusion_never_claims_equivalence_when_boot_sd_large():
    # 문구 계약(F1): bootstrap SD > 10 mm 이면 "일치" 를 주장하지 않고 약식별을 말해야 한다.
    import inspect
    src = inspect.getsource(T.main)
    assert "10 mm 안에서 일치한다" not in src
    assert "동치성은 확립되지 않았다" in src


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except AssertionError as e:
                fails += 1; print("FAIL", name, e)
    sys.exit(1 if fails else 0)
