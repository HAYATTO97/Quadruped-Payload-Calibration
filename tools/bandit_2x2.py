#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""bandit_2x2.py — 방법(GP/SAC) × 입력(행동 3D / 행동+상태 35D) 교락 분리 + 폭 선택.

왜 이 도구가 필요한가
─────────────────────
조건 B(GP)는 입력이 (offset_x, offset_y, mass) 3개, 조건 C(SAC)는 35D 다.
대각선 둘만 비교하면 C 가 져도 "SAC 가 나빠서" 인지 "입력 32D 가 잡음이라서" 인지
못 가른다. 네 칸을 다 채워야 방법 효과와 입력 효과가 분리된다.

  ┌──────┬──────────────┬─────────────────┐
  │      │ 행동만 3D    │ 행동+상태 35D   │
  ├──────┼──────────────┼─────────────────┤
  │ GP   │ 조건 B       │ GP-35D  (신설)  │
  │ SAC  │ SAC-무상태   │ 조건 C          │
  └──────┴──────────────┴─────────────────┘

기준자는 보상을 **분해**해서 만든다 (2026-08-12)
────────────────────────────────────────────
보상은 `r = -α·d_lat² - β·(|Δx|+|Δy|+|Δm|) - C·max(0,|d_lat|-0.25)²` 이고, 두 번째 항은
**해석적으로 이미 아는 값**이다. 그런데 이 항이 보상 분산의 절반을 차지한다
(행동비용 범위 [-1.04,-0.05] vs d_lat 항 [-1.07,-0.006]). 보상을 통째로 회귀시키면
기준자가 아는 것을 되학습해 R² 가 부풀고, 실제로 `corr(dx,|d_lat|)=+0.023` 인 dx 축을
오라클이 상자 끝(+7.82cm)으로 밀었다 — 우리가 고치려는 "잡음면 argmax" 병리가 기준자
안에서 재현된 것이다.

그래서 알려진 항을 먼저 빼고 **물리 성분** `y = r + β·Σ|a|` 만 회귀한 뒤,
채점할 때 행동비용을 해석적으로 다시 더한다: `r̂(a) = ŷ(a) - β·Σ|a|`.
α·β 는 버퍼에서 최소제곱으로 역산한다 (08-11 버퍼에서 α=14.000 β=0.500, 잔차 0).

모델 선택 기준 (2026-08-11 결함의 수정)
──────────────────────────────────────
지금까지 early stop 은 `val_critic_mse` 를 봤다. γ=0 밴딧이라 그건 **보상 회귀
정확도**이고, 정책이 쓰는 것은 그 회귀면의 **argmax 위치**다. 값이 맞아도 argmax 는
틀릴 수 있다 (실측: 상태 20개 중 85%가 Q 최대점을 격자 끝에 붙였다).

그래서 여기서는 밴딧 OPE 의 표준인 **direct method** 를 쓴다.
  fold k 를 떼어 두고 → 나머지로 정책을 학습 → **fold k 로만 적합한 독립 보상 모형**
  r̂_k 로 그 정책이 고른 행동을 채점 → fold 평균.
평가 모형이 선택 대상(critic)과 **다른 모형족**이고 **정책이 못 본 데이터**로만
적합된다는 두 조건이 편향을 막는다. 결정적 정책 + 연속 행동이라 IS/DR 은 지지집합이
측도 0 이 되어 못 쓴다 — direct method 가 이 설정에서 유일하게 성립하는 추정량이다.

평가 모형족은 **정책 결과를 보기 전에** 보상 모형의 CV R² 만으로 고른다 (§2 출력).

실행
────
  ~/yolo_env/bin/python3 tools/bandit_2x2.py            # torch + sklearn 둘 다 필요
  ~/yolo_env/bin/python3 tools/bandit_2x2.py --steps 3000 --seeds 1   # 빠른 확인
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

try:
    import torch
except ImportError:
    sys.exit("ERROR: torch 가 없다. ~/yolo_env/bin/python3 로 실행할 것.")
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from sklearn.linear_model import Ridge
except ImportError:
    sys.exit("ERROR: sklearn 이 없다. ~/yolo_env/bin/python3 로 실행할 것.")

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "payload_rl"))

from payload_rl.agent import SACAgent            # noqa: E402
from payload_rl.mdp import ACTION_DIM, OBS_DIM   # noqa: E402

BASE = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")
DEFAULT_BUFFER = f"{BASE}/buffer/buffer_filtered_pose_flip.npz"
OUT_DIR = os.path.join(os.path.dirname(_HERE), "results/payload_rl/model_select")

ACT_NAMES = ["dx", "dy", "dm"]


# ══════════════════════════════════════════════════════════════════
# 데이터
# ══════════════════════════════════════════════════════════════════

def load(path, drop_below):
    """버퍼를 읽어 (obs, action, reward, d_lat) 로 되돌린다.

    states 는 35D = obs(32) + 직전 행동(3). 밴딧(K=1)이라 직전 행동은 늘 0 이고,
    obs 뒤쪽 3열(offset_x, offset_y, mass)도 고정 출발점이라 상수다. 그래도 잘라내지
    않는다 — 조건 C 가 실제로 받는 입력을 그대로 재현해야 교락 분리가 의미를 갖는다.
    """
    d = np.load(os.path.expanduser(path))
    S = d["states"].astype(np.float64)
    A = d["actions"].astype(np.float64)
    R = d["rewards"].astype(np.float64)
    DL = d["d_laterals"].astype(np.float64)

    keep = R >= drop_below
    n_drop = int((~keep).sum())
    if n_drop:
        print(f"  [제외] reward < {drop_below} 인 표본 {n_drop}건 "
              f"({R[~keep].round(2).tolist()}) — 종료 페널티라 보상면을 오염시킨다")
    return S[keep], A[keep], R[keep], DL[keep], n_drop


def const_cols(S):
    return [j for j in range(S.shape[1]) if len(np.unique(S[:, j])) == 1]


def fit_reward_coeffs(A, R, DL, soft=0.25, C=100.0):
    """버퍼에서 α, β 를 역산한다. config 값을 믿지 않고 데이터로 확인하는 쪽이 안전하다.

    r = -α·d_lat² - β·Σ|a| - C·max(0,|d_lat|-soft)²  에서 α, β 만 미지수다.
    """
    exc = np.maximum(0.0, DL - soft)
    M = np.c_[-DL ** 2, -np.abs(A).sum(1)]
    coef, *_ = np.linalg.lstsq(M, R + C * exc ** 2, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    resid = float(np.abs(M @ coef - C * exc ** 2 - R).max())
    return alpha, beta, resid


# ══════════════════════════════════════════════════════════════════
# 1. 진단: 어떤 입력이 보상을 설명하는가 (CV R²)
# ══════════════════════════════════════════════════════════════════

def kfold_idx(n, k, seed):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    return [perm[i::k] for i in range(k)]


def cv_r2(X, y, k=5, seed=0, alpha=1e-3):
    """표준화 + Ridge 선형회귀의 K-fold R². 표본 밖 설명력만 본다."""
    folds = kfold_idx(len(y), k, seed)
    pred = np.zeros_like(y)
    for f in folds:
        tr = np.setdiff1d(np.arange(len(y)), f)
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd < 1e-12] = 1.0
        m = Ridge(alpha=alpha).fit((X[tr] - mu) / sd, y[tr])
        pred[f] = m.predict((X[f] - mu) / sd)
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1.0 - ss_res / ss_tot


def insample_r2(X, y, alpha=1e-3):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Xs = (X - mu) / sd
    m = Ridge(alpha=alpha).fit(Xs, y)
    p = m.predict(Xs)
    return 1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ── 평가 모형 후보 (특징 생성기) ────────────────────────────────
# 전부 **행동만** 쓴다. 상태를 넣은 평가 모형은 쓰지 않는다 — 상태에 정보가 있는지가
# 지금 검증 대상이라, 기준자가 그 답을 미리 가정하면 순환논증이 된다.
# 후보는 행동 3축의 부분집합 × 2차 다항식으로 체계적으로 깐다 (어느 축이 물리에
# 관여하는지를 데이터가 고르게 한다 — 손으로 고르면 그게 곧 답 보고 고르기다).
def _poly2(cols):
    return lambda A: np.c_[A[:, cols], A[:, cols] ** 2]


EVALUATORS = {
    "dy 1차":       lambda A: A[:, [1]],
    "dy":           _poly2([1]),
    "dx,dy":        _poly2([0, 1]),
    "dy,dm":        _poly2([1, 2]),
    "dx,dy,dm":     _poly2([0, 1, 2]),
    "dx,dy,dm+교차": lambda A: np.c_[A, A ** 2, A[:, 0] * A[:, 1],
                                    A[:, 0] * A[:, 2], A[:, 1] * A[:, 2]],
}


class Judge:
    """기준자. **물리 성분만** 회귀하고, 행동비용은 해석적으로 되돌린다.

    y = r + β·Σ|a|  (= -α·d_lat² - C·excess²)  ← 학습해야 하는 부분
    r̂(a) = ŷ(a) - β·Σ|a|                        ← 채점에 쓰는 값

    이렇게 나누지 않으면 기준자가 이미 아는 행동비용을 되학습해 R² 가 부풀고,
    물리적으로 무관한 축(dx)에서 잡음 argmax 를 만들어낸다.
    """

    def __init__(self, feat, beta, alpha_ridge=1e-3):
        self.feat = feat
        self.beta = beta
        self.alpha_ridge = alpha_ridge

    def fit(self, A, R):
        y = R + self.beta * np.abs(A).sum(1)      # 물리 성분
        X = self.feat(A)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        self.m = Ridge(alpha=self.alpha_ridge).fit((X - self.mu) / self.sd, y)
        return self

    def predict_phys(self, A):
        A = np.atleast_2d(A)
        X = self.feat(A)
        return self.m.predict((X - self.mu) / self.sd)

    def predict(self, A):
        """행동비용을 되돌린 예측 보상."""
        A = np.atleast_2d(A)
        return self.predict_phys(A) - self.beta * np.abs(A).sum(1)

    def argopt(self, grid):
        p = self.predict(grid)
        i = int(np.argmax(p))
        return grid[i], float(p[i])


class DLatModel:
    """|d_lat| 를 cm 로 읽기 위한 보조 모형. 채점에는 안 쓰고 해석용으로만 찍는다."""

    def __init__(self, feat, alpha_ridge=1e-3):
        self.feat, self.alpha_ridge = feat, alpha_ridge

    def fit(self, A, DL):
        X = self.feat(A)
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd < 1e-12] = 1.0
        self.m = Ridge(alpha=self.alpha_ridge).fit((X - self.mu) / self.sd, DL)
        return self

    def predict(self, A):
        X = self.feat(np.atleast_2d(A))
        return self.m.predict((X - self.mu) / self.sd)


# ══════════════════════════════════════════════════════════════════
# 2. 정책 후보 (2x2 의 네 칸)
# ══════════════════════════════════════════════════════════════════

def action_grid(A, n=(21, 21, 11)):
    """버퍼 행동 범위 안의 격자. 박스 밖 외삽은 어차피 못 믿는다."""
    axes = [np.linspace(A[:, j].min(), A[:, j].max(), n[j]) for j in range(3)]
    G = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    return G


def _gp():
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=1.0, length_scale_bounds=(1e-1, 1e3), nu=2.5)
              # 하한을 1e-3 으로 둔다. 더 낮추면 GP 가 100점을 보간해 버리고
              # (관측잡음 0 이라고 믿는다) argmax 가 표본 사이에서 튄다.
              + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1e2)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=5, random_state=0)


def _gp_ard(d):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-1, 1e3), nu=2.5)
              # 하한을 1e-3 으로 둔다. 더 낮추면 GP 가 100점을 보간해 버리고
              # (관측잡음 0 이라고 믿는다) argmax 가 표본 사이에서 튄다.
              + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-3, 1e2)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=5, random_state=0)


def fit_gp3(S_tr, A_tr, y_tr, grid, S_ev, tr=None):
    """GP-3D = 조건 B. 입력은 행동뿐, 상태는 안 본다 → 상태마다 같은 행동."""
    mu, sd = A_tr.mean(0), A_tr.std(0)
    sd[sd < 1e-12] = 1.0
    gp = _gp_ard(3).fit((A_tr - mu) / sd, y_tr)
    pred = gp.predict((grid - mu) / sd)
    a = grid[int(np.argmax(pred))]
    return np.tile(a, (len(S_ev), 1)), {"ard": np.atleast_1d(
        gp.kernel_.k1.k2.length_scale).tolist()}


# `gp_estimate.BOX` 를 행동(Δ) 좌표로 옮긴 것. 출발점이 (0, 0, 8.0) 고정이라 Δ = θ - 출발점.
# 질량 탐색 폭이 수집 범위(±2.0, config ss_delta_mass_range)의 **절반**이라는 점이 중요하다 —
# 이 상자를 안 씌우면 d_lat argmin 이 질량을 ±2 끝까지 밀어 배포된 조건 B 와 다른 답이 나온다.
# (실제 배포값은 [0.0, -0.02, 8.0] = Δm 0 으로 상자 내부였다.)
GP_BOX_DELTA = [(-0.08, 0.08), (-0.08, 0.08), (-1.0, 1.0)]


def _in_box(grid, box):
    m = np.ones(len(grid), dtype=bool)
    for j, (lo, hi) in enumerate(box):
        m &= (grid[:, j] >= lo - 1e-12) & (grid[:, j] <= hi + 1e-12)
    return m


def make_fit_gp3_dlat(DL, box=GP_BOX_DELTA):
    """실제로 배포된 조건 B 의 재현. 목적함수가 보상이 아니라 **|d_lat| argmin** 이고,
    탐색 상자도 `gp_estimate.BOX` 를 그대로 쓴다.

    보상에는 행동비용 -β·Σ|a| 이 들어 있는데 `gp_estimate.py` 는 d_lat 만 최소화한다.
    즉 조건 B 와 조건 C 는 지금까지 **서로 다른 목적함수를 풀고 있었다** — 방법·입력에
    이어 세 번째 교락이다. 위 fit_gp3(보상 목적)과 나란히 놓아 그 몫을 분리한다.
    """
    def fit(S_tr, A_tr, y_tr, grid, S_ev, tr=None):
        g = grid[_in_box(grid, box)]
        mu, sd = A_tr.mean(0), A_tr.std(0)
        sd[sd < 1e-12] = 1.0
        gp = _gp_ard(3).fit((A_tr - mu) / sd, DL[tr])
        a = g[int(np.argmin(gp.predict((g - mu) / sd)))]
        return np.tile(a, (len(S_ev), 1)), {}
    return fit


def make_fit_rsm(feat):
    """반응표면법(RSM): 기준자와 같은 2차 다항식을 정책으로 쓴다.

    주의 — 기준자와 모형족이 같아 **구조적으로 유리하다**. 공정한 경쟁자가 아니라
    "이 문제의 고전 해법이 어디까지 가나" 를 보는 참고선으로만 읽을 것.
    """
    def fit(S_tr, A_tr, y_tr, grid, S_ev, tr=None):
        X, G = feat(A_tr), feat(grid)
        mu, sd = X.mean(0), X.std(0)
        sd[sd < 1e-12] = 1.0
        m = Ridge(alpha=1e-3).fit((X - mu) / sd, y_tr)
        a = grid[int(np.argmax(m.predict((G - mu) / sd)))]
        return np.tile(a, (len(S_ev), 1)), {}
    return fit


def fit_gp35(S_tr, A_tr, y_tr, grid, S_ev, tr=None):
    """GP-35D. 상태+행동을 함께 넣고, 평가 상태마다 행동 격자에서 argmax.

    ARD length scale 이 상태 차원을 길게(=둔감하게) 잡는지가 핵심 관전 포인트다.
    상태에 정보가 없다는 결론이 SAC 와 무관하게 GP 쪽에서 독립 확인된다.
    """
    X_tr = np.c_[S_tr, A_tr]
    mu, sd = X_tr.mean(0), X_tr.std(0)
    sd[sd < 1e-12] = 1.0
    gp = _gp_ard(X_tr.shape[1]).fit((X_tr - mu) / sd, y_tr)

    acts = np.zeros((len(S_ev), 3))
    for i, s in enumerate(S_ev):
        X = np.c_[np.tile(s, (len(grid), 1)), grid]
        acts[i] = grid[int(np.argmax(gp.predict((X - mu) / sd)))]
    ls = np.atleast_1d(gp.kernel_.k1.k2.length_scale)
    return acts, {"ard_state": ls[:-3].tolist(), "ard_action": ls[-3:].tolist()}


def train_sac(S_tr, A_tr, y_tr, S_ev, hidden, steps, seed, batch_size,
              stateless=False, lr=3e-4, init_alpha=0.2, device="cpu"):
    """조건 C 와 같은 학습 loop. 단 **early stopping 을 쓰지 않는다.**

    선택은 바깥의 OPE 기준이 한다. 안에서 val_critic_mse 로 또 고르면 우리가 고치려는
    바로 그 기준이 되살아난다.

    stateless=True 면 상태를 전부 0 으로 만든다. 네트워크 구조·학습 절차는 그대로 두고
    입력만 죽이는 것이라, 조건 C 와의 차이가 순수하게 **입력 효과**가 된다.
    """
    S_tr = np.zeros_like(S_tr) if stateless else S_tr
    S_ev_in = np.zeros_like(S_ev) if stateless else S_ev

    torch.manual_seed(seed)
    np.random.seed(seed)

    span = A_tr.max(0) - A_tr.min(0)
    lo = (A_tr.min(0) - 0.05 * span).astype(np.float32)
    hi = (A_tr.max(0) + 0.05 * span).astype(np.float32)

    # device 기본이 cpu 인 이유: 망이 작고(≤256) 배치가 16이라 Jetson GPU 에서는
    # 커널 실행 오버헤드가 연산을 압도한다. 실측 1000 step — h=32 GPU 40.7s / CPU 8.8s,
    # h=256 GPU 38.5s / CPU 31.0s. 폭이 뭐든 CPU 가 빠르다.
    agent = SACAgent(state_dim=S_tr.shape[1], action_dim=ACTION_DIM, hidden=hidden,
                     lr_actor=lr, lr_critic=lr, lr_alpha=lr, gamma=0.0, tau=0.005,
                     init_alpha=init_alpha, action_low=lo, action_high=hi,
                     device=device)

    n = len(y_tr)
    S32 = S_tr.astype(np.float32)
    A32 = A_tr.astype(np.float32)
    R32 = y_tr.astype(np.float32)
    dones = np.ones(n, dtype=bool)          # 밴딧: 1 trial = 1 transition, 항상 종료
    for _ in range(steps):
        i = np.random.randint(0, n, size=batch_size)
        agent.update({"states": S32[i], "actions": A32[i], "rewards": R32[i],
                      "next_states": S32[i], "dones": dones[i]}, batch_size)

    with torch.no_grad():
        s = torch.FloatTensor(S_ev_in.astype(np.float32)).to(agent.device)
        a = agent.actor.deterministic(s) * agent.action_scale + agent.action_bias
    return a.cpu().numpy().astype(np.float64), {}


# ══════════════════════════════════════════════════════════════════
# 3. OPE 채점 루프
# ══════════════════════════════════════════════════════════════════

def _row(name, out, verbose):
    if verbose:
        a = out["action_mean"]
        print(f"    {name:<26} r̂={out['ope_mean']:+7.3f} ±{out['ope_se']:.3f}  "
              f"|d_lat|̂={out['dlat_mean']*100:5.2f}cm   "
              f"dx={a[0]*100:+6.2f} dy={a[1]*100:+6.2f}cm dm={a[2]:+5.2f}kg")
    return out


def aggregate_sac_seeds(label, per_seed):
    """SAC 반복 seed를 평균하되 fold별 보상·횡편차를 모두 보존한다."""
    fold_scores = np.mean([p["fold_scores"] for p in per_seed], axis=0)
    dlat_folds = np.mean([p["dlat_folds"] for p in per_seed], axis=0)
    return {
        "name": label,
        "ope_mean": float(np.mean(fold_scores)),
        "ope_se": float(np.std(fold_scores, ddof=1) / np.sqrt(len(fold_scores))),
        "seed_sd": float(np.std([p["ope_mean"] for p in per_seed], ddof=1)
                         if len(per_seed) > 1 else 0.0),
        "action_mean": np.mean([p["action_mean"] for p in per_seed], axis=0).tolist(),
        "fold_scores": fold_scores.tolist(),
        "dlat_mean": float(np.mean(dlat_folds)),
        "dlat_folds": dlat_folds.tolist(),
        "extras": [],
    }


def score_cell(name, fitfn, S, A, y, folds, grid, make_judge, make_dlat=None,
               verbose=True):
    """fold 마다: 나머지로 학습 → fold 로만 적합한 독립 모형으로 채점.

    잣대는 둘이다. 조건 B(d_lat argmin)와 조건 C(보상 argmax)가 서로 다른 목적함수를
    풀고 있어서, 한 잣대만 쓰면 그 차이가 방법 차이로 오독된다.
      - r̂  : 보상. 행동비용까지 포함한 학습 목표
      - |d_lat|̂ : 횡편차만. 현장 평가에서 실제로 재는 값
    """
    scores, dlats, actions, extras = [], [], [], []
    for f in folds:
        tr = np.setdiff1d(np.arange(len(y)), f)
        judge = make_judge().fit(A[f], y[f])      # 정책이 못 본 데이터로만 적합
        acts, extra = fitfn(S[tr], A[tr], y[tr], grid, S[f], tr)
        scores.append(float(np.mean(judge.predict(acts))))
        if make_dlat is not None:
            dlats.append(float(np.mean(make_dlat(f).predict(acts))))
        actions.append(acts.mean(0))
        extras.append(extra)
    return _row(name, {
        "name": name,
        "ope_mean": float(np.mean(scores)),
        "ope_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
        "dlat_mean": float(np.mean(dlats)) if dlats else float("nan"),
        "dlat_folds": dlats,
        "action_mean": np.mean(actions, axis=0).tolist(),
        "action_sd": np.std(actions, axis=0).tolist(),
        "fold_scores": scores,
        "extras": extras,
    }, verbose)


def const_action_cell(name, a, S, A, y, folds, make_judge, make_dlat=None,
                      verbose=True):
    """고정 행동(무보정 등)을 같은 잣대로 채점한다."""
    scores, dlats = [], []
    for f in folds:
        scores.append(float(make_judge().fit(A[f], y[f]).predict(np.atleast_2d(a))[0]))
        if make_dlat is not None:
            dlats.append(float(make_dlat(f).predict(np.atleast_2d(a))[0]))
    return _row(name, {
        "name": name, "ope_mean": float(np.mean(scores)),
        "ope_se": float(np.std(scores, ddof=1) / np.sqrt(len(scores))),
        "dlat_mean": float(np.mean(dlats)) if dlats else float("nan"),
        "dlat_folds": dlats,
        "action_mean": list(map(float, a)), "action_sd": [0.0] * 3,
        "fold_scores": scores, "extras": []}, verbose)


# ══════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buffer", default=DEFAULT_BUFFER)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="fold 분할 seed")
    ap.add_argument("--seeds", type=int, default=3, help="SAC 학습 반복 seed 수")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=16, help="config 값과 맞춘다")
    ap.add_argument("--widths", default="16,32,64,128,256")
    ap.add_argument("--width-inputs", default="35D,3D",
                    help="폭 sweep 입력 모드(35D,3D). 경계 민감도는 35D만 사용")
    ap.add_argument("--width-only", action="store_true",
                    help="폭 sweep 결과만 저장하고 2x2 후속 셀은 생략")
    ap.add_argument("--drop-below", type=float, default=-5.0,
                    help="이보다 낮은 보상 표본 제외 (종료 페널티)")
    ap.add_argument("--skip-sac", action="store_true", help="GP 칸만 빠르게 확인")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.time()
    widths = [int(w) for w in args.widths.split(",")]
    width_inputs = [x.strip() for x in args.width_inputs.split(",") if x.strip()]
    if any(x not in ("35D", "3D") for x in width_inputs):
        ap.error("--width-inputs must contain only 35D and/or 3D")

    print("=" * 78)
    print("  밴딧 2x2 — 방법(GP/SAC) × 입력(3D/35D) + hold-out 보상모형 기반 폭 선택")
    print("=" * 78)

    S, A, R, DL, n_drop = load(args.buffer, args.drop_below)
    n = len(R)
    cc = const_cols(S)
    print(f"  [데이터] {args.buffer}")
    print(f"           n={n}  state={S.shape[1]}D (상수열 {len(cc)}개: {cc})  "
          f"reward [{R.min():.2f}, {R.max():.2f}]")
    print(f"           |d_lat| mean={DL.mean()*100:.2f}cm  std={DL.std()*100:.2f}cm")

    alpha_r, beta_r, resid = fit_reward_coeffs(A, R, DL)
    y_phys = R + beta_r * np.abs(A).sum(1)
    print(f"  [보상식] 역산 α={alpha_r:.3f} β={beta_r:.3f} (잔차 max {resid:.2e})")
    print(f"           행동비용 항 -β·Σ|a| ∈ [{(-beta_r*np.abs(A).sum(1)).min():.2f}, "
          f"{(-beta_r*np.abs(A).sum(1)).max():.2f}] — 보상 분산의 절반이고 이미 아는 값이라")
    print(f"           빼고 물리 성분 y = r + β·Σ|a| 만 회귀한다")

    # ── §1 진단: 입력별 설명력 ──────────────────────────────────
    print("\n" + "-" * 78)
    print("  §1  critic 에 넣는 입력이 보상을 설명하는가 (Ridge 선형, 5-fold)")
    print("-" * 78)
    print(f"    {'입력':<26} {'표본내':>8} {'CV(보상 r)':>11} {'CV(물리 y)':>11}")
    diag_sets = {
        "obs 32D (자세·관절)":        S[:, :OBS_DIM],
        "state 35D":                  S,
        "행동 3D":                    A,
        "dy 하나":                    A[:, [1]],
        "dy + dy² (V자)":             np.c_[A[:, 1], A[:, 1] ** 2],
        "state 35D + 행동 3D":        np.c_[S, A],
    }
    diag = {}
    for k, X in diag_sets.items():
        r2i = insample_r2(X, y_phys)
        r2r = cv_r2(X, R, args.folds, args.seed)
        r2y = cv_r2(X, y_phys, args.folds, args.seed)
        diag[k] = {"in_sample_phys": r2i, "cv_reward": r2r, "cv_phys": r2y}
        flag = "  ← 표본 밖에선 평균만 못하다" if r2y < 0 else ""
        print(f"    {k:<26} {r2i:>8.3f} {r2r:>11.3f} {r2y:>11.3f}{flag}")

    # ── §2 기준자 선정 ─────────────────────────────────────────
    print("\n" + "-" * 78)
    print("  §2  기준자 선정 — 물리 성분 y 의 CV R² 만 보고, 정책 결과는 보지 않는다")
    print("-" * 78)
    print(f"    {'후보 모형족 (2차)':<20} {'CV R² (물리 y)':>15}")
    cand = {}
    for k, feat in EVALUATORS.items():
        cand[k] = cv_r2(feat(A), y_phys, args.folds, args.seed)
        print(f"    {k:<20} {cand[k]:>15.3f}")
    eval_name = max(cand, key=cand.get)
    eval_feat = EVALUATORS[eval_name]
    print(f"\n    → 채택: '{eval_name}' (CV R² = {cand[eval_name]:.3f})")
    print("      선정 근거는 물리 성분의 표본 밖 설명력뿐이다. 어떤 정책의 점수도 보지")
    print("      않았고, 평가 대상인 MLP critic 과 모형족이 다르다 — 두 조건이 편향을 막는다.")

    def make_judge():
        return Judge(eval_feat, beta_r)

    def make_dlat(f):
        """held-out fold 로만 적합한 |d_lat| 모형. 보상 기준자와 같은 원칙이다."""
        return DLatModel(eval_feat).fit(A[f], DL[f])

    grid = action_grid(A)
    oracle = make_judge().fit(A, R)
    a_star, r_star = oracle.argopt(grid)
    dl_oracle = DLatModel(eval_feat).fit(A, DL)
    print(f"\n    전량 적합 최적점 (오라클, 참고용): dx={a_star[0]*100:+.2f}cm "
          f"dy={a_star[1]*100:+.2f}cm dm={a_star[2]:+.2f}kg  r̂={r_star:+.3f}")
    print(f"    같은 점의 |d_lat| 예측 = {float(dl_oracle.predict(a_star)[0])*100:.2f}cm "
          f"(무보정 a=0: {float(dl_oracle.predict(np.zeros(3))[0])*100:.2f}cm)")

    folds = kfold_idx(n, args.folds, args.seed)

    # ── §3 폭 선택 ─────────────────────────────────────────────
    results = {"diag": diag, "evaluator": {"name": eval_name, "cv_r2": cand},
               "oracle": {"action": a_star.tolist(), "reward": r_star},
               "width_sweep": {}, "cells": {}}

    best_w = {"35D": 128, "3D": 128}
    if not args.skip_sac:
        print("\n" + "-" * 78)
        print(f"  §3  SAC 폭 선택 — hold-out 보상모형 채점 ({args.folds}-fold × "
              f"{args.seeds} seed, {args.steps} step, early stop 없음)")
        print("-" * 78)
        def sac_cell(label, h, stateless):
            """seed 를 평균낸다. fold 축은 살려 둔다 — 아래 짝지은 비교에 쓴다."""
            per = [score_cell(
                label,
                lambda St, At, yt, g, Se, tr, _h=h, _sd=sd, _sl=stateless:
                    train_sac(St, At, yt, Se, _h, args.steps,
                              args.seed * 100 + _sd, args.batch_size, stateless=_sl),
                S, A, R, folds, grid, make_judge, make_dlat, verbose=False)
                for sd in range(args.seeds)]
            return aggregate_sac_seeds(label, per)

        for tag, stateless in (("35D", False), ("3D", True)):
            if tag not in width_inputs:
                continue
            print(f"\n    입력 {tag}{' (상태 0 — 지문 우회로 차단)' if stateless else ''}:")
            for h in widths:
                c = sac_cell(f"hidden={h}", h, stateless)
                a = c["action_mean"]
                print(f"      hidden={h:<4} OPE={c['ope_mean']:+7.3f} "
                      f"(fold ±{c['ope_se']:.3f}, seed ±{c['seed_sd']:.3f})   "
                      f"dy={a[1]*100:+6.2f}cm   "
                      f"|d_lat|̂={float(dl_oracle.predict(a)[0])*100:5.2f}cm")
                results["width_sweep"].setdefault(tag, {})[h] = c
            best_w[tag] = max(results["width_sweep"][tag],
                              key=lambda h: results["width_sweep"][tag][h]["ope_mean"])
            print(f"      → 선택된 폭: {best_w[tag]}  "
                  f"(config 의 사전 설계 의도값 128, train.py 기본 256)")

    if args.width_only:
        os.makedirs(OUT_DIR, exist_ok=True)
        out = args.out or os.path.join(
            OUT_DIR, f"bandit_width_boundary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        with open(out, "w") as f:
            json.dump({"args": vars(args), "buffer": args.buffer, "n": n,
                       "n_dropped": n_drop, "results": results}, f,
                      indent=2, ensure_ascii=False)
        print(f"\n  [저장] {out}")
        print(f"  [경과] {time.time() - t0:.0f}s")
        return

    # ── §4 2x2 ────────────────────────────────────────────────
    print("\n" + "-" * 78)
    print("  §4  2x2 — 방법 × 입력")
    print("-" * 78)
    cells = {}
    cells["GP-3D (보상 목적)"] = score_cell("GP-3D (보상 목적)", fit_gp3,
                                            S, A, R, folds, grid, make_judge, make_dlat)
    cells["GP-3D (d_lat, 배포 B)"] = score_cell(
        "GP-3D (d_lat, 배포 B)", make_fit_gp3_dlat(DL),
        S, A, R, folds, grid, make_judge, make_dlat)
    cells["GP-35D (신설)"] = score_cell("GP-35D (신설)", fit_gp35,
                                        S, A, R, folds, grid, make_judge, make_dlat)
    if not args.skip_sac:
        for tag, stateless in (("3D", True), ("35D", False)):
            h = best_w[tag]
            label = (f"SAC-무상태 h={h}" if stateless else f"SAC-35D (조건 C) h={h}")
            c = sac_cell(label, h, stateless)
            a = c["action_mean"]
            print(f"    {label:<26} OPE={c['ope_mean']:+7.3f} ±{c['ope_se']:.3f}   "
                  f"dx={a[0]*100:+6.2f}cm dy={a[1]*100:+6.2f}cm dm={a[2]:+5.2f}kg")
            cells[label] = c
        # config 의 사전 문서화된 설계 의도값(128)과 train.py 기본값(256)도 나란히 남긴다
        for h in (128, 256):
            if h in results.get("width_sweep", {}).get("35D", {}):
                cells[f"SAC-35D h={h} (참고)"] = results["width_sweep"]["35D"][h]
    cells["무보정 (조건 A)"] = const_action_cell("무보정 (조건 A)", np.zeros(3),
                                                 S, A, R, folds, make_judge, make_dlat)
    cells["RSM 2차 (참고·유리)"] = score_cell("RSM 2차 (참고·유리)",
                                              make_fit_rsm(eval_feat),
                                              S, A, R, folds, grid, make_judge, make_dlat)
    cells["오라클 (상한, 참고)"] = const_action_cell("오라클 (상한, 참고)", a_star,
                                                     S, A, R, folds, make_judge, make_dlat)
    results["cells"] = cells

    # ── §4b 짝지은 비교 ────────────────────────────────────────
    # 같은 fold 를 같은 기준자가 채점하므로 fold 효과가 공통이다. 짝지어 빼면 그
    # 공통 성분이 소거돼 검정력이 크게 오른다 (독립 SE 로 보면 전부 겹쳐 보인다).
    print("\n" + "-" * 78)
    print("  §4b 무보정(조건 A) 대비 짝지은 차이 — fold 를 짝지어 뺀다")
    print("-" * 78)
    base = np.array(cells["무보정 (조건 A)"]["fold_scores"])
    base_dl = np.array(cells["무보정 (조건 A)"]["dlat_folds"])
    print(f"    {'조건':<26} {'Δ보상':>8} {'t':>6}  판정      "
          f"{'Δ|d_lat|':>9} {'t':>6}  판정")
    for k, c in cells.items():
        if k == "무보정 (조건 A)":
            continue
        row = f"    {k:<26}"
        for d, lower_is_better in ((np.array(c["fold_scores"]) - base, False),
                                   (np.array(c["dlat_folds"]) - base_dl, True)):
            m = float(d.mean())
            se = float(d.std(ddof=1) / np.sqrt(len(d)))
            t = m / se if se > 1e-12 else float("nan")
            good = (-t if lower_is_better else t)
            mark = ("개선" if good > 2.5 else "악화" if good < -2.5 else "구별안됨")
            scale = 100.0 if lower_is_better else 1.0
            row += f" {m*scale:+8.3f} {t:>6.1f}  {mark:<8}"
            if not lower_is_better:
                c["paired_delta"], c["paired_se"], c["paired_t"] = m, se, t
            else:
                c["paired_dlat_delta_cm"], c["paired_dlat_t"] = m * 100, t
        print(row)
    print("    (|t|>2.5 를 눈금으로 쓴다. fold 5개면 자유도 4, t.975≈2.78 — "
          "엄밀한 검정이 아니라 크기 감각용이다)")

    # ── §5 GP-35D ARD ─────────────────────────────────────────
    print("\n" + "-" * 78)
    print("  §5  GP-35D 의 ARD length scale — 상태 차원이 실제로 꺼지는가")
    print("-" * 78)
    ex = [e for e in cells["GP-35D (신설)"]["extras"] if e]
    if ex:
        st = np.array([e["ard_state"] for e in ex])
        ac = np.array([e["ard_action"] for e in ex])
        print(f"    상태 32D  : 중앙값 {np.median(st):7.2f}  "
              f"[{st.min():.2f}, {st.max():.2f}]   (길수록 둔감)")
        for j, nm in enumerate(ACT_NAMES):
            print(f"    행동 {nm:<5}: 중앙값 {np.median(ac[:, j]):7.2f}")
        ratio = np.median(st) / max(np.median(ac), 1e-9)
        print(f"\n    상태/행동 length scale 비 = {ratio:.1f}배 "
              f"→ {'상태를 껐다' if ratio > 3 else '상태를 쓰고 있다'}")

    # ── 저장 ──────────────────────────────────────────────────
    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(OUT_DIR, f"bandit_2x2_{stamp}.json")
    with open(out, "w") as f:
        json.dump({"args": vars(args), "buffer": args.buffer, "n": n,
                   "n_dropped": n_drop, "results": results}, f,
                  indent=2, ensure_ascii=False)
    print(f"\n  [저장] {out}")
    print(f"  [경과] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
