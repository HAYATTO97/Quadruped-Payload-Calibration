#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R120 P(0–71) GP 민감도 모형 — B/A3 와 같은 정보 경계에서 GP 고정값을 계산한다.

사전등록(`phase1_r120_prereg_20260825.md` §2) 은 GP(RBF+white) 를 **민감도 분석 전용, 승격 경로 없음**
으로 둔다. 이 도구는 그 계약 안에서 다음만 보고한다 (주 모형 B 는 건드리지 않는다):

  1. 비교 가능 단면: x=0 · mass=8 · centered_trial=0 에서 y∈[−0.06,+0.06] 의
       (a) GP signed-bias 영점  = argmin |GP 평균 signed_bias(y)|       ← A3 와 직접 비교되는 값
       (b) GP 절대오차 최적점    = |signed_bias| 를 별도 응답으로 적합한 GP 평균의 argmin
  2. 전체 3D 진단: (x, y, mass) 를 동결 R120 행동 상자(x±0.04, y±0.06, mass 8±2) 위에서 같은 두 목적으로.
       경계 도달, 길이척도, "예측이 구별되지 않는 점들의 범위" 를 함께 낸다. 배포 권고는 하지 않는다.
  3. 불확실성: case-bootstrap 의 단면 영점 분포, 최적화 시작점 민감도, 수렴 경고.
  4. A3(REC72-all root) 와의 차이(mm), 사전등록 10 mm 분리 플래그, A3 bootstrap SD(≈3 mm) 대비.

자료 조립은 `tools/recover_p_bias.py` 와 **같은 함수·같은 규칙**(원장 commanded 설명변수, raw frame
재구성 bias_all, P 위치 0–71) 이며, 조립 직후 주 모형 y* 가 REC72-all 값을 재현하는지 gate 로 확인한다.
원본은 읽기만 한다. 산출물은 저장소 results/ 아래 새 파일이다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, ROOT)

import recover_p_bias as RPB  # noqa: E402  (자료 조립 함수 재사용 — 정보 경계 동일성 보장)
from payload_rl.offline_selection import (B_BOX, B_MASS_REF, R120_N,  # noqa: E402
                                          b_minimizer, fit_b_response,
                                          time_ordered_split)

TOOL_VERSION = "fit_r120_gp_sensitivity/1.2.0"   # 1.1: 동치 문구 제거(F1)·3D argmin 불확실성(F2); 1.2: posterior 표본 argmin 제거(WhiteKernel 잡음 포함 → 무효)
A3_Y_STAR_M = -0.028326276743070686          # REC72-all root (p_bias_recovered.json)
A3_BOOT_SD_M = 0.003                          # 08-31 결정 기록: y* bootstrap SD 2.95~3.04 mm
PREREG_SEPARATION_M = 0.01                    # 사전등록 §2: 최소점 >= 0.01 m 갈리면 명시
X_BOX = (-0.04, 0.04)
MASS_BOX = (B_MASS_REF - 2.0, B_MASS_REF + 2.0)
Y_GRID_STEP = 1e-4
X_GRID_STEP = 0.005
Y3_GRID_STEP = 0.0025
MASS_GRID_STEP = 0.25


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── 자료 조립 (recover_p_bias.main 의 P 블록과 동일) ─────────────────────────────
def assemble_p_rows(session_root: str, manifest_path: str, expect_sha: str) -> tuple[list[dict], dict]:
    manifest, manifest_sha, resolved = RPB.resolve_manifest(session_root, manifest_path, expect_sha)
    paths = resolved["resolved"]
    with open(paths["meta"], encoding="utf-8") as fh:
        meta = json.load(fh)
    contract = meta.get("contract") if isinstance(meta.get("contract"), dict) else {}
    limit = RPB.fnum(contract.get("max_d_lateral_m", meta.get("max_d_lateral_m")))
    if not math.isfinite(limit) or limit <= 0:
        RPB.die("meta.json 에 유효한 max_d_lateral_m 이 없다")
    retained, _ledger_all = RPB.load_ledger(paths["ledger"])
    led_uid = [int(r["trial_uid"]) for r in retained]
    stats_all = RPB.load_stats(paths["stats"])
    by_uid = {int(r["trial_uid"]): r for r in stats_all}
    stats = [by_uid[u] for u in led_uid]
    split = time_ordered_split(R120_N)
    p_pos = [int(i) for i in split.P]
    p_uid = [led_uid[i] for i in p_pos]
    frames = RPB.load_frames(paths["frames"], set(p_uid))
    rows: list[dict] = []
    origin = (R120_N - 1) / 2.0
    scale = float(np.std(np.arange(R120_N)))
    for pos, uid in zip(p_pos, p_uid):
        cmd = np.asarray(retained[pos].get("commanded", retained[pos].get("requested")), dtype=float)
        rec = RPB.reconstruct(frames.get(uid, []), limit)
        if rec["n_frames"] < RPB.MIN_FRAMES:
            RPB.die(f"uid={uid} forward 프레임 {rec['n_frames']} < {RPB.MIN_FRAMES}")
        rows.append({
            "p_index": pos, "trial_uid": uid, "reason": str(stats[pos]["reason"]).strip(),
            "offset_x": float(cmd[0]), "offset_y": float(cmd[1]),
            "mass": float(cmd[2]) + B_MASS_REF,
            "ct": (float(pos) - origin) / scale,
            "bias_all": float(rec["bias"]),
            "stats_bias": RPB.fnum(stats[pos]["d_lat_bias"]),
        })
    prov = {
        "session_root": os.path.realpath(session_root),
        "input_manifest": {"path": os.path.realpath(manifest_path), "sha256": manifest_sha},
        "inputs_sha256": {k: (sha256_file(v) if isinstance(v, str) else [sha256_file(p) for p in v])
                          for k, v in paths.items()},
        "max_d_lateral_m": limit,
        "p_trial_uids": p_uid,
    }
    return rows, prov


def gate_reproduce_a3(rows: list[dict]) -> dict:
    """조립된 72행으로 주 모형 y* 가 REC72-all 값을 재현해야 GP 로 넘어간다."""
    fit = fit_b_response([r["offset_y"] for r in rows], [r["offset_x"] for r in rows],
                         [r["mass"] for r in rows], [r["ct"] for r in rows],
                         [r["bias_all"] for r in rows])
    if not fit.available:
        RPB.die(f"주 모형 적합 불가: {fit.reason}")
    a, b, c = fit.quadratic_at_ref()
    best = b_minimizer(a, b, c)
    y_star = float(best["y"])
    ok = abs(y_star - A3_Y_STAR_M) < 1e-9
    if not ok:
        RPB.die(f"REC72-all 재현 실패: y*={y_star:.12f} vs {A3_Y_STAR_M:.12f} — 자료 조립이 다르다")
    return {"y_star_m": y_star, "matches_a3": ok, "kind": best["kind"], "n": len(rows)}


# ── GP ───────────────────────────────────────────────────────────────────────
class Standardizer:
    def __init__(self, X: np.ndarray):
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0, ddof=0)
        self.sd[self.sd == 0] = 1.0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mu) / self.sd


def make_gp(n_features: int, n_restarts: int, random_state: int):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2))
              + WhiteKernel(noise_level=0.5, noise_level_bounds=(1e-5, 1e1)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                    n_restarts_optimizer=n_restarts, random_state=random_state)


def fit_gp(X: np.ndarray, y: np.ndarray, n_restarts: int, random_state: int):
    gp = make_gp(X.shape[1], n_restarts, random_state)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gp.fit(X, y)
        msgs = sorted({str(x.message)[:120] for x in w})
    return gp, msgs


def kernel_summary(gp, std: Standardizer, names: list[str]) -> dict:
    k = gp.kernel_
    ls_std = np.atleast_1d(k.k1.k2.length_scale)
    return {
        "length_scale_standardized": [float(v) for v in ls_std],
        "length_scale_raw_units": {n: float(v * s) for n, v, s in zip(names, ls_std, std.sd)},
        "signal_variance_std": float(k.k1.k1.constant_value),
        "noise_level_std": float(k.k2.noise_level),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "length_scale_at_bound": [bool(v <= 1e-2 * 1.001 or v >= 1e2 * 0.999) for v in ls_std],
    }


def slice_grid() -> np.ndarray:
    n = int(round((B_BOX[1] - B_BOX[0]) / Y_GRID_STEP)) + 1
    return np.linspace(B_BOX[0], B_BOX[1], n)


def slice_features(ys: np.ndarray) -> np.ndarray:
    return np.column_stack([ys, np.zeros_like(ys), np.full_like(ys, B_MASS_REF), np.zeros_like(ys)])


def analyze_slice(gp_signed, gp_abs, std: Standardizer) -> dict:
    ys = slice_grid()
    F = std(slice_features(ys))
    mu, sd = gp_signed.predict(F, return_std=True)
    i0 = int(np.argmin(np.abs(mu)))
    sign = np.sign(mu)
    roots = [float(0.5 * (ys[i] + ys[i + 1])) for i in range(len(ys) - 1)
             if sign[i] != 0 and sign[i + 1] != 0 and sign[i] != sign[i + 1]]
    out = {
        "grid": {"y_min": B_BOX[0], "y_max": B_BOX[1], "step_m": Y_GRID_STEP, "n": int(len(ys))},
        "signed_zero": {
            "y_m": float(ys[i0]), "gp_mean_at_y_m": float(mu[i0]), "gp_sd_at_y_m": float(sd[i0]),
            "boundary_hit": bool(i0 in (0, len(ys) - 1)),
            "sign_change_roots_m": roots, "n_roots": len(roots),
            "rule": "argmin |GP mean signed_bias| on grid; roots = sign changes (ties → smallest |mean|, first index)",
        },
        "signed_mean_at_a3_m": float(gp_signed.predict(std(slice_features(np.array([A3_Y_STAR_M]))))[0]),
        "signed_mean_at_endpoints_m": {"y=-0.06": float(mu[0]), "y=+0.06": float(mu[-1])},
    }
    if gp_abs is not None:
        mu_a, sd_a = gp_abs.predict(F, return_std=True)
        ia = int(np.argmin(mu_a))
        # 예측 |bias| 가 최솟값 + 1 SD 안에 드는 y 구간 (구별 불가 폭)
        within = ys[mu_a <= mu_a[ia] + sd_a[ia]]
        out["abs_optimum"] = {
            "y_m": float(ys[ia]), "gp_mean_abs_at_y_m": float(mu_a[ia]), "gp_sd_at_y_m": float(sd_a[ia]),
            "boundary_hit": bool(ia in (0, len(ys) - 1)),
            "indistinguishable_y_range_m": [float(within.min()), float(within.max())],
            "rule": "argmin GP mean of |signed_bias| on grid; range = y with mean <= min + 1 posterior SD "
                    "(descriptive heuristic — NOT a confidence/credible region)",
        }
    return out


def analyze_full3d(gp_signed, gp_abs, std: Standardizer) -> dict:
    xs = np.arange(X_BOX[0], X_BOX[1] + 1e-12, X_GRID_STEP)
    ys = np.arange(B_BOX[0], B_BOX[1] + 1e-12, Y3_GRID_STEP)
    ms = np.arange(MASS_BOX[0], MASS_BOX[1] + 1e-12, MASS_GRID_STEP)
    G = np.array(np.meshgrid(ys, xs, ms, indexing="ij")).reshape(3, -1).T   # (y, x, mass)
    F = std(np.column_stack([G, np.zeros(len(G))]))

    def edge(v, lo, hi, step):
        return bool(abs(v - lo) < step / 2 or abs(v - hi) < step / 2)

    def summarize(mu, sd, label):
        i = int(np.argmin(mu))
        near = G[mu <= mu[i] + sd[i]]
        return {
            "objective": label,
            "point": {"y_m": float(G[i, 0]), "x_m": float(G[i, 1]), "mass_kg": float(G[i, 2])},
            "value": float(mu[i]), "sd": float(sd[i]),
            "boundary_hit": {"y": edge(G[i, 0], *B_BOX, Y3_GRID_STEP), "x": edge(G[i, 1], *X_BOX, X_GRID_STEP),
                             "mass": edge(G[i, 2], *MASS_BOX, MASS_GRID_STEP)},
            "indistinguishable_set": {
                "n_points": int(len(near)), "of": int(len(G)),
                "y_range_m": [float(near[:, 0].min()), float(near[:, 0].max())],
                "x_range_m": [float(near[:, 1].min()), float(near[:, 1].max())],
                "mass_range_kg": [float(near[:, 2].min()), float(near[:, 2].max())],
                "rule": "grid points with objective <= min + 1 posterior SD at the argmin "
                        "(descriptive heuristic — NOT a confidence/credible region)",
            },
        }

    mu, sd = gp_signed.predict(F, return_std=True)
    out = {"grid": {"x": [X_BOX[0], X_BOX[1], X_GRID_STEP, int(len(xs))],
                    "y": [B_BOX[0], B_BOX[1], Y3_GRID_STEP, int(len(ys))],
                    "mass": [MASS_BOX[0], MASS_BOX[1], MASS_GRID_STEP, int(len(ms))], "n": int(len(G))},
           "signed_zero": summarize(np.abs(mu), sd, "argmin |GP mean signed_bias| over 3D box")}
    out["signed_zero"]["nonunique_note"] = (
        "signed-bias 영점 집합은 3D 상자 안의 **면**(codimension 1)이라 단일 argmin 은 의미가 없다. "
        "점 대신 (x, mass) 격자마다 y 영점을 구한 zero-surface 요약을 함께 보고한다.")
    # zero-surface: 각 (x, mass) 에서 y 영점(부호 변화) — 면의 y 범위와 x/mass 의존성
    zs = []
    for xv in xs:
        for mv in ms:
            Fl = std(np.column_stack([ys, np.full_like(ys, xv), np.full_like(ys, mv), np.zeros_like(ys)]))
            m1 = gp_signed.predict(Fl)
            s = np.sign(m1)
            roots = [0.5 * (ys[i] + ys[i + 1]) for i in range(len(ys) - 1) if s[i] * s[i + 1] < 0]
            zs.append({"x": float(xv), "mass": float(mv), "y_roots": [float(r) for r in roots]})
    y_all = [r for z in zs for r in z["y_roots"]]
    out["signed_zero_surface"] = {
        "n_xm_cells": len(zs), "cells_with_root": int(sum(1 for z in zs if z["y_roots"])),
        "cells_with_multiple_roots": int(sum(1 for z in zs if len(z["y_roots"]) > 1)),
        "y_root_range_m": [float(min(y_all)), float(max(y_all))] if y_all else None,
        "y_root_at_x0_mass8_m": next((z["y_roots"] for z in zs if abs(z["x"]) < 1e-9 and abs(z["mass"] - B_MASS_REF) < 1e-9), None),
        "rule": "for each (x, mass) grid cell, sign changes of GP mean signed_bias along y (y step %.4f m)" % Y3_GRID_STEP,
    }
    # 단면 대비 이득: 3D 최적점의 예측 |signed| vs 단면 영점의 예측 |signed| (둘 다 ~0 이면 이득 없음)
    if gp_abs is not None:
        mu_a, sd_a = gp_abs.predict(F, return_std=True)
        out["abs_optimum"] = summarize(mu_a, sd_a, "argmin GP mean |signed_bias| over 3D box")
        Fs = std(slice_features(slice_grid()))
        ms_slice = gp_abs.predict(Fs)
        out["abs_gain_3d_vs_slice"] = {
            "slice_min_pred_abs_m": float(ms_slice.min()),
            "full3d_min_pred_abs_m": float(mu_a.min()),
            "gain_m": float(ms_slice.min() - mu_a.min()),
            "gain_vs_posterior_sd": float((ms_slice.min() - mu_a.min()) / max(sd_a[int(np.argmin(mu_a))], 1e-12)),
            "note": "gain < 1 posterior SD 이면 x/mass 허용의 개선은 자료로 구별되지 않는다",
        }
    return out


def bootstrap_slice_zero(X: np.ndarray, y: np.ndarray, std: Standardizer, n_boot: int, seed: int,
                         n_restarts: int) -> dict:
    rng = np.random.default_rng(seed)
    ys = slice_grid()
    F = std(slice_features(ys))
    zeros, hits, fails = [], 0, 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gp = make_gp(X.shape[1], n_restarts, 0).fit(X[idx], y[idx])
            mu = gp.predict(F)
            i0 = int(np.argmin(np.abs(mu)))
            zeros.append(float(ys[i0]))
            hits += int(i0 in (0, len(ys) - 1))
        except Exception:
            fails += 1
    z = np.asarray(zeros)
    return {"n_boot": n_boot, "n_ok": int(len(z)), "n_fail": fails, "seed": seed,
            "resample": "case bootstrap of 72 P rows, GP refit per resample (n_restarts=%d)" % n_restarts,
            "y_zero_mean_m": float(z.mean()), "y_zero_sd_m": float(z.std(ddof=1)),
            "y_zero_pct_2p5_97p5_m": [float(np.percentile(z, 2.5)), float(np.percentile(z, 97.5))],
            "boundary_hit_rate": hits / max(len(z), 1),
            "frac_within_10mm_of_a3": float(np.mean(np.abs(z - A3_Y_STAR_M) <= PREREG_SEPARATION_M))}


def _coarse3d_grid() -> np.ndarray:
    xs = np.arange(X_BOX[0], X_BOX[1] + 1e-12, 0.01)
    ys = np.arange(B_BOX[0], B_BOX[1] + 1e-12, 0.005)
    ms = np.arange(MASS_BOX[0], MASS_BOX[1] + 1e-12, 0.5)
    return np.array(np.meshgrid(ys, xs, ms, indexing="ij")).reshape(3, -1).T   # (y, x, mass)


def _argmin_stats(P: np.ndarray, label: str) -> dict:
    """argmin 표본 (n,3)=(y,x,mass) 의 주변 분포·경계 도달률."""
    def edge_rate(v, lo, hi, tol):
        return float(np.mean((np.abs(v - lo) < tol) | (np.abs(v - hi) < tol)))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 50)), float(np.percentile(v, 97.5))]
    return {
        "label": label, "n": int(len(P)),
        "y_m_pct_2p5_50_97p5": q(P[:, 0]), "x_m_pct_2p5_50_97p5": q(P[:, 1]), "mass_kg_pct_2p5_50_97p5": q(P[:, 2]),
        "y_sd_m": float(P[:, 0].std(ddof=1)), "x_sd_m": float(P[:, 1].std(ddof=1)), "mass_sd_kg": float(P[:, 2].std(ddof=1)),
        "boundary_hit_rate": {"y": edge_rate(P[:, 0], *B_BOX, 2.5e-3), "x": edge_rate(P[:, 1], *X_BOX, 5e-3),
                              "mass": edge_rate(P[:, 2], *MASS_BOX, 0.25)},
    }


def full3d_argmin_uncertainty(X: np.ndarray, b: np.ndarray, std: Standardizer, n_boot: int,
                              seed: int, n_restarts: int) -> dict:
    """요청 항목(02:31 #4): 3D 최적점의 argmin 분포 = **case-bootstrap GP 재적합 argmin 만**.

    목적은 |signed_bias| GP 평균(점 목적으로 잘 정의됨). signed-bias 영점은 면이라 argmin 분포를 정의하지
    않는다(대신 zero-surface 요약). posterior 함수 표본 argmin 은 **계산하지 않는다** — sklearn 의 예측 공분산
    (`sample_y`/`predict(return_cov)`) 은 WhiteKernel 관측잡음을 새 점에도 더하므로 수천 격자점의 독립 잡음
    실현 중 극값을 argmin 으로 뽑게 되어 잠재함수 최적점 분포가 아니다(Codex 02:52). 잠재함수 공분산을 따로
    구성해야 하는데 현 질문에는 불필요하다."""
    G = _coarse3d_grid()
    F = std(np.column_stack([G, np.zeros(len(G))]))
    rng = np.random.default_rng(seed)
    boots, fails = [], 0
    for _ in range(n_boot):
        idx = rng.integers(0, len(b), len(b))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g = make_gp(X.shape[1], n_restarts, 0).fit(X[idx], np.abs(b[idx]))
            boots.append(G[int(np.argmin(g.predict(F)))])
        except Exception:
            fails += 1
    return {
        "objective": "GP mean of |signed_bias| (point objective); signed-zero has no argmin (surface)",
        "grid": {"x_step": 0.01, "y_step": 0.005, "mass_step": 0.5, "n": int(len(G))},
        "bootstrap_argmin": dict(_argmin_stats(np.asarray(boots), "case-bootstrap refit argmin"), n_fail=fails,
                                 n_restarts=n_restarts),
        "latent_posterior_argmin": {"computed": False,
                                    "reason": "predictive covariance includes WhiteKernel observation noise at new points; "
                                              "argmin over noisy grid samples is not a latent-function optimum. Not needed for this question."},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-root", required=True)
    ap.add_argument("--manifest", required=True, help="p_bias_recovery input_manifest.json (pinned)")
    ap.add_argument("--expect-manifest-sha256", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-restarts", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--boot-restarts", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260904)
    args = ap.parse_args()
    if os.path.realpath(args.out).startswith(os.path.realpath(args.session_root)):
        RPB.die("--out 이 실험 원본 트리 안이다 — 저장소 results/ 아래에 쓴다")
    if os.path.exists(args.out):
        RPB.die(f"--out 이 이미 있다 (덮어쓰지 않는다): {args.out}")

    t0 = time.time()
    rows, prov = assemble_p_rows(args.session_root, args.manifest, args.expect_manifest_sha256)
    gate = gate_reproduce_a3(rows)
    print(f"[gate] P={gate['n']}행  주 모형 y*={gate['y_star_m']*1000:+.3f} mm  REC72-all 재현={gate['matches_a3']}")

    names = ["y", "x", "mass", "centered_trial"]
    Xraw = np.array([[r["offset_y"], r["offset_x"], r["mass"], r["ct"]] for r in rows])
    b = np.array([r["bias_all"] for r in rows])
    std = Standardizer(Xraw)
    X = std(Xraw)

    gp_s, warn_s = fit_gp(X, b, args.n_restarts, 0)
    gp_a, warn_a = fit_gp(X, np.abs(b), args.n_restarts, 0)
    ks, ka = kernel_summary(gp_s, std, names), kernel_summary(gp_a, std, names)
    print(f"[gp signed] ls(raw) y={ks['length_scale_raw_units']['y']:.4f} m  x={ks['length_scale_raw_units']['x']:.4f} m  "
          f"mass={ks['length_scale_raw_units']['mass']:.2f} kg  ct={ks['length_scale_raw_units']['centered_trial']:.2f}  "
          f"noise(std)={ks['noise_level_std']:.3f}  LML={ks['log_marginal_likelihood']:.2f}")

    sl = analyze_slice(gp_s, gp_a, std)
    f3 = analyze_full3d(gp_s, gp_a, std)

    # 시작점 민감도: random_state 를 바꿔 재적합 → 단면 영점 변화
    starts = []
    for rs in (1, 2, 3, 4):
        g, _ = fit_gp(X, b, max(args.n_restarts // 4, 2), rs)
        mu = g.predict(std(slice_features(slice_grid())))
        starts.append(float(slice_grid()[int(np.argmin(np.abs(mu)))]))
    boot = bootstrap_slice_zero(X, b, std, args.n_boot, args.seed, args.boot_restarts)
    f3["uncertainty"] = full3d_argmin_uncertainty(X, b, std, args.n_boot, args.seed + 1, args.boot_restarts)

    y_gp = sl["signed_zero"]["y_m"]
    diff = y_gp - A3_Y_STAR_M
    cmp = {
        "a3_y_star_m": A3_Y_STAR_M, "gp_signed_zero_y_m": y_gp,
        "signed_diff_mm": diff * 1000, "abs_diff_mm": abs(diff) * 1000,
        "exceeds_prereg_10mm": bool(abs(diff) >= PREREG_SEPARATION_M),
        "exceeds_a3_boot_sd_3mm": bool(abs(diff) > A3_BOOT_SD_M),
        "gp_boot_sd_mm": boot["y_zero_sd_m"] * 1000,
        "a3_within_gp_boot_95pct": bool(boot["y_zero_pct_2p5_97p5_m"][0] <= A3_Y_STAR_M <= boot["y_zero_pct_2p5_97p5_m"][1]),
        "abs_optimum_y_m": sl.get("abs_optimum", {}).get("y_m"),
        "abs_optimum_diff_from_a3_mm": ((sl["abs_optimum"]["y_m"] - A3_Y_STAR_M) * 1000) if "abs_optimum" in sl else None,
    }
    distinct = cmp["exceeds_prereg_10mm"]
    weak = boot["y_zero_sd_m"] > PREREG_SEPARATION_M
    if distinct and not weak:
        conclusion = ("GP signed-bias 영점의 공칭값이 A3 와 사전등록 보고 문턱(10 mm) 이상 갈리고 bootstrap SD 도 10 mm 미만이다 — "
                      "별도 물리 팔 제안을 검토할 근거가 있다(승격 아님)")
    else:
        conclusion = (f"공칭 GP 영점과 A3 는 {abs(diff)*1000:.1f} mm 차이지만 GP 영점은 약식별이다(bootstrap SD {boot['y_zero_sd_m']*1000:.1f} mm, "
                      f"A3 ±10 mm 안 비율 {boot['frac_within_10mm_of_a3']*100:.0f}%). 이 적합은 안정적이고 방어 가능하게 구별되는 GP 고정 후보를 "
                      "내지 못한다. 10 mm 는 사전등록 **보고** 문턱이지 동치 검정이 아니므로 A3 와의 동일성·동치성은 확립되지 않았다.")

    out = {
        "tool": TOOL_VERSION, "tool_source_sha256": sha256_file(os.path.abspath(__file__)),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__,
                    "sklearn": __import__("sklearn").__version__, "executable": sys.executable},
        "command": " ".join([sys.executable] + sys.argv),
        "prereg": {"path": "results/payload_rl/docs/phase1_r120_prereg_20260825.md",
                   "role": "GP(RBF+white) = 민감도 전용, 승격 경로 없음; 최소점 >= 0.01 m 갈리면 명시"},
        "provenance": prov,
        "information_boundary": {"rows": "P only (positions 0-71)", "explanatory": "ledger commanded (x, y, mass-8 → mass)",
                                 "response": "raw-frame reconstructed signed bias (bias_all, == REC72-all)",
                                 "time_covariate": "centered_trial = (p_index - 59.5)/std(0..119)",
                                 "S_H_used": False},
        "gate_reproduce_rec72_all": gate,
        "gp_spec": {"features": names, "standardization": "z-score on P (mu, sd per feature)",
                    "kernel": "ConstantKernel(1,(1e-3,1e3)) * RBF(ARD, ls bounds (1e-2,1e2) standardized) + WhiteKernel(0.5,(1e-5,1e1))",
                    "normalize_y": True, "optimizer": "L-BFGS-B (sklearn default)", "n_restarts_optimizer": args.n_restarts,
                    "random_state": 0, "search": "grid argmin (deterministic; ties → first index)",
                    "slice": {"x": 0.0, "mass": B_MASS_REF, "centered_trial": 0.0, "y_box": list(B_BOX)},
                    "box3d": {"x": list(X_BOX), "y": list(B_BOX), "mass": list(MASS_BOX)}},
        "gp_signed": {"kernel": ks, "fit_warnings": warn_s},
        "gp_abs": {"kernel": ka, "fit_warnings": warn_a,
                   "note": "|signed_bias| 를 별도 응답으로 적합 — 영점 목적과 혼동하지 않는다"},
        "slice": sl,
        "full3d": f3,
        "stability": {"restart_seed_slice_zero_y_m": starts,
                      "restart_seed_spread_mm": (max(starts + [y_gp]) - min(starts + [y_gp])) * 1000,
                      "bootstrap": boot},
        "comparison_to_a3": cmp,
        "conclusion": conclusion,
        "constraints": [
            "민감도 분석이다 — B/A3 는 바뀌지 않는다 (사전등록 §2, 승격 경로 없음)",
            "RMS/보상 최적화가 아니다 — 목적은 signed-bias 영점과 |signed_bias| 예측 최소",
            "3D 진단의 경계 도달·비식별 최적점은 배포 권고가 아니다",
            "물리 팔 추가는 별도 사전등록과 사용자 결정이 필요하다",
        ],
        "elapsed_s": time.time() - t0,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[slice] GP signed 영점 y={y_gp*1000:+.3f} mm (A3 {A3_Y_STAR_M*1000:+.3f} mm, 차 {diff*1000:+.3f} mm, "
          f"boundary={sl['signed_zero']['boundary_hit']}, roots={sl['signed_zero']['n_roots']})")
    if "abs_optimum" in sl:
        print(f"[slice] GP |bias| 최적 y={sl['abs_optimum']['y_m']*1000:+.3f} mm  구별불가 구간 "
              f"[{sl['abs_optimum']['indistinguishable_y_range_m'][0]*1000:+.1f}, {sl['abs_optimum']['indistinguishable_y_range_m'][1]*1000:+.1f}] mm")
    p = f3["signed_zero"]["point"]
    print(f"[3D] signed 영점 argmin (y,x,mass)=({p['y_m']:+.4f},{p['x_m']:+.4f},{p['mass_kg']:.2f})  boundary={f3['signed_zero']['boundary_hit']}")
    if "abs_optimum" in f3:
        q = f3["abs_optimum"]["point"]; g = f3["abs_gain_3d_vs_slice"]
        print(f"[3D] |bias| argmin (y,x,mass)=({q['y_m']:+.4f},{q['x_m']:+.4f},{q['mass_kg']:.2f})  boundary={f3['abs_optimum']['boundary_hit']}  "
              f"gain vs slice {g['gain_m']*1000:+.2f} mm ({g['gain_vs_posterior_sd']:+.2f} SD)")
    print(f"[boot] n={boot['n_ok']}  sd={boot['y_zero_sd_m']*1000:.2f} mm  95% [{boot['y_zero_pct_2p5_97p5_m'][0]*1000:+.1f}, "
          f"{boot['y_zero_pct_2p5_97p5_m'][1]*1000:+.1f}] mm  boundary_rate={boot['boundary_hit_rate']:.2f}")
    print(f"[restart] seeds → {[round(v*1000,2) for v in starts]} mm (spread {out['stability']['restart_seed_spread_mm']:.2f} mm)")
    print(f"→ {conclusion}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
