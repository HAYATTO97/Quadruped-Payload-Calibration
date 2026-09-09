#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 모델 기반 기준선 팔 G — DEV 데이터로 학습한 GP signed-bias 응답모형 + 1-step 탐욕 제어기 (numpy 전용).

사용자 결정 2026-09-08 (a): B(고정 A3) / G(GP 탐욕) / C(SAC+BC) 3팔, 같은 적재 상태에서 비교.
- 입력은 C 와 **동일**: FeatureSpecV3 가 고른 배포 가능 상태(예: roll, pitch, carried_y) + 적용할 y. 참외 개수·질량·ID 는 금지(FORBIDDEN).
- 학습: 성공 행만, 표적 = signed bias(d_lateral, semantics signed_bias_m). 커널 = 상수 × ARD-RBF + 잡음. 하이퍼파라미터는 로그 주변 우도 최대화
  (scipy L-BFGS-B, 고정 seed 재시작) — **DEV 데이터만**으로 정하고, 평가 결과로 바꾸지 않는다(frozen).
- 런타임(torch_env) 에 sklearn 이 없으므로 sklearn 을 쓰지 않는다. 학습 표본·정규화·커널 파라미터를 JSON 으로 저장하고, 로드 시 결정론적으로
  재구성한다(pickle 없음, body sha256 검증).
- 제어기: 현재 carried_y 에서 delta·절대 범위 안의 후보 y(1 mm 격자) 중 |예측 평균 bias| 최소를 고른다(동률 → 현재 y 에 가까운 쪽).
  불확실성(분산) 은 기록만 하고 선택에 쓰지 않는다(사전등록 규칙; 변경은 amendment).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from payload_rl.melon_features_v3 import FeatureSpecV3, assert_actor_manifest_clean, forbidden_in
from payload_rl.melon_sequence_v3 import ResidualBoundsV3

GP_SCHEMA = "payload_rl.melon_gp_response.v3"
CONTROLLER_RULE = "argmin |predicted mean signed bias| over y candidates within [y-delta, y+delta] ∩ [y_min, y_max], 1 mm grid, ties → nearest to current y"


class GpContractError(ValueError):
    """GP 기준선 계약 위반 — 학습·로드·제어를 시작하지 않는다."""


def body_sha256(obj: Mapping[str, object]) -> str:
    body = {k: v for k, v in obj.items() if k != "model_sha256"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _kernel(XA: np.ndarray, XB: np.ndarray, log_amp: float, log_ls: np.ndarray) -> np.ndarray:
    ls = np.exp(log_ls)[None, None, :]
    d = (XA[:, None, :] - XB[None, :, :]) / ls
    return np.exp(log_amp) * np.exp(-0.5 * np.sum(d * d, axis=2))


def _nll(theta: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    n, d = X.shape
    log_amp, log_noise, log_ls = theta[0], theta[1], theta[2:]
    K = _kernel(X, X, log_amp, log_ls) + (np.exp(log_noise) + 1e-8) * np.eye(n)
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e25
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return float(0.5 * y @ alpha + np.sum(np.log(np.diag(L))) + 0.5 * n * np.log(2 * np.pi))


@dataclass
class GpResponseModel:
    X_train: np.ndarray            # (n, d+1) 표준화된 [상태..., y]
    y_train: np.ndarray            # (n,) signed bias (m), 중심화 전 원값
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    log_amp: float
    log_noise: float
    log_ls: np.ndarray             # (d+1,)
    feature_meta: Dict[str, object]
    fit_info: Dict[str, object]
    _alpha: Optional[np.ndarray] = None
    _L: Optional[np.ndarray] = None

    @property
    def n(self) -> int:
        return int(self.X_train.shape[0])

    @property
    def input_dim(self) -> int:
        return int(self.X_train.shape[1])

    def _prepare(self) -> None:
        if self._alpha is None:
            K = _kernel(self.X_train, self.X_train, self.log_amp, self.log_ls) + (np.exp(self.log_noise) + 1e-8) * np.eye(self.n)
            self._L = np.linalg.cholesky(K)
            self._alpha = np.linalg.solve(self._L.T, np.linalg.solve(self._L, self.y_train - self.y_mean))

    def _features(self, states: np.ndarray, ys: np.ndarray) -> np.ndarray:
        states = np.atleast_2d(np.asarray(states, dtype=np.float64))
        ys = np.asarray(ys, dtype=np.float64).reshape(-1)
        if states.shape[0] == 1 and ys.shape[0] > 1:
            states = np.repeat(states, ys.shape[0], axis=0)
        if states.shape[0] != ys.shape[0] or states.shape[1] != self.input_dim - 1:
            raise GpContractError(f"입력 형상 불일치: states {states.shape}, y {ys.shape}, 기대 상태 차원 {self.input_dim - 1}")
        raw = np.column_stack([states, ys])
        return (raw - self.x_mean) / self.x_std

    def predict_bias(self, states: np.ndarray, ys: np.ndarray, *, return_std: bool = False):
        self._prepare()
        Xs = self._features(states, ys)
        Ks = _kernel(Xs, self.X_train, self.log_amp, self.log_ls)
        mu = Ks @ self._alpha + self.y_mean
        if not return_std:
            return mu
        v = np.linalg.solve(self._L, Ks.T)
        var = np.exp(self.log_amp) - np.sum(v * v, axis=0)
        return mu, np.sqrt(np.maximum(var, 0.0))

    def manifest(self) -> Dict[str, object]:
        return {"schema": GP_SCHEMA, "features": dict(self.feature_meta), "n_train": self.n, "input_dim": self.input_dim,
                "kernel": "const*ARD_RBF+noise", "log_amp": float(self.log_amp), "log_noise": float(self.log_noise),
                "log_length_scales": [float(v) for v in self.log_ls], "length_scales_standardized": [float(np.exp(v)) for v in self.log_ls],
                "fit": dict(self.fit_info), "target": "signed_bias_m (success rows only)", "frozen": True,
                "note": "입력은 C 와 동일한 FeatureSpec + 적용 y. 참외 개수·질량 금지. 평가 결과로 재학습·재선택하지 않는다"}

    def save(self, path: str, *, dataset_sha256: str, schedule_sha256: str) -> Dict[str, object]:
        body = {**self.manifest(), "dataset_sha256": dataset_sha256, "schedule_sha256": schedule_sha256,
                "X_train": self.X_train.tolist(), "y_train": self.y_train.tolist(), "x_mean": self.x_mean.tolist(),
                "x_std": self.x_std.tolist(), "y_mean": float(self.y_mean)}
        body["model_sha256"] = body_sha256(body)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(body, fh, ensure_ascii=False)
        return body


def fit_gp_response(arrays: Mapping[str, np.ndarray], *, spec: FeatureSpecV3, seed: int = 0, n_restarts: int = 4) -> GpResponseModel:
    """DEV buffer arrays(selected_policy_state, post_y, d_lateral, success) → GP. 성공 행만. sklearn 미사용."""
    from scipy.optimize import minimize
    ok = np.asarray(arrays["success"], bool) & np.isfinite(np.asarray(arrays["d_lateral"], float))
    if int(ok.sum()) < 10:
        raise GpContractError(f"GP 학습에 쓸 성공 행이 {int(ok.sum())}개 — 10개 미만이면 학습하지 않는다")
    states = np.asarray(arrays["selected_policy_state"], float)[ok]
    if states.shape[1] != spec.dim:
        raise GpContractError(f"policy_state 차원 {states.shape[1]} 이 FeatureSpec {spec.dim} 과 다르다")
    bad = forbidden_in(spec.names)
    if bad:
        raise GpContractError(f"금지 입력이 FeatureSpec 에 있다: {bad}")
    ys = np.asarray(arrays["post_y"], float)[ok]
    target = np.asarray(arrays["d_lateral"], float)[ok]
    raw = np.column_stack([states, ys])
    X, x_mean, x_std, y_mean, th, best_fun, bounds = _fit_core(raw, target, seed=seed, n_restarts=n_restarts)
    d = X.shape[1]
    yc = target - y_mean
    # 진단(Codex 2026-09-09 항목 4): 하이퍼파라미터가 최적화 경계에 붙었는지, DEV LOSO 예측 오차(하이퍼파라미터 고정·alpha 만 재적합)
    names = ["log_amp", "log_noise"] + [f"log_ls[{i}]" for i in range(d)]
    bound_hits = [nm for nm, v, (lo, hi) in zip(names, th, bounds) if abs(v - lo) < 1e-6 or abs(v - hi) < 1e-6]
    model = GpResponseModel(X_train=X, y_train=target, x_mean=x_mean, x_std=x_std, y_mean=y_mean, log_amp=float(th[0]),
                            log_noise=float(th[1]), log_ls=np.asarray(th[2:], float), feature_meta=spec.meta(),
                            fit_info={"n_success_rows": int(ok.sum()), "n_restarts": int(n_restarts), "seed": int(seed),
                                      "neg_log_marginal_likelihood": float(best_fun), "optimizer": "scipy L-BFGS-B",
                                      "hyperparameter_bounds": {"log_amp": bounds[0], "log_noise": bounds[1], "log_ls": bounds[2]},
                                      "hyperparameter_bound_hits": bound_hits, "neg_log_marginal_likelihood_best": float(best_fun),
                                      "success_rows_only_caveat": "실패(안전 terminal)행 제외 → unsafe/OOD 영역은 학습 지원 밖; 분산·지원도는 선택에 쓰지 않는다"})
    seq = arrays.get("sequence_id")
    seq_ok = np.asarray(seq)[ok] if seq is not None else None
    # Codex 2026-09-09 재검토 R4: 전체 자료로 정규화·하이퍼파라미터를 적합한 뒤 alpha 만 재적합하는 값은 LOSO 일반화 오차가 아니다(낙관 편향) →
    # (i) dev_loso = fold 안에서 정규화+하이퍼파라미터를 다시 적합하는 nested LOSO, (ii) 이전 값은 fixed-hyperparameter diagnostic 으로 강등.
    model.fit_info["dev_loso"] = _loso_nested(raw, target, seq_ok, seed=seed, n_restarts=n_restarts)
    model.fit_info["fixed_full_data_hyperparameter_diagnostic"] = _loso_fixed_hyper_diagnostic(model, X, target, seq_ok)
    return model


def _fit_core(raw: np.ndarray, target: np.ndarray, *, seed: int, n_restarts: int):
    """표준화 + 로그 주변 우도 최대화(L-BFGS-B, seed 재시작). fold 안에서도 그대로 쓴다(누출 없음)."""
    from scipy.optimize import minimize
    x_mean = raw.mean(axis=0); x_std = raw.std(axis=0); x_std[x_std < 1e-9] = 1.0
    X = (raw - x_mean) / x_std
    y_mean = float(target.mean())
    yc = target - y_mean
    d = X.shape[1]
    rng = np.random.default_rng(int(seed))
    best = None
    inits = [np.concatenate([[np.log(max(yc.var(), 1e-6))], [np.log(1e-4)], np.zeros(d)])]
    for _ in range(int(n_restarts)):
        inits.append(np.concatenate([[np.log(max(yc.var(), 1e-6)) + rng.normal(0, 1)], [np.log(1e-4) + rng.normal(0, 1)], rng.normal(0, 1, d)]))
    bounds = [(-12, 6), (-16, 2)] + [(-4, 5)] * d
    for th0 in inits:
        res = minimize(_nll, th0, args=(X, yc), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return X, x_mean, x_std, y_mean, best.x, float(best.fun), bounds


def _loso_nested(raw: np.ndarray, target: np.ndarray, seq: Optional[np.ndarray], *, seed: int, n_restarts: int) -> Dict[str, object]:
    """진정한 leave-one-sequence-out: held-out sequence 를 뺀 자료만으로 정규화·하이퍼파라미터·alpha 를 적합하고 held-out 을 예측한다.
    진단용 — 모델 선택에 쓰지 않는다(frozen)."""
    if seq is None or len(np.unique(seq)) < 2:
        return {"available": False, "reason": "sequence_id 없음 또는 fold 1개"}
    errs, sds = [], []
    n_folds = 0
    for sid in np.unique(seq):
        tr, te = seq != sid, seq == sid
        if tr.sum() < 3:
            continue
        Xtr, xm, xs, ym, th, _, _ = _fit_core(raw[tr], target[tr], seed=seed, n_restarts=n_restarts)
        log_amp, log_noise, log_ls = th[0], th[1], np.asarray(th[2:], float)
        K = _kernel(Xtr, Xtr, log_amp, log_ls) + (np.exp(log_noise) + 1e-8) * np.eye(int(tr.sum()))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            continue
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, target[tr] - ym))
        Xte = (raw[te] - xm) / xs
        Ks = _kernel(Xte, Xtr, log_amp, log_ls)
        mu = Ks @ alpha + ym
        v = np.linalg.solve(L, Ks.T)
        sd = np.sqrt(np.maximum(np.exp(log_amp) - np.sum(v * v, axis=0), 0.0))
        errs.extend((mu - target[te]).tolist()); sds.extend(sd.tolist()); n_folds += 1
    e = np.asarray(errs)
    if e.size == 0:
        return {"available": False, "reason": "fold 계산 실패"}
    return {"available": True, "method": "nested LOSO — fold 안에서 normalization + hyperparameter + alpha 재적합(held-out 정보 미사용)",
            "n_folds": int(n_folds), "n_pred": int(e.size), "rmse_m": float(np.sqrt(np.mean(e * e))), "mae_m": float(np.mean(np.abs(e))),
            "mean_pred_sd_m": float(np.mean(sds)), "note": "진단용 — 모델 선택에 쓰지 않는다(frozen)"}


def _loso_fixed_hyper_diagnostic(model: "GpResponseModel", X: np.ndarray, target: np.ndarray, seq: Optional[np.ndarray]) -> Dict[str, object]:
    """(강등) 전체 자료 정규화·하이퍼파라미터 고정 + alpha 만 fold 재적합 — held-out 정보가 전처리·하이퍼파라미터에 들어가므로 LOSO 일반화 오차가 아니다."""
    if seq is None or len(np.unique(seq)) < 2:
        return {"available": False, "reason": "sequence_id 없음 또는 fold 1개"}
    errs, sds = [], []
    for sid in np.unique(seq):
        tr, te = seq != sid, seq == sid
        if tr.sum() < 3:
            continue
        K = _kernel(X[tr], X[tr], model.log_amp, model.log_ls) + (np.exp(model.log_noise) + 1e-8) * np.eye(int(tr.sum()))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            continue
        ymu = float(target[tr].mean())
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, target[tr] - ymu))
        Ks = _kernel(X[te], X[tr], model.log_amp, model.log_ls)
        mu = Ks @ alpha + ymu
        v = np.linalg.solve(L, Ks.T)
        sd = np.sqrt(np.maximum(np.exp(model.log_amp) - np.sum(v * v, axis=0), 0.0))
        errs.extend((mu - target[te]).tolist()); sds.extend(sd.tolist())
    e = np.asarray(errs)
    if e.size == 0:
        return {"available": False, "reason": "fold 계산 실패"}
    return {"available": True, "method": "fixed full-data normalization+hyperparameters, alpha-only refit — NOT a LOSO generalization estimate (optimistic)",
            "n_folds": int(len(np.unique(seq))), "n_pred": int(e.size), "rmse_m": float(np.sqrt(np.mean(e * e))),
            "mae_m": float(np.mean(np.abs(e))), "mean_pred_sd_m": float(np.mean(sds)), "note": "진단용 — 모델 선택에 쓰지 않는다(frozen)"}


def load_gp_response(path: str) -> Tuple[GpResponseModel, Dict[str, object]]:
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    if m.get("schema") != GP_SCHEMA:
        raise GpContractError(f"GP manifest schema {m.get('schema')!r}")
    if body_sha256(m) != m.get("model_sha256"):
        raise GpContractError("GP manifest 본문 hash 불일치 — 변조/부분 수정")
    assert_actor_manifest_clean(m)                                   # features 에 금지 키가 있으면 로드 거부
    model = GpResponseModel(X_train=np.asarray(m["X_train"], float), y_train=np.asarray(m["y_train"], float),
                            x_mean=np.asarray(m["x_mean"], float), x_std=np.asarray(m["x_std"], float), y_mean=float(m["y_mean"]),
                            log_amp=float(m["log_amp"]), log_noise=float(m["log_noise"]), log_ls=np.asarray(m["log_length_scales"], float),
                            feature_meta=dict(m["features"]), fit_info=dict(m.get("fit") or {}))
    return model, m


class GpGreedyController:
    """상태(policy_state) → delta_y. carried_y 는 policy_state 의 carried_index 에서 읽는다."""

    def __init__(self, model: GpResponseModel, *, bounds: ResidualBoundsV3, carried_index: int, grid_step_m: float = 0.001):
        self.model, self.bounds, self.carried_index, self.grid_step_m = model, bounds, int(carried_index), float(grid_step_m)
        self.last_choice: Optional[Dict[str, float]] = None

    def delta_y(self, state) -> float:
        s = np.asarray(state, dtype=np.float64).reshape(-1)
        y = float(s[self.carried_index])
        lo = max(self.bounds.absolute_y_min, y - self.bounds.delta_y_limit)
        hi = min(self.bounds.absolute_y_max, y + self.bounds.delta_y_limit)
        if lo > hi:
            raise GpContractError(f"후보 구간이 비었다 (carried {y:+.4f}, bounds {self.bounds.as_dict()})")
        n = int(round((hi - lo) / self.grid_step_m)) + 1
        cands = np.linspace(lo, hi, max(n, 1))
        mu, sd = self.model.predict_bias(s[None, :], cands, return_std=True)
        score = np.abs(mu)
        best = np.flatnonzero(score <= score.min() + 1e-12)
        pick = best[np.argmin(np.abs(cands[best] - y))]
        target = float(cands[pick])
        ok, why, _ = self.bounds.check(y, target - y)
        if not ok:
            raise GpContractError(f"내부 오류: 선택 y 가 범위 밖 ({why})")
        # 진단 기록(Codex 항목 4): 후보 경계 도달, 예측 SD, 학습 지원까지의 표준화 거리 — 선택에는 쓰지 않는다
        Xs = self.model._features(s[None, :], np.array([target]))
        support_dist = float(np.min(np.linalg.norm(self.model.X_train - Xs, axis=1)))
        self.last_choice = {"carried_y": y, "target_y": target, "pred_bias_m": float(mu[pick]), "pred_sd_m": float(sd[pick]),
                            "n_candidates": int(len(cands)), "candidate_lo": float(lo), "candidate_hi": float(hi),
                            "bound_hit": ("lo" if abs(target - lo) < 1e-9 else "hi" if abs(target - hi) < 1e-9 else "none"),
                            "abs_bound_hit": bool(abs(target - self.bounds.absolute_y_min) < 1e-9 or abs(target - self.bounds.absolute_y_max) < 1e-9),
                            "support_min_dist_std": support_dist, "min_abs_pred_bias_m": float(score.min())}
        return target - y

    __call__ = delta_y                       # policies["G"] 로 그대로 넣어 collector 가 last_choice 를 읽을 수 있게 한다

    def manifest(self) -> Dict[str, object]:
        return {"rule": CONTROLLER_RULE, "grid_step_m": self.grid_step_m, "bounds": self.bounds.as_dict(),
                "carried_index": self.carried_index, "model": self.model.manifest()}
