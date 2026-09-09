#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 offline 학습 — frozen DEV buffer 하나로 primary/sensitivity/baseline/ablation 을 모두 학습·진단한다.

계약 §6.
  - split: **leave-one-sequence-out(LOSO)** grouped. transition random split 금지.
  - normalizer: training fold 로만 fit (v2 PolicyNormalizer 재사용, fit_sequence_ids 로 검증).
  - primary: SAC+BC gamma_primary(0.9) · sensitivity: gamma 0.95 · horizon-1 bandit(gamma 0, effective_done) · IQL.
  - GP/response baseline: buffer metadata 가 `d_lateral_semantics == signed_bias_m` 를 선언하지 않으면 **blocked**.
  - ablation: state-blind / load-blind (v2 함수 재사용).
  - 최종 C: primary 5 seed 를 DEV 전체로 재학습 → deterministic median ensemble. MIXED/UNSEEN 으로 seed 선택 금지(amendment §3).
학습 손실·OPE 는 진단이며 물리 C 실행 취소 기준이 아니다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json
import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from payload_rl.melon_buffer import MelonReplayBufferV2
from payload_rl.melon_collect_v3 import BUFFER_SCHEMA_V3
from payload_rl.melon_features import PolicyNormalizer
from payload_rl.melon_features_v3 import FeatureSpecV3, assert_actor_manifest_clean
from payload_rl.melon_policy1d_v3 import (ACTOR_LOSS_FORMULA, OBJ_BANDIT, OBJ_IQL, OBJ_PRIMARY, OBJ_SENS_GAMMA,
                                          MedianActionEnsemble, MelonIQLAgentV3, MelonPolicyConfigV3,
                                          MelonResidualYAgentV3)
from payload_rl.melon_train_v2 import (Dataset, dataset_from_arrays, load_blind_dataset,   # noqa: F401
                                       state_blind_dataset)

REPORT_SCHEMA = "payload_rl.melon_train_report.v3"


class TrainingContractErrorV3(ValueError):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── 데이터 ─────────────────────────────────────────────────────────────────────
def load_v3_buffer(path: str) -> Tuple[MelonReplayBufferV2, Dict[str, object], Dataset]:
    buffer, meta = MelonReplayBufferV2.load(path)
    mds = meta.get("metadata") or []
    if not mds or any((md or {}).get("schema_v3") != BUFFER_SCHEMA_V3 for md in mds):
        raise TrainingContractErrorV3("buffer 가 v3 collector 산출이 아니다 (metadata.schema_v3 누락) — v2/과거 자료를 v3 학습에 쓰지 않는다")
    roles = {(md or {}).get("role") for md in mds}
    if roles - {"DEV"}:
        raise TrainingContractErrorV3(f"DEV 외 role 이 buffer 에 있다: {sorted(roles - {'DEV'})} — TEST1/TEST2(MIXED·UNSEEN) 자료로 학습하지 않는다")
    return buffer, meta, dataset_from_arrays(buffer.arrays())


FEATURE_BINDING_KEYS = ("feature_indices", "feature_names", "source", "g2_source", "policy_state_dim")


def feature_binding(meta_features: Mapping[str, object]) -> Dict[str, object]:
    return {k: (list(meta_features[k]) if isinstance(meta_features.get(k), (list, tuple)) else meta_features.get(k)) for k in FEATURE_BINDING_KEYS}


def g2_source_sha256(spec: FeatureSpecV3) -> str:
    """FeatureSpec 이 g2 보고서에서 왔으면 그 파일의 내용 sha(없으면 빈 문자열). fallback 은 빈 문자열."""
    src = str(getattr(spec, "g2_source", "") or "")
    return sha256_file(src) if src and os.path.exists(src) else ""


def assert_buffer_bound_to_config(meta: Mapping[str, object], *, config_sha256: str, spec: FeatureSpecV3) -> Dict[str, object]:
    """학습 buffer 가 **이 config·이 FeatureSpec** 으로 수집된 것인지 대조(Codex 2026-09-09 R4). 누락·불일치 → 학습 거부.

    같은 차원의 다른 feature 가 조용히 해석되는 것을 막는다. 검사: meta.config_sha256 == 현재 config sha, meta.features 의
    indices/names/source/g2_source/dim == 현재 spec, meta.g2_source_sha256 == 현재 g2 보고서 내용 sha."""
    if not meta.get("config_sha256"):
        raise TrainingContractErrorV3("buffer meta 에 config_sha256 이 없다 — 수집 config 를 알 수 없는 buffer 로 학습하지 않는다(runner save_buffers 산출만 허용)")
    if str(meta["config_sha256"]) != str(config_sha256):
        raise TrainingContractErrorV3(f"buffer 의 수집 config sha {str(meta['config_sha256'])[:12]} ≠ 현재 config {str(config_sha256)[:12]} — 같은 config 로만 학습한다")
    feats = meta.get("features")
    if not isinstance(feats, dict):
        raise TrainingContractErrorV3("buffer meta 에 features(FeatureSpec.meta) 가 없다 — feature 해석을 확인할 수 없어 학습하지 않는다")
    want, have = feature_binding(spec.meta()), feature_binding(feats)
    if want != have:
        raise TrainingContractErrorV3(f"buffer 의 FeatureSpec {have} ≠ 현재 spec {want} — 같은 차원이라도 다른 feature 를 학습하지 않는다")
    if str(meta.get("g2_source_sha256", "")) != g2_source_sha256(spec):
        raise TrainingContractErrorV3("g2 보고서 내용 sha 가 수집 시점과 다르다 — feature 선택 근거가 바뀌었다")
    return {"config_sha256": str(config_sha256), "features": want, "g2_source_sha256": g2_source_sha256(spec)}


def loso_folds(sequence_ids: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray]]:
    ids = np.asarray(sequence_ids)
    folds = []
    for sid in np.unique(ids):
        val = np.where(ids == sid)[0]
        train = np.where(ids != sid)[0]
        folds.append((train, val))
    if len(folds) < 3:
        raise TrainingContractErrorV3(f"LOSO 에는 sequence 3개 이상이 필요하다 ({len(folds)})")
    return folds


def assert_no_leak(train_rows, val_rows, sequence_id) -> None:
    overlap = set(sequence_id[np.asarray(train_rows)]) & set(sequence_id[np.asarray(val_rows)])
    if overlap:
        raise TrainingContractErrorV3(f"grouped split leakage: {sorted(overlap)}")


# ── 학습 ───────────────────────────────────────────────────────────────────────
@dataclass
class FoldResult:
    objective: str
    seed: int
    fold: int
    gamma: float
    steps: int
    val_sequence: int
    val_critic_mse: float
    baseline_constant_mse: float
    val_delta_y: List[float]
    behavior_delta_y: List[float]
    normalizer_fit_sequences: List[int]
    mean_abs_gap_to_behavior: float

    @property
    def r2(self) -> float:
        return 1.0 - self.val_critic_mse / self.baseline_constant_mse if self.baseline_constant_mse > 0 else float("nan")


def _make_agent(objective: str, cfg: MelonPolicyConfigV3, device: str):
    if objective == OBJ_IQL:
        return MelonIQLAgentV3(cfg, device=device)
    return MelonResidualYAgentV3(cfg, device=device)


def _effective_done(objective: str) -> Optional[bool]:
    return True if objective == OBJ_BANDIT else None


def train_on_rows(data: Dataset, train_rows: np.ndarray, *, objective: str, gamma: float, hidden: int,
                  delta_y_limit: float, seed: int, steps: int, batch_size: int, rl_term_scale: float,
                  bc_loss_coef: float, device: str = "cpu"):
    """training rows 로만 normalizer fit + 학습. (agent, normalizer) 를 돌려준다."""
    norm = PolicyNormalizer.fit(data.policy_state, data.sequence_id, train_rows)
    train = data.subset(train_rows)
    train["policy_state"] = norm.apply(train["policy_state"])
    train["next_policy_state"] = norm.apply(train["next_policy_state"])
    cfg = MelonPolicyConfigV3(state_dim=data.policy_state.shape[1], hidden=hidden,
                              gamma=(0.0 if objective == OBJ_BANDIT else gamma), delta_y_limit=delta_y_limit, seed=seed,
                              rl_term_scale=rl_term_scale, bc_loss_coef=bc_loss_coef)
    agent = _make_agent(objective, cfg, device)
    rng = np.random.RandomState(seed)
    n = len(train["reward"])
    eff = _effective_done(objective)
    for _ in range(steps):
        idx = rng.randint(0, n, size=min(batch_size, max(n, 1)))
        agent.update({k: v[idx] for k, v in train.items()}, effective_done=eff)
    return agent, norm


def train_fold(data: Dataset, train_rows, val_rows, *, objective: str, gamma: float, hidden: int, delta_y_limit: float,
               seed: int, steps: int, batch_size: int, rl_term_scale: float, bc_loss_coef: float, fold: int,
               device: str = "cpu") -> FoldResult:
    assert_no_leak(train_rows, val_rows, data.sequence_id)
    agent, norm = train_on_rows(data, train_rows, objective=objective, gamma=gamma, hidden=hidden,
                                delta_y_limit=delta_y_limit, seed=seed, steps=steps, batch_size=batch_size,
                                rl_term_scale=rl_term_scale, bc_loss_coef=bc_loss_coef, device=device)
    val = data.subset(val_rows)
    val["policy_state"] = norm.apply(val["policy_state"])
    val["next_policy_state"] = norm.apply(val["next_policy_state"])
    train_reward = data.reward[np.asarray(train_rows)]
    baseline = float(((val["reward"] - train_reward.mean()) ** 2).mean())
    eff = _effective_done(objective)
    mse = float(agent.critic_mse(val, effective_done=eff)) if hasattr(agent, "critic_mse") else float("nan")
    deltas = [agent.delta_y(s) for s in val["policy_state"]]
    behav = [float(v) for v in val["delta_y"]]
    return FoldResult(objective=objective, seed=seed, fold=fold, gamma=agent.config.gamma, steps=steps,
                      val_sequence=int(np.unique(data.sequence_id[np.asarray(val_rows)])[0]),
                      val_critic_mse=mse, baseline_constant_mse=baseline, val_delta_y=[float(d) for d in deltas],
                      behavior_delta_y=behav, normalizer_fit_sequences=list(norm.fit_sequence_ids),
                      mean_abs_gap_to_behavior=float(np.mean(np.abs(np.asarray(deltas) - np.asarray(behav)))))


def run_loso(data: Dataset, *, objective: str, gamma: float, hidden: int, delta_y_limit: float, seeds: Sequence[int],
             steps: int, batch_size: int, rl_term_scale: float, bc_loss_coef: float, device: str = "cpu") -> List[FoldResult]:
    out = []
    for seed in seeds:
        for k, (tr, va) in enumerate(loso_folds(data.sequence_id)):
            out.append(train_fold(data, tr, va, objective=objective, gamma=gamma, hidden=hidden, delta_y_limit=delta_y_limit,
                                  seed=int(seed), steps=steps, batch_size=batch_size, rl_term_scale=rl_term_scale,
                                  bc_loss_coef=bc_loss_coef, fold=k, device=device))
    return out


def summarize(results: Sequence[FoldResult]) -> Dict[str, object]:
    by_seed: Dict[int, List[float]] = {}
    for r in results:
        by_seed.setdefault(r.seed, []).extend(r.val_delta_y)
    means = [float(np.mean(v)) for v in by_seed.values() if v]
    return {"n_folds": len({r.fold for r in results}), "n_seeds": len(by_seed),
            "mean_val_critic_mse": float(np.nanmean([r.val_critic_mse for r in results])),
            "mean_r2": float(np.nanmean([r.r2 for r in results])),
            "mean_abs_gap_to_behavior": float(np.mean([r.mean_abs_gap_to_behavior for r in results])),
            "seed_mean_delta_y": means, "sd_of_seed_means": float(np.std(means, ddof=1)) if len(means) > 1 else float("nan"),
            "note": "진단이다 — 물리 C 실행/취소 기준이 아니다 (계약 §6)"}


def bc_directionality_check(data: Dataset, *, hidden: int, delta_y_limit: float, seed: int, steps: int, batch_size: int,
                            gamma: float, low: float = 0.0, high: float = 5.0, device: str = "cpu") -> Dict[str, object]:
    """bc_loss_coef 를 올리면 정책 action 이 behavior action 쪽으로 당겨지는가(계약 §6 방향성)."""
    rows = np.arange(data.n_transitions)
    gaps = {}
    for coef in (low, high):
        agent, norm = train_on_rows(data, rows, objective=OBJ_PRIMARY, gamma=gamma, hidden=hidden, delta_y_limit=delta_y_limit,
                                    seed=seed, steps=steps, batch_size=batch_size, rl_term_scale=1.0, bc_loss_coef=coef, device=device)
        st = norm.apply(data.policy_state)
        pred = np.asarray([agent.delta_y(s) for s in st])
        gaps[coef] = float(np.mean(np.abs(pred - data.delta_y)))
    return {"bc_loss_coef_low": low, "gap_low": gaps[low], "bc_loss_coef_high": high, "gap_high": gaps[high],
            "pulls_toward_behavior": bool(gaps[high] < gaps[low]), "formula": ACTOR_LOSS_FORMULA}


def gp_response_baseline(buffer: MelonReplayBufferV2, meta: Mapping[str, object]) -> Dict[str, object]:
    """GP 응답 기준선 — buffer 가 signed_bias 의미를 선언할 때만. 아니면 blocked (추측 구현 금지)."""
    mds = meta.get("metadata") or []
    sem = {(md or {}).get("d_lateral_semantics") for md in mds}
    if sem != {"signed_bias_m"}:
        return {"available": False, "blocked_reason": f"d_lateral_semantics 미선언/불일치: {sorted(map(str, sem))} — "
                                                      "target 의미가 schema 로 확인되지 않아 GP 기준선을 만들지 않는다"}
    try:
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    except Exception as exc:                            # noqa: BLE001
        return {"available": False, "blocked_reason": f"sklearn 없음: {exc}"}
    arr = buffer.arrays()
    ok = np.isfinite(arr["d_lateral"]) & arr["success"]
    y = arr["post_y"][ok].astype(float)
    b = arr["d_lateral"][ok].astype(float)
    if ok.sum() < 20:
        return {"available": False, "blocked_reason": f"유효 행 {int(ok.sum())} < 20"}
    import warnings
    X = y[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GaussianProcessRegressor(ConstantKernel(1.0, (1e-3, 1e3)) * RBF(0.02, (1e-3, 1.0)) + WhiteKernel(1e-3, (1e-6, 1.0)),
                                      normalize_y=True, n_restarts_optimizer=5, random_state=0).fit(X, b)
    grid = np.linspace(float(y.min()), float(y.max()), 401)
    mu = gp.predict(grid[:, None])
    i0 = int(np.argmin(np.abs(mu)))
    return {"available": True, "target": "signed_bias_m vs post_y (DEV rows, success only)", "n": int(ok.sum()),
            "zero_bias_y_m": float(grid[i0]), "boundary_hit": bool(i0 in (0, len(grid) - 1)),
            "note": "구조 기준선(horizon-1 응답모형). 물리 승자 선택에 쓰지 않는다"}


# ── 최종 ensemble ───────────────────────────────────────────────────────────────
def train_final_ensemble(data: Dataset, *, spec: FeatureSpecV3, out_dir: str, gamma: float, hidden: int,
                         delta_y_limit: float, seeds: Sequence[int], steps: int, batch_size: int, rl_term_scale: float,
                         bc_loss_coef: float, dataset_sha256: str, schedule_sha256: str, device: str = "cpu"
                         ) -> Tuple[MedianActionEnsemble, Dict[str, object]]:
    if len(seeds) != 5:
        raise TrainingContractErrorV3("최종 ensemble 은 primary seed 5개 전부다 (선택 금지)")
    rows = np.arange(data.n_transitions)
    agents, paths, shas, mans = [], [], [], []
    for seed in seeds:
        agent, norm = train_on_rows(data, rows, objective=OBJ_PRIMARY, gamma=gamma, hidden=hidden, delta_y_limit=delta_y_limit,
                                    seed=int(seed), steps=steps, batch_size=batch_size, rl_term_scale=rl_term_scale,
                                    bc_loss_coef=bc_loss_coef, device=device)
        man = agent.manifest(objective=OBJ_PRIMARY, spec=spec, normalization=norm.meta(), dataset_sha256=dataset_sha256,
                             schedule_sha256=schedule_sha256, extra={"trained_on": "full DEV", "n_rows": int(len(rows))})
        assert_actor_manifest_clean(man)
        path = os.path.join(out_dir, f"c_primary_seed{seed}.pt")
        agent.save(path, man)
        agents.append(agent); paths.append(path); shas.append(sha256_file(path)); mans.append(man)
    ens = MedianActionEnsemble(agents, member_manifests=mans)
    em = ens.manifest(spec=spec, member_paths=paths, member_sha256=shas)
    em.update({"normalization": mans[0]["normalization"], "dataset_sha256": dataset_sha256, "schedule_sha256": schedule_sha256,
               "gamma": gamma, "rl_term_scale": rl_term_scale, "bc_loss_coef": bc_loss_coef, "actor_loss_formula": ACTOR_LOSS_FORMULA})
    with open(os.path.join(out_dir, "c_median_ensemble_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(em, fh, ensure_ascii=False, indent=2, default=float)
    return ens, em


def full_report(data: Dataset, buffer: MelonReplayBufferV2, meta: Mapping[str, object], *, spec: FeatureSpecV3,
                design: Mapping[str, object], delta_y_limit: float, dataset_sha256: str, schedule_sha256: str,
                out_dir: str, device: str = "cpu", quick: bool = False) -> Dict[str, object]:
    seeds = [int(s) for s in design["seeds"]]
    steps = int(design["steps"]) if not quick else min(int(design["steps"]), 30)
    common = dict(hidden=int(design["hidden"]), delta_y_limit=delta_y_limit, seeds=seeds, steps=steps,
                  batch_size=int(design["batch_size"]), rl_term_scale=float(design["rl_term_scale"]),
                  bc_loss_coef=float(design["bc_loss_coef"]), device=device)
    gp_, gs_ = float(design["gamma_primary"]), float(design["gamma_sensitivity"])
    report: Dict[str, object] = {"schema": REPORT_SCHEMA, "n_transitions": data.n_transitions, "n_sequences": data.n_sequences,
                                 "split": "leave-one-sequence-out (grouped)", "features": spec.meta(),
                                 "dataset_sha256": dataset_sha256, "schedule_sha256": schedule_sha256, "objectives": {}}
    for name, gamma in ((OBJ_PRIMARY, gp_), (OBJ_SENS_GAMMA, gs_), (OBJ_BANDIT, 0.0), (OBJ_IQL, gp_)):
        res = run_loso(data, objective=name, gamma=gamma, **common)
        report["objectives"][name] = dict(summarize(res), gamma=gamma, folds=[asdict(r) for r in res] if not quick else None)
    report["ablation"] = {
        "state_blind": summarize(run_loso(state_blind_dataset(data), objective=OBJ_PRIMARY, gamma=gp_, **common)),
        "load_blind": summarize(run_loso(load_blind_dataset(data, spec), objective=OBJ_PRIMARY, gamma=gp_, **common)),
    }
    report["bc_directionality"] = bc_directionality_check(data, hidden=common["hidden"], delta_y_limit=delta_y_limit,
                                                          seed=seeds[0], steps=steps, batch_size=common["batch_size"], gamma=gp_,
                                                          device=device)
    report["gp_response_baseline"] = gp_response_baseline(buffer, meta)
    _, em = train_final_ensemble(data, spec=spec, out_dir=out_dir, gamma=gp_, dataset_sha256=dataset_sha256,
                                 schedule_sha256=schedule_sha256, **common)
    report["final_adaptive_c"] = em
    report["constraints"] = ["학습 손실·OPE 는 진단 — 물리 C 실행/취소 기준이 아니다",
                             "T6 결과로 seed/checkpoint 를 고르지 않는다 — 5 seed 전부 median",
                             "artifact/normalizer/support/safety 계약 위반만 실행을 막는다"]
    return report
