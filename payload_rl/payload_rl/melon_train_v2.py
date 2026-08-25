#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v2 offline 학습: sequence MDP(주) + horizon-1 bandit(기준선).

**같은 buffer** 로 두 목적을 학습한다 — 데이터를 두 번 수집하지 않는다.

  A. primary  = sequence_mdp     : 실제 next_state, done=sequence_done, gamma>0
  B. reference = horizon1_bandit : next_state bootstrap 무시, 모든 transition
                                   effective done=true, gamma=0

공통 규칙:
  - transition 단위 random split 금지. **sequence_id 기준 grouped split** 만 쓴다.
  - 전처리(정규화)는 training fold 에서만 fit 한다.
  - 여러 seed 를 돌리고 action 출력의 seed 별 분산을 보고한다.
  - state-blind / load-blind 기준선을 함께 낸다.
  - reward clipping 을 쓰면 raw 와 clipped 를 모두 기록한다.
  - 현장 결과를 보고 seed/checkpoint 를 사후 선택하지 않는다 (선택 규칙을 사전 고정).

표본수 판단: 28 sequence 는 224 transition 이지만 **독립 episode 는 28개**다. 행 수만 보고
충분하다고 판정하지 않는다 (worklog 2026-08-20 14:53).
"""

from dataclasses import dataclass, field
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from payload_rl.melon_buffer import BufferSchemaError, grouped_split
from payload_rl.melon_features import (OFFSET_Y_INDEX, FeatureSpec,
                                       PolicyNormalizer)
from payload_rl.melon_policy1d import (MelonPolicyConfig, MelonResidualYAgent,
                                       PRIMARY_OBJECTIVE, REFERENCE_OBJECTIVE,
                                       action_support_report)

OBJECTIVES = (PRIMARY_OBJECTIVE, REFERENCE_OBJECTIVE)


class TrainingContractError(ValueError):
    pass


@dataclass
class Dataset:
    """학습이 보는 최소 배열 묶음. buffer v2 arrays() 에서 만든다."""
    policy_state: np.ndarray          # (N,F)
    delta_y: np.ndarray               # (N,)
    reward: np.ndarray                # (N,)  학습에 쓰는 값 (clip 적용 후)
    raw_reward: np.ndarray            # (N,)  clip 전 원본
    next_policy_state: np.ndarray     # (N,F)
    sequence_done: np.ndarray         # (N,) bool
    sequence_id: np.ndarray           # (N,)
    step_idx: np.ndarray              # (N,)

    def __post_init__(self):
        n = len(self.reward)
        for name in ("policy_state", "delta_y", "raw_reward", "next_policy_state",
                     "sequence_done", "sequence_id", "step_idx"):
            if len(getattr(self, name)) != n:
                raise TrainingContractError(f"{name} 길이가 {n} 과 다르다")
        if self.policy_state.shape[1] != self.next_policy_state.shape[1]:
            raise TrainingContractError("state/next_state feature 수가 다르다")

    @property
    def n_transitions(self) -> int:
        return len(self.reward)

    @property
    def n_sequences(self) -> int:
        return int(len(np.unique(self.sequence_id)))

    def subset(self, rows: Sequence[int]) -> Dict[str, np.ndarray]:
        idx = np.asarray(list(rows), dtype=int)
        return {"policy_state": self.policy_state[idx],
                "delta_y": self.delta_y[idx],
                "reward": self.reward[idx],
                "next_policy_state": self.next_policy_state[idx],
                "sequence_done": self.sequence_done[idx].astype(np.float32)}


def dataset_from_arrays(arrays: Dict[str, np.ndarray], *,
                        reward_clip: Optional[float] = None) -> Dataset:
    raw_reward = np.asarray(arrays["raw_reward"], dtype=np.float32)
    reward = np.asarray(arrays["reward"], dtype=np.float32)
    if reward_clip is not None:
        reward = np.maximum(reward, float(reward_clip)).astype(np.float32)
    return Dataset(
        policy_state=np.asarray(arrays["selected_policy_state"], dtype=np.float32),
        delta_y=np.asarray(arrays["policy_action_delta_y"], dtype=np.float32).reshape(-1),
        reward=reward, raw_reward=raw_reward,
        next_policy_state=np.asarray(arrays["actual_next_policy_state"], dtype=np.float32),
        sequence_done=np.asarray(arrays["sequence_done"], dtype=bool),
        sequence_id=np.asarray(arrays["sequence_id"], dtype=np.int64),
        step_idx=np.asarray(arrays["step_idx"], dtype=np.int64))


def objective_settings(objective: str, gamma_mdp: float) -> Tuple[float, Optional[bool]]:
    """(gamma, effective_done) 을 목적에 맞게 돌려준다. 암묵적 상속을 막는다."""
    if objective == PRIMARY_OBJECTIVE:
        if not gamma_mdp > 0.0:
            raise TrainingContractError(
                f"{PRIMARY_OBJECTIVE} 는 gamma>0 이어야 한다 (받은 값 {gamma_mdp}). "
                "일반 stationary 설정에서 가져오지 말고 전용 config 에 명시할 것")
        return float(gamma_mdp), None
    if objective == REFERENCE_OBJECTIVE:
        return 0.0, True
    raise TrainingContractError(f"알 수 없는 objective: {objective}")


def assert_grouped(train_rows: Sequence[int], val_rows: Sequence[int],
                   sequence_id: np.ndarray) -> None:
    overlap = set(sequence_id[np.asarray(list(train_rows), dtype=int)]) & \
              set(sequence_id[np.asarray(list(val_rows), dtype=int)])
    if overlap:
        raise TrainingContractError(
            f"grouped split leakage — sequence {sorted(overlap)} 가 train 과 "
            "validation 에 동시에 있다")


@dataclass
class RunResult:
    objective: str
    seed: int
    fold: int
    gamma: float
    steps: int
    train_sequences: int
    val_sequences: int
    val_critic_mse: float
    baseline_constant_mse: float
    mean_abs_delta_y: float
    val_delta_y: List[float] = field(default_factory=list)
    history: List[Dict[str, float]] = field(default_factory=list)
    # MDP validation 지표 (whole-sequence 단위)
    sequence_metrics: Dict[str, float] = field(default_factory=dict)
    support: Dict[str, float] = field(default_factory=dict)

    @property
    def r2(self) -> float:
        return (1.0 - self.val_critic_mse / self.baseline_constant_mse
                if self.baseline_constant_mse > 0 else float("nan"))


def train_fold(data: Dataset, train_rows: Sequence[int], val_rows: Sequence[int], *,
               objective: str, gamma_mdp: float, hidden: int, delta_y_limit: float,
               seed: int, steps: int, batch_size: int = 64,
               eval_every: int = 50, fold: int = 0,
               normalizer: Optional[PolicyNormalizer] = None,
               bc_weight: float = 0.0, device: str = "cpu"
               ) -> Tuple[RunResult, MelonResidualYAgent]:
    """한 fold 를 학습한다. 정규화는 training fold 통계로만 fit 한다."""
    assert_grouped(train_rows, val_rows, data.sequence_id)
    gamma, effective_done = objective_settings(objective, gamma_mdp)
    if normalizer is None:
        normalizer = PolicyNormalizer.fit(data.policy_state, data.sequence_id, train_rows)
    train = data.subset(train_rows)
    val = data.subset(val_rows)
    for part in (train, val):
        part["policy_state"] = normalizer.apply(part["policy_state"])
        part["next_policy_state"] = normalizer.apply(part["next_policy_state"])

    agent = MelonResidualYAgent(MelonPolicyConfig(
        state_dim=data.policy_state.shape[1], hidden=hidden, gamma=gamma,
        delta_y_limit=delta_y_limit, seed=seed, bc_weight=bc_weight), device=device)

    rng = np.random.RandomState(seed)
    n_train = len(train["reward"])
    history: List[Dict[str, float]] = []
    for step in range(1, steps + 1):
        idx = rng.randint(0, n_train, size=min(batch_size, max(n_train, 1)))
        batch = {k: v[idx] for k, v in train.items()}
        info = agent.update(batch, effective_done=effective_done)
        if step % eval_every == 0:
            history.append({"step": step,
                            "val_critic_mse": agent.critic_mse(
                                val, effective_done=effective_done),
                            **info})

    val_mse = agent.critic_mse(val, effective_done=effective_done)
    # 상수예측 기준선: Q ≡ train reward 평균. 이걸 못 이기면 학습이 안 된 것이다.
    baseline = float(((val["reward"] - train["reward"].mean()) ** 2).mean())
    deltas = [agent.delta_y(s) for s in val["policy_state"]]
    support = action_support_report(agent, val["policy_state"], train["delta_y"])
    sequence_metrics = sequence_validation_metrics(
        data, val_rows, np.asarray(deltas, dtype=np.float64), gamma)
    result = RunResult(
        objective=objective, seed=seed, fold=fold, gamma=gamma, steps=steps,
        train_sequences=len(set(data.sequence_id[np.asarray(list(train_rows), int)])),
        val_sequences=len(set(data.sequence_id[np.asarray(list(val_rows), int)])),
        val_critic_mse=val_mse, baseline_constant_mse=baseline,
        mean_abs_delta_y=float(np.mean(np.abs(deltas))) if deltas else float("nan"),
        val_delta_y=[float(v) for v in deltas], history=history,
        sequence_metrics=sequence_metrics, support=support)
    return result, agent


def sequence_validation_metrics(data: Dataset, val_rows: Sequence[int],
                                predicted_delta_y: np.ndarray,
                                gamma: float) -> Dict[str, float]:
    """whole-sequence 단위 validation 지표.

    transition 평균만 보면 "특정 step 에서만 잘하는" 정책을 걸러낼 수 없다. MDP 의 표본
    단위는 sequence 이므로 sequence 별 return 과 step 별 성능을 함께 낸다.
      - behavior_return       : 관측된 reward 의 sequence 별 (할인) 합
      - per_step_reward_*     : step_idx 별 평균 reward 의 최악값 (약한 구간 노출)
      - action_deviation      : 정책 delta_y 와 behavior delta_y 의 평균 절대차
      - worst_sequence_return : 최악 sequence (평균만 좋은 정책을 걸러내는 용도)
    정책을 실제로 굴린 return 이 아니라 **off-policy 진단**이다 — 물리 성능은 현장 평가로만
    확정한다.
    """
    rows = np.asarray(list(val_rows), dtype=int)
    if rows.size == 0:
        return {}
    seq_ids = data.sequence_id[rows]
    rewards = data.reward[rows]
    steps = data.step_idx[rows]
    behavior = data.delta_y[rows]
    returns = []
    for sid in np.unique(seq_ids):
        mask = seq_ids == sid
        order = np.argsort(steps[mask])
        r = rewards[mask][order]
        discount = gamma ** np.arange(len(r)) if gamma > 0 else np.ones(len(r))
        returns.append(float(np.sum(discount * r)))
    per_step = {int(k): float(rewards[steps == k].mean())
                for k in np.unique(steps)}
    return {
        "n_val_sequences": int(len(np.unique(seq_ids))),
        "mean_behavior_return": float(np.mean(returns)),
        "sd_behavior_return": float(np.std(returns, ddof=1)) if len(returns) > 1
        else float("nan"),
        "worst_sequence_return": float(np.min(returns)),
        "worst_step_mean_reward": float(min(per_step.values())),
        "worst_step_idx": int(min(per_step, key=per_step.get)),
        "action_deviation_from_behavior": float(
            np.mean(np.abs(predicted_delta_y - behavior)))
        if len(predicted_delta_y) == len(behavior) else float("nan"),
    }


def load_blind_dataset(data: Dataset, spec: FeatureSpec) -> Dataset:
    """load-blind 기준선: 하중 민감 proprio 를 지우고 offset_y 만 남긴다.

    "정책이 적재 상태를 실제로 읽는가" 를 가리기 위한 대조군이다.
    """
    try:
        keep = spec.indices.index(OFFSET_Y_INDEX)
    except ValueError as exc:                     # FeatureSpec 이 보장하지만 방어적으로
        raise TrainingContractError("feature spec 에 offset_y 가 없다") from exc
    blind = np.zeros_like(data.policy_state)
    blind_next = np.zeros_like(data.next_policy_state)
    blind[:, keep] = data.policy_state[:, keep]
    blind_next[:, keep] = data.next_policy_state[:, keep]
    return Dataset(policy_state=blind, delta_y=data.delta_y, reward=data.reward,
                   raw_reward=data.raw_reward, next_policy_state=blind_next,
                   sequence_done=data.sequence_done, sequence_id=data.sequence_id,
                   step_idx=data.step_idx)


def state_blind_dataset(data: Dataset) -> Dataset:
    """state-blind 기준선: 상태를 전부 0 으로. 정책이 상수로 붕괴한다."""
    return Dataset(policy_state=np.zeros_like(data.policy_state), delta_y=data.delta_y,
                   reward=data.reward, raw_reward=data.raw_reward,
                   next_policy_state=np.zeros_like(data.next_policy_state),
                   sequence_done=data.sequence_done, sequence_id=data.sequence_id,
                   step_idx=data.step_idx)


def run_grouped_cv(data: Dataset, *, objective: str, gamma_mdp: float, hidden: int,
                   delta_y_limit: float, seeds: Sequence[int], steps: int,
                   n_folds: int = 4, split_seed: int = 42, bc_weight: float = 0.0,
                   device: str = "cpu") -> List[RunResult]:
    folds = grouped_split(data.sequence_id, n_folds=n_folds, seed=split_seed)
    results: List[RunResult] = []
    for seed in seeds:
        for fold_idx, (train_rows, val_rows) in enumerate(folds):
            result, _ = train_fold(
                data, train_rows, val_rows, objective=objective, gamma_mdp=gamma_mdp,
                hidden=hidden, delta_y_limit=delta_y_limit, seed=seed, steps=steps,
                fold=fold_idx, bc_weight=bc_weight, device=device)
            results.append(result)
    return results


def seed_action_spread(results: Sequence[RunResult]) -> Dict[str, float]:
    """seed 별 action 출력의 분산. 불안정하면 표본이 부족하다는 신호다."""
    by_seed: Dict[int, List[float]] = {}
    for r in results:
        by_seed.setdefault(r.seed, []).extend(r.val_delta_y)
    means = [float(np.mean(v)) for v in by_seed.values() if v]
    return {"n_seeds": len(by_seed),
            "mean_of_seed_means": float(np.mean(means)) if means else float("nan"),
            "sd_of_seed_means": float(np.std(means, ddof=1)) if len(means) > 1
            else float("nan")}


def learning_curve_by_block(data: Dataset, *, objective: str, gamma_mdp: float,
                            hidden: int, delta_y_limit: float, seeds: Sequence[int],
                            steps: int, block_size: int = 14,
                            n_folds: int = 4, split_seed: int = 42,
                            bc_weight: float = 0.0,
                            device: str = "cpu") -> List[Dict[str, object]]:
    """14 → 28 → … balanced block 단위 학습곡선.

    행 수가 아니라 **독립 episode 수**로 충분성을 판정하기 위한 것이다.
    """
    unique = np.unique(data.sequence_id)
    curve: List[Dict[str, object]] = []
    for n_seq in range(block_size, len(unique) + 1, block_size):
        keep = np.isin(data.sequence_id, unique[:n_seq])
        rows = np.where(keep)[0]
        subset = Dataset(
            policy_state=data.policy_state[rows], delta_y=data.delta_y[rows],
            reward=data.reward[rows], raw_reward=data.raw_reward[rows],
            next_policy_state=data.next_policy_state[rows],
            sequence_done=data.sequence_done[rows],
            sequence_id=data.sequence_id[rows], step_idx=data.step_idx[rows])
        results = run_grouped_cv(subset, objective=objective, gamma_mdp=gamma_mdp,
                                 hidden=hidden, delta_y_limit=delta_y_limit,
                                 seeds=seeds, steps=steps, n_folds=n_folds,
                                 split_seed=split_seed, bc_weight=bc_weight,
                                 device=device)
        curve.append({
            "n_sequences": int(n_seq),
            "n_transitions": int(len(rows)),
            "mean_val_critic_mse": float(np.mean([r.val_critic_mse for r in results])),
            "mean_baseline_mse": float(np.mean([r.baseline_constant_mse for r in results])),
            "mean_r2": float(np.mean([r.r2 for r in results])),
            "mean_worst_sequence_return": float(np.mean(
                [r.sequence_metrics.get("worst_sequence_return", np.nan)
                 for r in results])),
            "mean_inside_behavior_range": float(np.mean(
                [r.support.get("inside_behavior_range", np.nan) for r in results])),
            "mean_saturation": float(np.mean(
                [r.support.get("saturation", np.nan) for r in results])),
            **seed_action_spread(results)})
    return curve


def sufficiency_report(data: Dataset, curve: Sequence[Dict[str, object]],
                       results: Sequence[RunResult]) -> Dict[str, object]:
    """표본 충분성 보고. episode 수를 반드시 명시한다."""
    spread = seed_action_spread(results)
    return {
        "n_transitions": data.n_transitions,
        "n_independent_mdp_episodes": data.n_sequences,
        "note": ("MDP 의 독립 표본 단위는 sequence(episode) 다. transition 수만 보고 "
                 "충분하다고 판정하지 않는다"),
        "learning_curve": list(curve),
        "seed_action_spread": spread,
        "action_support": {
            "mean_inside_behavior_range": float(np.mean(
                [r.support.get("inside_behavior_range", np.nan) for r in results])),
            "mean_saturation": float(np.mean(
                [r.support.get("saturation", np.nan) for r in results])),
        },
        "sequence_validation": {
            "mean_worst_sequence_return": float(np.mean(
                [r.sequence_metrics.get("worst_sequence_return", np.nan)
                 for r in results])),
            "mean_action_deviation_from_behavior": float(np.mean(
                [r.sequence_metrics.get("action_deviation_from_behavior", np.nan)
                 for r in results])),
        },
        "verdict_rule": ("whole-sequence grouped validation 과 seed 안정성이 부족하면 "
                         "14-sequence balanced block 을 추가한다 — 결과를 보고 모델을 "
                         "선택하지 않는다. 평균만 좋은 정책은 채택하지 않고 "
                         "worst_sequence_return·saturation·safety 를 함께 본다"),
    }


def reward_clip_record(data: Dataset, reward_clip: Optional[float]) -> Dict[str, object]:
    """clipping 을 썼으면 raw 와 clipped 를 모두 남긴다."""
    return {
        "reward_clip": reward_clip,
        "n_clipped": int((data.raw_reward < data.reward - 1e-12).sum()
                         + (data.raw_reward > data.reward + 1e-12).sum()),
        "raw_reward_min": float(data.raw_reward.min()),
        "raw_reward_mean": float(data.raw_reward.mean()),
        "clipped_reward_min": float(data.reward.min()),
        "clipped_reward_mean": float(data.reward.mean()),
    }
