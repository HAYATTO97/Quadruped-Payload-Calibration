#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 residual-y 정책: action_dim = 1 인 SAC actor/critic.

기존 `payload_rl.agent` 는 손대지 않는다. Site-A 3D 정책·checkpoint·평가 경로가 그대로
동작해야 하므로, 참외 1D 모드는 **별도 모듈·별도 checkpoint schema** 로 둔다.

`gamma` 는 기본값을 두지 않는다 — 일반 stationary 설정에서 암묵적으로 가져오면
"주 분석이 MDP 인지 bandit 인지"가 조용히 바뀐다 (worklog 2026-08-20 14:53).
반드시 호출부가 명시해야 한다.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from payload_rl.melon_action import (POLICY_ACTION_AXES, POLICY_ACTION_DIM,
                                     ResidualYLimits, manifest_contract)

CHECKPOINT_SCHEMA = "payload_rl.melon_residual_y_checkpoint.v2"
LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0
PRIMARY_OBJECTIVE = "sequence_mdp"
REFERENCE_OBJECTIVE = "horizon1_bandit"


class ResidualYActor(nn.Module):
    """tanh-squashed Gaussian over the **scalar** delta_y."""

    def __init__(self, state_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.mean_head = nn.Linear(hidden, POLICY_ACTION_DIM)
        self.log_std_head = nn.Linear(hidden, POLICY_ACTION_DIM)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(state)
        return self.mean_head(h), self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(state)
        dist = Normal(mean, log_std.exp())
        x = dist.rsample()
        action = torch.tanh(x)
        log_prob = (dist.log_prob(x) - torch.log(1.0 - action.pow(2) + 1e-6)
                    ).sum(dim=-1, keepdim=True)
        return action, log_prob

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.forward(state)[0])


class ResidualYCritic(nn.Module):
    """Twin Q over (state, scalar delta_y)."""

    def __init__(self, state_dim: int, hidden: int = 64):
        super().__init__()
        make = lambda: nn.Sequential(
            nn.Linear(state_dim + POLICY_ACTION_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.q1, self.q2 = make(), make()

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)


@dataclass
class MelonPolicyConfig:
    state_dim: int
    hidden: int
    gamma: float                      # 명시 필수 — 기본값 없음
    delta_y_limit: float
    seed: int
    lr: float = 1e-3
    tau: float = 0.005
    init_alpha: float = 0.2
    target_entropy: Optional[float] = None    # None → -action_dim
    # ── OOD 행동 억제 ──
    # vanilla offline SAC 는 critic 이 과대평가한 미관측 action 으로 actor 를 밀어낸다.
    # 여기서는 delta_y 가 구조적으로 ±delta_y_limit 안이지만, behavior grid 에서 멀리
    # 떨어진 값은 여전히 지지(support) 밖이다. TD3+BC 방식으로 behavior action 에 대한
    # MSE 를 actor loss 에 더해 지지 안에 머물게 한다. 0 이면 vanilla SAC 다.
    bc_weight: float = 0.0
    # Q 값 규모에 대해 정규화할지 (TD3+BC 의 λ = alpha / mean|Q|). 규모가 데이터마다
    # 달라도 같은 bc_weight 가 비슷한 강도로 동작하게 한다.
    bc_normalize: bool = True


class MelonResidualYAgent:
    """1D residual-y SAC. `effective_done` 로 MDP/bandit 목적을 갈아 끼운다."""

    def __init__(self, config: MelonPolicyConfig, device: str = "cpu"):
        if config.gamma is None:
            raise ValueError("gamma 를 명시해야 한다 (stationary 설정에서 가져오지 않는다)")
        self.config = config
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.actor = ResidualYActor(config.state_dim, config.hidden).to(self.device)
        self.critic = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.critic_target = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=config.lr)
        self.log_alpha = torch.tensor(
            float(np.log(config.init_alpha)), device=self.device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=config.lr)
        self.target_entropy = (config.target_entropy
                               if config.target_entropy is not None
                               else -float(POLICY_ACTION_DIM))
        # tanh 출력을 실제 delta_y 단위로 되돌리는 배율. 한계와 같게 두어 정책이
        # 구조적으로 delta 한계를 넘지 못하게 한다.
        self.action_scale = float(config.delta_y_limit)
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def delta_y(self, policy_state: np.ndarray) -> float:
        """결정론적 delta_y (실제 단위)."""
        with torch.no_grad():
            s = torch.as_tensor(np.atleast_2d(policy_state), dtype=torch.float32,
                                device=self.device)
            return float(self.actor.deterministic(s)[0, 0].item() * self.action_scale)

    def update(self, batch: Dict[str, np.ndarray], *, effective_done: bool | None = None
               ) -> Dict[str, float]:
        """한 gradient step.

        effective_done=None → batch 의 `sequence_done` 을 쓴다 (sequence MDP).
        effective_done=True → 모든 transition 을 terminal 로 본다 (horizon-1 bandit).
        """
        to = lambda x, dtype=torch.float32: torch.as_tensor(
            x, dtype=dtype, device=self.device)
        s = to(batch["policy_state"])
        a_real = to(batch["delta_y"]).reshape(-1, 1)
        a_norm = (a_real / self.action_scale).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        r = to(batch["reward"]).reshape(-1, 1)
        s2 = to(batch["next_policy_state"])
        if effective_done is True:
            d = torch.ones_like(r)
        else:
            d = to(batch["sequence_done"]).reshape(-1, 1)

        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            q1t, q2t = self.critic_target(s2, a2)
            target_v = torch.min(q1t, q2t) - self.alpha * logp2
            y = r + (1.0 - d) * self.config.gamma * target_v

        q1, q2 = self.critic(s, a_norm)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        a_new, logp = self.actor.sample(s)
        q1n, q2n = self.critic(s, a_new)
        q_new = torch.min(q1n, q2n)
        actor_loss = (self.alpha.detach() * logp - q_new).mean()
        bc_loss = torch.zeros((), device=self.device)
        if self.config.bc_weight > 0.0:
            # 지지 안에 머물게 하는 항. 정규화 계수는 Q 규모에 대해 상대적으로 잡는다.
            scale = (self.config.bc_weight
                     / (q_new.abs().mean().detach() + 1e-6)
                     if self.config.bc_normalize else self.config.bc_weight)
            bc_loss = F.mse_loss(a_new, a_norm)
            actor_loss = scale * actor_loss + bc_loss
        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.config.tau).add_(self.config.tau * p.data)
        self.update_count += 1
        return {"critic_loss": float(critic_loss.item()),
                "actor_loss": float(actor_loss.item()),
                "bc_loss": float(bc_loss.item()),
                "alpha": float(self.alpha.item()),
                "q_mean": float(q_new.mean().item())}

    @torch.no_grad()
    def critic_mse(self, batch: Dict[str, np.ndarray], *,
                   effective_done: bool | None = None) -> float:
        """검증용 Q regression MSE (같은 target 정의를 사용한다)."""
        to = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        s, s2 = to(batch["policy_state"]), to(batch["next_policy_state"])
        a_norm = (to(batch["delta_y"]).reshape(-1, 1) / self.action_scale
                  ).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        r = to(batch["reward"]).reshape(-1, 1)
        d = (torch.ones_like(r) if effective_done is True
             else to(batch["sequence_done"]).reshape(-1, 1))
        a2, logp2 = self.actor.sample(s2)
        q1t, q2t = self.critic_target(s2, a2)
        y = r + (1.0 - d) * self.config.gamma * (torch.min(q1t, q2t) - self.alpha * logp2)
        q1, q2 = self.critic(s, a_norm)
        return float((0.5 * (F.mse_loss(q1, y) + F.mse_loss(q2, y))).item())

    # ── 저장/로드 ────────────────────────────────────────────────────────
    def save(self, path: str, *, objective: str, limits: ResidualYLimits,
             feature_meta: Dict[str, object], normalization: Dict[str, object],
             dataset_sha256: str, schedule_sha256: str,
             extra: Optional[Dict[str, object]] = None) -> Dict[str, object]:
        if objective not in (PRIMARY_OBJECTIVE, REFERENCE_OBJECTIVE):
            raise ValueError(f"objective 는 {PRIMARY_OBJECTIVE} 또는 "
                             f"{REFERENCE_OBJECTIVE} 여야 한다")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        manifest = {
            "schema": CHECKPOINT_SCHEMA,
            **manifest_contract(limits),
            "gamma": self.config.gamma,
            "objective": objective,
            "primary_objective": PRIMARY_OBJECTIVE,
            "reference_objective": REFERENCE_OBJECTIVE,
            "features": feature_meta,
            "normalization": normalization,
            "dataset_sha256": dataset_sha256,
            "sequence_schedule_sha256": schedule_sha256,
            "seed": self.config.seed,
            "architecture": {"hidden": self.config.hidden,
                             "policy_state_dim": self.config.state_dim,
                             "policy_action_dim": POLICY_ACTION_DIM,
                             "policy_action_axes": list(POLICY_ACTION_AXES)},
            "action_scale_delta_y": self.action_scale,
            "ood_regularization": {"bc_weight": self.config.bc_weight,
                                   "bc_normalize": self.config.bc_normalize},
            "update_count": self.update_count,
        }
        if extra:
            manifest.update(extra)
        torch.save({"manifest": manifest,
                    "actor": self.actor.state_dict(),
                    "critic": self.critic.state_dict(),
                    "critic_target": self.critic_target.state_dict(),
                    "log_alpha": self.log_alpha.detach().cpu()}, path)
        with open(path + ".manifest.json", "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        return manifest

    @classmethod
    def load(cls, path: str, device: str = "cpu"
             ) -> Tuple["MelonResidualYAgent", Dict[str, object]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        manifest = ckpt["manifest"]
        if manifest.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"checkpoint schema 가 {manifest.get('schema')} "
                             f"— {CHECKPOINT_SCHEMA} 이어야 한다")
        if manifest["policy_action_dim"] != POLICY_ACTION_DIM:
            raise ValueError("참외 checkpoint 의 policy_action_dim 이 1 이 아니다")
        arch = manifest["architecture"]
        agent = cls(MelonPolicyConfig(
            state_dim=int(arch["policy_state_dim"]), hidden=int(arch["hidden"]),
            gamma=float(manifest["gamma"]),
            delta_y_limit=float(manifest["delta_y_limit"]),
            seed=int(manifest["seed"]),
            bc_weight=float((manifest.get("ood_regularization") or {})
                            .get("bc_weight", 0.0)),
            bc_normalize=bool((manifest.get("ood_regularization") or {})
                              .get("bc_normalize", True))), device=device)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.critic_target.load_state_dict(ckpt["critic_target"])
        agent.log_alpha = ckpt["log_alpha"].to(agent.device).requires_grad_(True)
        agent.alpha_optim = torch.optim.Adam([agent.log_alpha], lr=agent.config.lr)
        agent.update_count = int(manifest.get("update_count", 0))
        return agent, manifest


@torch.no_grad()
def action_support_report(agent: "MelonResidualYAgent", policy_states: np.ndarray,
                          behavior_delta_y: np.ndarray, *,
                          saturation_frac: float = 0.95) -> Dict[str, float]:
    """정책 action 이 관측된 behavior 분포 안에 있는지, 한계에 붙었는지 본다.

    OOD 억제가 실제로 작동하는지 확인하는 지표다. `saturation` 은 |delta_y| 가
    한계의 95% 이상인 비율 — 1 에 가까우면 정책이 경계로 밀려난 것이다.
    """
    deltas = np.array([agent.delta_y(s) for s in np.atleast_2d(policy_states)])
    lo, hi = float(np.min(behavior_delta_y)), float(np.max(behavior_delta_y))
    limit = agent.action_scale
    return {
        "mean_delta_y": float(deltas.mean()),
        "sd_delta_y": float(deltas.std()),
        "inside_behavior_range": float(np.mean((deltas >= lo) & (deltas <= hi))),
        "behavior_min": lo, "behavior_max": hi,
        "saturation": float(np.mean(np.abs(deltas) >= saturation_frac * limit)),
        "mean_abs_gap_to_nearest_behavior": float(np.mean(
            [np.min(np.abs(behavior_delta_y - d)) for d in deltas])),
    }


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
