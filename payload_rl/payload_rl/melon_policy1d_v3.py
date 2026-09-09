#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 1D 정책 — SAC+BC(계수 분리) · IQL · 5-seed median-action ensemble · fail-closed loader.

계약 §6. v2 `bc_weight` 는 actor loss 를 `scale*actor + bc` 로 섞어 이름과 식이 다르게 읽힌다. v3 는

    actor_loss = rl_term_scale * mean(alpha * log_pi - Q_min(s, a_pi))  +  bc_loss_coef * mean((a_pi - a_behavior)^2)

로 두 계수를 **manifest 에 식 그대로** 기록한다(a 는 tanh 정규화 좌표, 실제 delta = a * delta_y_limit).
네트워크는 v2 `ResidualYActor/ResidualYCritic` 를 재사용한다(v2 파일 수정 없음).

checkpoint loader 는 로드 전에 `features` 가 v3 계약(금지 키 없음)을 지키는지 검사한다(fail-closed).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import os
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from payload_rl.melon_features_v3 import FeatureSpecV3, assert_actor_manifest_clean
from payload_rl.melon_policy1d import POLICY_ACTION_DIM, ResidualYActor, ResidualYCritic

CHECKPOINT_SCHEMA_V3 = "payload_rl.melon_residual_y_checkpoint.v3"
ENSEMBLE_SCHEMA_V3 = "payload_rl.melon_median_ensemble.v3"
OBJ_PRIMARY = "sequence_sac_bc_gamma_primary"
OBJ_SENS_GAMMA = "sequence_sac_bc_gamma_sensitivity"
OBJ_BANDIT = "horizon1_bandit_gamma0"
OBJ_IQL = "sequence_iql"
ACTOR_LOSS_FORMULA = ("actor_loss = rl_term_scale * mean(alpha*log_pi - min(Q1,Q2)(s,a_pi)) "
                      "+ bc_loss_coef * mean((a_pi - a_behavior)^2)  [a in tanh units; delta_y = a * delta_y_limit]")


class PolicyContractError(ValueError):
    pass


@dataclass
class MelonPolicyConfigV3:
    state_dim: int
    hidden: int
    gamma: float
    delta_y_limit: float
    seed: int
    rl_term_scale: float = 1.0
    bc_loss_coef: float = 1.0
    lr: float = 1e-3
    tau: float = 0.005
    init_alpha: float = 0.2
    target_entropy: Optional[float] = None

    def __post_init__(self):
        if self.gamma is None or not 0.0 <= float(self.gamma) < 1.0:
            raise PolicyContractError(f"gamma 는 [0,1) 에서 명시해야 한다 ({self.gamma})")
        if self.delta_y_limit is None or float(self.delta_y_limit) <= 0:
            raise PolicyContractError("delta_y_limit 은 승인된 양수여야 한다 (TBD 상태로 학습 불가)")
        if self.rl_term_scale < 0 or self.bc_loss_coef < 0:
            raise PolicyContractError("rl_term_scale / bc_loss_coef 는 음수가 될 수 없다")


class MelonResidualYAgentV3:
    """SAC+BC(계수 분리). `effective_done=True` 면 horizon-1 bandit 목적(gamma 무시)."""

    def __init__(self, config: MelonPolicyConfigV3, device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.actor = ResidualYActor(config.state_dim, config.hidden).to(self.device)
        self.critic = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.critic_target = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=config.lr)
        self.log_alpha = torch.tensor(float(np.log(config.init_alpha)), device=self.device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=config.lr)
        self.target_entropy = config.target_entropy if config.target_entropy is not None else -float(POLICY_ACTION_DIM)
        self.action_scale = float(config.delta_y_limit)
        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    def delta_y(self, policy_state: np.ndarray) -> float:
        with torch.no_grad():
            s = torch.as_tensor(np.atleast_2d(policy_state), dtype=torch.float32, device=self.device)
            return float(self.actor.deterministic(s)[0, 0].item() * self.action_scale)

    def _to(self, x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def update(self, batch: Mapping[str, np.ndarray], *, effective_done: Optional[bool] = None) -> Dict[str, float]:
        s = self._to(batch["policy_state"])
        a_real = self._to(batch["delta_y"]).reshape(-1, 1)
        a_norm = (a_real / self.action_scale).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        r = self._to(batch["reward"]).reshape(-1, 1)
        s2 = self._to(batch["next_policy_state"])
        d = torch.ones_like(r) if effective_done is True else self._to(batch["sequence_done"]).reshape(-1, 1)
        gamma = 0.0 if effective_done is True else self.config.gamma
        with torch.no_grad():
            a2, logp2 = self.actor.sample(s2)
            q1t, q2t = self.critic_target(s2, a2)
            y = r + (1.0 - d) * gamma * (torch.min(q1t, q2t) - self.alpha * logp2)
        q1, q2 = self.critic(s, a_norm)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_optim.zero_grad(); critic_loss.backward(); self.critic_optim.step()

        a_new, logp = self.actor.sample(s)
        q_new = torch.min(*self.critic(s, a_new))
        rl_term = (self.alpha.detach() * logp - q_new).mean()
        bc_term = F.mse_loss(a_new, a_norm)
        actor_loss = self.config.rl_term_scale * rl_term + self.config.bc_loss_coef * bc_term
        self.actor_optim.zero_grad(); actor_loss.backward(); self.actor_optim.step()

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad(); alpha_loss.backward(); self.alpha_optim.step()
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.config.tau).add_(self.config.tau * p.data)
        self.update_count += 1
        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item()),
                "rl_term": float(rl_term.item()), "bc_term": float(bc_term.item()),
                "alpha": float(self.alpha.item()), "q_mean": float(q_new.mean().item())}

    @torch.no_grad()
    def critic_mse(self, batch: Mapping[str, np.ndarray], *, effective_done: Optional[bool] = None) -> float:
        s, s2 = self._to(batch["policy_state"]), self._to(batch["next_policy_state"])
        a_norm = (self._to(batch["delta_y"]).reshape(-1, 1) / self.action_scale).clamp(-1 + 1e-6, 1 - 1e-6)
        r = self._to(batch["reward"]).reshape(-1, 1)
        d = torch.ones_like(r) if effective_done is True else self._to(batch["sequence_done"]).reshape(-1, 1)
        gamma = 0.0 if effective_done is True else self.config.gamma
        a2, logp2 = self.actor.sample(s2)
        y = r + (1.0 - d) * gamma * (torch.min(*self.critic_target(s2, a2)) - self.alpha * logp2)
        q1, q2 = self.critic(s, a_norm)
        return float((0.5 * (F.mse_loss(q1, y) + F.mse_loss(q2, y))).item())

    def manifest(self, *, objective: str, spec: FeatureSpecV3, normalization: Mapping[str, object],
                 dataset_sha256: str, schedule_sha256: str, extra: Optional[Mapping[str, object]] = None) -> Dict[str, object]:
        m = {"schema": CHECKPOINT_SCHEMA_V3, "objective": objective, "gamma": self.config.gamma,
             "actor_loss_formula": ACTOR_LOSS_FORMULA, "rl_term_scale": self.config.rl_term_scale,
             "bc_loss_coef": self.config.bc_loss_coef, "features": spec.meta(), "normalization": dict(normalization),
             "dataset_sha256": dataset_sha256, "schedule_sha256": schedule_sha256, "seed": self.config.seed,
             "architecture": {"hidden": self.config.hidden, "policy_state_dim": self.config.state_dim,
                              "policy_action_dim": POLICY_ACTION_DIM},
             "action_scale_delta_y": self.action_scale, "delta_y_limit": self.config.delta_y_limit,
             "update_count": self.update_count, "policy_kind": "sac_bc"}
        if extra:
            m.update(extra)
        return m

    def save(self, path: str, manifest: Mapping[str, object]) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"manifest": dict(manifest), "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "critic_target": self.critic_target.state_dict(), "log_alpha": self.log_alpha.detach().cpu()}, path)
        with open(path + ".manifest.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2, default=float)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> Tuple["MelonResidualYAgentV3", Dict[str, object]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        m = ckpt["manifest"]
        if m.get("schema") != CHECKPOINT_SCHEMA_V3:
            raise PolicyContractError(f"checkpoint schema {m.get('schema')!r} — {CHECKPOINT_SCHEMA_V3} 이어야 한다")
        assert_actor_manifest_clean(m)                   # 금지 키 → 로드 거부 (가중치를 읽기 전에)
        if int(m["architecture"]["policy_action_dim"]) != POLICY_ACTION_DIM:
            raise PolicyContractError("policy_action_dim 이 1 이 아니다")
        arch = m["architecture"]
        agent = cls(MelonPolicyConfigV3(state_dim=int(arch["policy_state_dim"]), hidden=int(arch["hidden"]),
                                        gamma=float(m["gamma"]), delta_y_limit=float(m["delta_y_limit"]),
                                        seed=int(m["seed"]), rl_term_scale=float(m["rl_term_scale"]),
                                        bc_loss_coef=float(m["bc_loss_coef"])), device=device)
        agent.actor.load_state_dict(ckpt["actor"]); agent.critic.load_state_dict(ckpt["critic"])
        agent.critic_target.load_state_dict(ckpt["critic_target"])
        agent.log_alpha = ckpt["log_alpha"].to(agent.device).requires_grad_(True)
        agent.update_count = int(m.get("update_count", 0))
        return agent, m


# ── IQL (1D, deterministic actor, expectile V) ──────────────────────────────────
class _MLP(nn.Module):
    def __init__(self, din, dout, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, dout))

    def forward(self, x):
        return self.net(x)


class MelonIQLAgentV3:
    """Implicit Q-Learning 1D: Q(s,a)·V(s) expectile 회귀, advantage-weighted regression actor(결정론적)."""

    def __init__(self, config: MelonPolicyConfigV3, *, expectile: float = 0.7, beta: float = 3.0, device: str = "cpu"):
        self.config, self.expectile, self.beta = config, float(expectile), float(beta)
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.q = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.q_target = ResidualYCritic(config.state_dim, config.hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.v = _MLP(config.state_dim, 1, config.hidden).to(self.device)
        self.actor = _MLP(config.state_dim, POLICY_ACTION_DIM, config.hidden).to(self.device)
        self.opt_q = torch.optim.Adam(self.q.parameters(), lr=config.lr)
        self.opt_v = torch.optim.Adam(self.v.parameters(), lr=config.lr)
        self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=config.lr)
        self.action_scale = float(config.delta_y_limit)
        self.update_count = 0

    def delta_y(self, policy_state: np.ndarray) -> float:
        with torch.no_grad():
            s = torch.as_tensor(np.atleast_2d(policy_state), dtype=torch.float32, device=self.device)
            return float(torch.tanh(self.actor(s))[0, 0].item() * self.action_scale)

    def update(self, batch: Mapping[str, np.ndarray], *, effective_done: Optional[bool] = None) -> Dict[str, float]:
        to = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        s, s2 = to(batch["policy_state"]), to(batch["next_policy_state"])
        a = (to(batch["delta_y"]).reshape(-1, 1) / self.action_scale).clamp(-1 + 1e-6, 1 - 1e-6)
        r = to(batch["reward"]).reshape(-1, 1)
        d = torch.ones_like(r) if effective_done is True else to(batch["sequence_done"]).reshape(-1, 1)
        with torch.no_grad():
            q_t = torch.min(*self.q_target(s, a))
            v2 = self.v(s2)
            y = r + (1.0 - d) * self.config.gamma * v2
        # V: expectile regression on Q_target - V
        v = self.v(s)
        diff = q_t - v
        w = torch.abs(self.expectile - (diff < 0).float())
        v_loss = (w * diff.pow(2)).mean()
        self.opt_v.zero_grad(); v_loss.backward(); self.opt_v.step()
        q1, q2 = self.q(s, a)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_q.zero_grad(); q_loss.backward(); self.opt_q.step()
        with torch.no_grad():
            adv = (q_t - self.v(s)).clamp(max=20.0 / self.beta)
            weights = torch.exp(self.beta * adv).clamp(max=100.0)
        pi = torch.tanh(self.actor(s))
        pi_loss = (weights * (pi - a).pow(2)).mean()
        self.opt_pi.zero_grad(); pi_loss.backward(); self.opt_pi.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_target.parameters()):
                pt.data.mul_(1.0 - self.config.tau).add_(self.config.tau * p.data)
        self.update_count += 1
        return {"q_loss": float(q_loss.item()), "v_loss": float(v_loss.item()), "pi_loss": float(pi_loss.item())}


# ── median ensemble ──────────────────────────────────────────────────────────────
class MedianActionEnsemble:
    """seed 별 결정론적 정책의 step 별 median action. T6 결과로 seed 를 고르지 않는다 — 전부 쓴다."""

    def __init__(self, agents: Sequence, *, member_manifests: Sequence[Mapping[str, object]] = ()):
        if len(agents) < 3 or len(agents) % 2 == 0:
            raise PolicyContractError(f"ensemble 은 홀수·3개 이상이어야 median 이 정의된다 ({len(agents)})")
        self.agents = list(agents)
        self.member_manifests = list(member_manifests)
        scales = {round(float(a.action_scale), 12) for a in self.agents}
        if len(scales) != 1:
            raise PolicyContractError("멤버의 delta_y_limit 가 서로 다르다")

    def member_deltas(self, policy_state: np.ndarray) -> List[float]:
        return [float(a.delta_y(policy_state)) for a in self.agents]

    def delta_y(self, policy_state: np.ndarray) -> float:
        return float(np.median(self.member_deltas(policy_state)))

    def manifest(self, *, spec: FeatureSpecV3, member_paths: Sequence[str], member_sha256: Sequence[str]) -> Dict[str, object]:
        return {"schema": ENSEMBLE_SCHEMA_V3, "rule": "componentwise median of deterministic member actions (1D → median)",
                "n_members": len(self.agents), "member_paths": list(member_paths), "member_sha256": list(member_sha256),
                "member_seeds": [int(getattr(a.config, "seed", -1)) for a in self.agents],
                "features": spec.meta(), "delta_y_limit": float(self.agents[0].action_scale),
                "selection_rule": "all five primary seeds retrained on full D10; no seed selection by T6"}


def load_ensemble(manifest_path: str, device: str = "cpu") -> Tuple[MedianActionEnsemble, Dict[str, object]]:
    with open(manifest_path, encoding="utf-8") as fh:
        m = json.load(fh)
    if m.get("schema") != ENSEMBLE_SCHEMA_V3:
        raise PolicyContractError(f"ensemble schema {m.get('schema')!r}")
    assert_actor_manifest_clean(m)
    from payload_rl.melon_policy1d import sha256_file
    agents, mans = [], []
    for path, sha in zip(m["member_paths"], m["member_sha256"]):
        if sha256_file(path) != sha:
            raise PolicyContractError(f"member checkpoint hash 불일치: {path}")
        a, mm = MelonResidualYAgentV3.load(path, device=device)
        agents.append(a); mans.append(mm)
    return MedianActionEnsemble(agents, member_manifests=mans), m
