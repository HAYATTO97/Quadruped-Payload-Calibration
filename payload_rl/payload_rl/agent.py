#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/agent.py — SAC (Soft Actor-Critic) for V60 payload calibration

Online, offline 학습 모두 지원한다.
  - select_action(): policy forward (GPU/CPU)
  - update(): replay buffer batch 로 gradient step 한 번
  - save/load checkpoint

네트워크는 작은 MLP 라 Orin GPU 기준 inference 1ms 미만, update 5ms 미만.
"""

import os
import warnings
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from payload_rl.mdp import STATE_DIM, ACTION_DIM

# ── Defaults ──
# lr 3e-4 는 SAC 원논문(Haarnoja 2018) 표준값. 작은 buffer(~300 transitions)
# 에서 3e-3 을 쓰면 critic over-fit 이 빨라져 train-eval gap 의 직접 원인이 됐다.
HIDDEN_DIM = 256
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
LR_ALPHA = 3e-4
TAU = 0.005
GAMMA = 0.99
INIT_ALPHA = 0.2
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0


def checkpoint_arch(ckpt: dict) -> dict:
    """ckpt 가 **어떤 망·어떤 action scale 로 학습됐는지** 돌려준다.

    ckpt 를 받는 쪽이 자기 설정으로 망을 지어 놓고 load 하면, 폭이 다를 때
    `load_state_dict` 가 size mismatch 로 죽는다. 그걸 호출부가 삼키면 **학습된 적 없는
    망이 그대로 평가에 쓰인다** — 2026-08-11 에 실제로 그렇게 됐다 (config hidden_dim 128
    vs train.py --hidden 기본 256. 06-12·08-07·08-11 세 평가가 전부 무작위 정책이었다).
    그래서 "ckpt 가 자기 구조를 들고 다니게" 하고, 받는 쪽은 이 값으로 망을 짓는다.

    hidden/state_dim/action_dim 은 저장돼 있지 않아도 **가중치 모양에서 복원된다**
    (구 ckpt 호환). action_scale/bias 는 가중치에 흔적이 없어 복원 불가다 —
    `legacy_scale=True` 로 알리고, 받는 쪽이 자기 값을 쓰되 그 사실을 로그에 남긴다.
    구 ckpt 의 실제 학습 스케일은 `train.py._action_bounds_from_data()` (버퍼 min/max ±5%)
    라 config 값과 다르다: 08-11 b_fixed 는 dy 0.0871 vs 0.08 (8% 차),
    06-12 clean82 는 dm 1.088 vs 2.0 (**84% 차**). 재학습하면 정확해진다.
    """
    arch = dict(ckpt.get("arch") or {})
    sd = ckpt.get("actor") or ckpt.get("policy") or {}

    # 저장돼 있으면 그대로, 없으면 가중치 모양에서 복원
    w_in = sd.get("net.0.weight")
    w_mean = sd.get("mean_head.weight")
    if w_in is not None:
        arch.setdefault("hidden", int(w_in.shape[0]))
        arch.setdefault("state_dim", int(w_in.shape[1]))
    if w_mean is not None:
        arch.setdefault("action_dim", int(w_mean.shape[0]))

    def _np(key):
        v = ckpt.get(key, arch.get(key))
        if v is None:
            return None
        return np.asarray(v.detach().cpu() if torch.is_tensor(v) else v,
                          dtype=np.float32)

    scale, bias = _np("action_scale"), _np("action_bias")
    arch["action_scale"] = scale
    arch["action_bias"] = bias
    arch["legacy_scale"] = scale is None or bias is None
    return arch


def _mlp(in_dim: int, out_dim: int, hidden: int = HIDDEN_DIM) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )



def manifest_sha256(manifest: dict) -> str:
    """training manifest 의 정규 hash — ckpt 내부와 sidecar 가 **같은 값**을 가져야 한다.

    키 순서·공백에 무관하게 같은 값이 나오도록 `sort_keys` 로 직렬화한다 (F3).
    """
    import hashlib
    import json as _json
    blob = _json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


class GaussianPolicy(nn.Module):
    """Tanh-squashed Gaussian policy."""

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden, action_dim)
        self.log_std_head = nn.Linear(hidden, action_dim)

    def forward(self, state: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(state)
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, state: torch.Tensor,
               action_scale: torch.Tensor = None
               ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (tanh-squashed action, log_prob).

        action_scale: 주면 real-scale action y = action_scale * tanh(x) + bias
            기준 log_prob 으로 보정한다. |dy/dx| = action_scale * (1 - tanh²(x))
            이므로 log p(y) = log p(x) - log(1-tanh²) - sum(log(action_scale)).
            없으면 tanh-squashed action ∈ [-1, 1] 기준 log_prob (이전 호환).
        """
        mean, log_std = self.forward(state)
        std = log_std.exp()
        dist = Normal(mean, std)
        x_t = dist.rsample()  # reparameterization trick
        action = torch.tanh(x_t)

        # log_prob with tanh correction
        log_prob = dist.log_prob(x_t) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        # action rescaling Jacobian 으로 real-scale 기준 log_prob 보정
        if action_scale is not None:
            log_prob = log_prob - torch.log(action_scale + 1e-6).sum()
        return action, log_prob

    def deterministic(self, state: torch.Tensor) -> torch.Tensor:
        mean, _ = self.forward(state)
        return torch.tanh(mean)


class TwinQCritic(nn.Module):
    """Twin Q-networks for clipped double-Q."""

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM,
                 hidden: int = HIDDEN_DIM):
        super().__init__()
        self.q1 = _mlp(state_dim + action_dim, 1, hidden)
        self.q2 = _mlp(state_dim + action_dim, 1, hidden)

    def forward(self, state: torch.Tensor, action: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)

    def q1_forward(self, state: torch.Tensor, action: torch.Tensor
                   ) -> torch.Tensor:
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa)


class ObsNorm:
    """상태 whitening (z-score + 죽은 차원 마스크).

    **가중치에 접어 넣어 저장한다** — ckpt 를 받는 쪽(sac_calibrator)은 여전히 raw
    35D 상태를 그대로 넣으면 된다. 평가 경로를 건드리지 않으려는 의도다.
    첫 Linear 층이 W·((s-μ)/σ·mask) + b 를 계산하므로
        W' = W·mask/σ,  b' = b - W'·μ
    로 바꾸면 raw s 를 받아 같은 값을 낸다 (수학적으로 동일, 근사 아님).

    죽은 차원(σ≈0)은 mask=0 으로 지운다. 2026-08-19 Site-A 100표본에서는 35D 중
    21개가 상수이거나 sd≈2e-4 인 수치잡음이었고, 이걸 그대로 넣으면 critic 이
    상수예측보다 나빠졌다 (hold-out R² −3.2).

    주의: 접어 넣은 ckpt 의 optimizer state 는 접기 전 가중치 기준이라 학습 재개용이
    아니다. `obs_norm_folded=True` 로 표시해 둔다.
    """

    def __init__(self, mean: np.ndarray, std: np.ndarray, dead_eps: float = 1e-3):
        mean = np.asarray(mean, dtype=np.float64)
        std = np.asarray(std, dtype=np.float64)
        self.mask = (std > dead_eps).astype(np.float64)
        # 죽은 차원은 mask 로 지우니 σ 는 0 나눗셈만 피하면 된다
        self.std = np.where(self.mask > 0, std, 1.0)
        self.mean = mean
        self.dead_eps = float(dead_eps)

    @property
    def dead_dims(self) -> list:
        return np.where(self.mask == 0)[0].tolist()

    def apply(self, states: np.ndarray) -> np.ndarray:
        """학습 중 쓰는 정규화 (numpy)."""
        return (((states - self.mean) / self.std) * self.mask).astype(np.float32)

    def meta(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "mask": self.mask.tolist(),
            "dead_eps": self.dead_eps,
            "dead_dims": self.dead_dims,
        }

    def fold_into(self, state_dict: dict, prefixes, state_dim: int) -> None:
        """state_dict 의 첫 Linear 층들에 정규화를 접어 넣는다 (in-place).

        prefixes: 첫 층 이름들 (actor 는 "net.0", critic 은 "q1.0"·"q2.0").
        상태는 항상 입력 벡터의 앞 state_dim 열이다 (critic 은 [s, a] concat).
        """
        mu = torch.tensor(self.mean, dtype=torch.float32)
        inv = torch.tensor(self.mask / self.std, dtype=torch.float32)
        for prefix in prefixes:
            wk, bk = f"{prefix}.weight", f"{prefix}.bias"
            if wk not in state_dict:
                raise KeyError(f"첫 층을 못 찾았다: {wk} (접기 대상 {prefixes})")
            W = state_dict[wk].detach().cpu().clone()
            b = state_dict[bk].detach().cpu().clone()
            Ws = W[:, :state_dim] * inv          # W' = W·mask/σ (열 방향 broadcast)
            b = b - Ws @ mu                      # b' = b - W'·μ
            W[:, :state_dim] = Ws
            state_dict[wk], state_dict[bk] = W, b


class ArchCheckMixin:
    """ckpt 구조·action scale 을 저장하고 검사하는 공통부 (SAC / TD3+BC 공유).

    `self.actor`(GaussianPolicy) 와 `self.action_scale/bias` 를 전제로 한다.
    """

    def arch(self) -> dict:
        """이 agent 가 지어진 구조. ckpt 에 같이 저장해 받는 쪽이 재현할 수 있게 한다."""
        return {
            "hidden": int(self.actor.mean_head.in_features),
            "state_dim": int(self.actor.net[0].in_features),
            "action_dim": int(self.actor.mean_head.out_features),
        }

    def assert_arch_match(self, ckpt: dict, where: str = "") -> dict:
        """ckpt 구조가 이 agent 와 같은지 확인한다. 다르면 **즉시 실패**시킨다.

        조용히 넘어가면 학습 안 된 망으로 평가하게 된다 (`checkpoint_arch` 주석 참조).
        """
        want, got = self.arch(), checkpoint_arch(ckpt)
        bad = [k for k in ("hidden", "state_dim", "action_dim")
               if got.get(k) is not None and got[k] != want[k]]
        if bad:
            detail = ", ".join(f"{k}: ckpt {got[k]} vs 현재 {want[k]}" for k in bad)
            raise ValueError(
                f"체크포인트 구조 불일치{' (' + where + ')' if where else ''} — {detail}. "
                "ckpt 구조로 agent 를 다시 지은 뒤 load 해야 한다 "
                "(hidden=..., action_low/high=...). "
                "구조가 다른 채로 진행하면 학습되지 않은 망이 쓰인다.")
        return got

    def apply_ckpt_action_scale(self, arch: dict) -> bool:
        """ckpt 에 저장된 action scale 을 적용한다. 적용했으면 True.

        actor 의 tanh 출력을 실제 단위로 되돌리는 배율이라, 학습 때와 다르면
        **정책이 낸 크기가 그대로 틀어진다** (구 ckpt 는 값이 없어 False 를 돌려준다).
        """
        scale, bias = arch.get("action_scale"), arch.get("action_bias")
        if scale is None or bias is None:
            return False
        self.action_scale = torch.FloatTensor(scale).to(self.device)
        self.action_bias = torch.FloatTensor(bias).to(self.device)
        return True


class SACAgent(ArchCheckMixin):
    """Online/offline SAC agent.

    Args:
        action_low/high: numpy arrays for action rescaling.
            policy outputs tanh ∈ [-1,1] → rescaled to [low, high].
    """

    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = ACTION_DIM,
                 hidden: int = HIDDEN_DIM,
                 lr_actor: float = LR_ACTOR,
                 lr_critic: float = LR_CRITIC,
                 lr_alpha: float = LR_ALPHA,
                 gamma: float = GAMMA,
                 weight_decay: float = 0.0,
                 tau: float = TAU,
                 init_alpha: float = INIT_ALPHA,
                 action_low: np.ndarray = None,
                 action_high: np.ndarray = None,
                 entropy_coords: str = "normalized",
                 device: str = "auto"):

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Action scaling: tanh [-1,1] → [low, high]
        if action_low is None:
            action_low = np.array([-0.03, -0.03, -0.5], dtype=np.float32)
        if action_high is None:
            action_high = np.array([0.03, 0.03, 0.5], dtype=np.float32)
        self.action_scale = torch.FloatTensor(
            (action_high - action_low) / 2.0).to(self.device)
        self.action_bias = torch.FloatTensor(
            (action_high + action_low) / 2.0).to(self.device)

        self.gamma = gamma
        self.tau = tau

        # Networks
        self.actor = GaussianPolicy(state_dim, action_dim, hidden).to(self.device)
        self.critic = TwinQCritic(state_dim, action_dim, hidden).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim, hidden).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        # weight_decay: 80 표본에 35D 상태를 넣으면 망이 잡음을 암기한다. 상태 경로를
        # 0 으로 수축시키는 정칙화라, 무게가 변해 상태에 실제 신호가 생기면 그때 살아난다.
        self.actor_optim = torch.optim.AdamW(self.actor.parameters(), lr=lr_actor,
                                             weight_decay=weight_decay)
        self.critic_optim = torch.optim.AdamW(self.critic.parameters(), lr=lr_critic,
                                              weight_decay=weight_decay)

        # ── 엔트로피 좌표계 (2026-08-21 결함 수정) ──────────────────────
        # `target_entropy = -action_dim` 은 **정규화 좌표**(tanh ∈ [-1,1]) 기준값이다.
        # 그런데 `GaussianPolicy.sample(action_scale=...)` 는 실좌표 log_pi 를 준다.
        # 둘을 섞으면 alpha 목표가 공학 단위에 의존하고, action box 가 작으면
        # **달성 불가능**해져 alpha 가 상한 없이 커진다:
        #   실좌표 최소 log_pi = -log(box 부피). O100 의 box(±0.04,±0.04,±2.0) 는
        #   부피 0.0256 → 최소 log_pi = +3.665 > -target_entropy = +3.0.
        #   어떤 정책도 정지 조건을 만족할 수 없어 alpha 가 0.300→0.663 단조 상승했고,
        #   엔트로피 항이 ΔQ 의 9배가 되어 actor 가 box 중심으로 눌렸다
        #   (dy = 0.04·tanh(-0.1017) = -0.0041 이 그 결과다. 08-21 O100 조건 C).
        # 그래서 **엔트로피 항(critic target·actor·alpha)은 전부 정규화 좌표**로
        # 통일한다. critic 입력 action 만 실스케일이다 — 탐색이 단위에 불변해진다.
        # entropy_coords="real" 은 수정 전 거동을 재현하는 ablation 전용이다.
        if entropy_coords not in ("normalized", "real"):
            raise ValueError(f"entropy_coords must be normalized|real: {entropy_coords}")
        self.entropy_coords = entropy_coords

        # Auto-tuned temperature α
        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.tensor(
            np.log(init_alpha), dtype=torch.float32,
            device=self.device, requires_grad=True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=lr_alpha)

        self.update_count = 0

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    # ── Action selection ──

    def select_action(self, state: np.ndarray, deterministic: bool = False
                      ) -> np.ndarray:
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if deterministic:
                a = self.actor.deterministic(s)
            else:
                a, _ = self.actor.sample(s)
            # rescale tanh → real action range
            a = a * self.action_scale + self.action_bias
            return a.cpu().numpy().flatten()

    # ── Update (1 gradient step) ──

    def _logp_scale(self):
        """엔트로피 항에 쓸 log_pi 의 좌표계. None 이면 정규화 좌표.

        계약은 __init__ 의 entropy_coords 주석 참조. 네 곳(SAC critic target/actor,
        CQL critic target/actor)이 **반드시 같은 값**을 써야 한다.
        """
        return self.action_scale if self.entropy_coords == "real" else None

    def update(self, batch: dict, batch_size: int = 256) -> dict:
        """Single gradient step on a batch from replay buffer.

        Args:
            batch: dict with keys states, actions, rewards, next_states, dones
                   (numpy arrays from ReplayBuffer.sample())

        Returns:
            dict with loss values for logging.
        """
        s = torch.FloatTensor(batch["states"]).to(self.device)
        # buffer 의 action 은 real scale 이라 critic 에는 [-1,1] 로 정규화해 넣는다
        a = torch.FloatTensor(batch["actions"]).to(self.device)
        r = torch.FloatTensor(batch["rewards"]).unsqueeze(-1).to(self.device)
        s2 = torch.FloatTensor(batch["next_states"]).to(self.device)
        d = torch.FloatTensor(batch["dones"].astype(np.float32)).unsqueeze(-1).to(self.device)

        # ── Critic update ──
        with torch.no_grad():
            a2, log_pi2 = self.actor.sample(s2, action_scale=self._logp_scale())
            a2_scaled = a2 * self.action_scale + self.action_bias
            q1_tgt, q2_tgt = self.critic_target(s2, a2_scaled)
            q_tgt = torch.min(q1_tgt, q2_tgt) - self.alpha * log_pi2
            y = r + (1.0 - d) * self.gamma * q_tgt

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # ── Actor update ──
        a_new, log_pi = self.actor.sample(s, action_scale=self._logp_scale())
        a_new_scaled = a_new * self.action_scale + self.action_bias
        q1_new, q2_new = self.critic(s, a_new_scaled)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_pi - q_new).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # ── Alpha update ──
        alpha_loss = -(self.log_alpha * (log_pi.detach() + self.target_entropy)).mean()

        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        # ── Target soft update ──
        for p, p_tgt in zip(self.critic.parameters(), self.critic_target.parameters()):
            p_tgt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        self.update_count += 1

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "q_mean": q_new.mean().item(),
        }

    # ── Save / Load ──

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        actor_sd = self.actor.state_dict()
        critic_sd = self.critic.state_dict()
        critic_tgt_sd = self.critic_target.state_dict()
        payload = {
            "actor": actor_sd,
            "critic": critic_sd,
            "critic_target": critic_tgt_sd,
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optim": self.alpha_optim.state_dict(),
            "update_count": self.update_count,
            # ── 구조·스케일을 같이 남긴다 (받는 쪽이 이걸로 망을 짓는다) ──
            "arch": self.arch(),
            "action_scale": self.action_scale.detach().cpu(),
            "action_bias": self.action_bias.detach().cpu(),
            # 목적함수 식별자 — 이 키가 없으면 2026-08-21 수정 이전(="real") ckpt 다
            "entropy_coords": self.entropy_coords,
        }
        # ── training manifest (F3, Codex `20260825_202325` 조건 4) ─────────────
        # 후보 식별을 **파일명·cid 문자열**로 하면 다른 seed·buffer·알고리즘의 ckpt 를
        # 사전등록 후보로 오인할 수 있다. 학습이 자기 계약을 ckpt 안에 적고, sidecar 와
        # **같은 hash** 를 갖게 해 selector 가 exact match 로 검증한다.
        man = getattr(self, "training_manifest", None)
        if man is not None:
            payload["training_manifest"] = dict(man)
            payload["training_manifest_sha256"] = manifest_sha256(man)
        # 상태 정규화로 학습했으면 가중치에 접어 넣어 raw 상태를 받는 ckpt 로 만든다
        # (평가 노드는 정규화를 몰라도 된다 — ObsNorm 주석 참조)
        obs_norm = getattr(self, "obs_norm", None)
        if obs_norm is not None:
            state_dim = self.arch()["state_dim"]
            obs_norm.fold_into(actor_sd, ["net.0"], state_dim)
            obs_norm.fold_into(critic_sd, ["q1.0", "q2.0"], state_dim)
            obs_norm.fold_into(critic_tgt_sd, ["q1.0", "q2.0"], state_dim)
            payload["obs_norm"] = obs_norm.meta()
            payload["obs_norm_folded"] = True
        torch.save(payload, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.assert_arch_match(ckpt, where=os.path.basename(path))
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.log_alpha = ckpt["log_alpha"].to(self.device).requires_grad_(True)
        self.alpha_optim = torch.optim.Adam([self.log_alpha],
                                            lr=self.alpha_optim.defaults["lr"])
        self.alpha_optim.load_state_dict(ckpt["alpha_optim"])
        self.update_count = ckpt.get("update_count", 0)
        # 목적함수가 다른 ckpt 를 이어받는 것은 "이어서 학습" 이 아니다 (2026-08-21).
        ckpt_coords = ckpt.get("entropy_coords", "real")
        if ckpt_coords != self.entropy_coords:
            warnings.warn(
                f"ckpt 는 entropy_coords={ckpt_coords} 로 학습됐는데 지금 agent 는 "
                f"{self.entropy_coords} 다 — 목적함수가 다르므로 optimizer 를 이어받아도 "
                f"연속 학습이 아니다. 진단으로만 쓰고 '이어서 학습' 이라 서술하지 말 것.",
                RuntimeWarning, stacklevel=2)
        return checkpoint_arch(ckpt)


class BCPolicyWrapper:
    """Behavior Cloning policy 평가용 wrapper.

    SACAgent.select_action 과 같은 인터페이스라 sac_calibrator 에서 그대로
    바꿔 끼울 수 있다. update / save 는 지원하지 않는다 (eval_mode 전용).
    """

    def __init__(self, ckpt_path: str, hidden: int = None,
                 device: str = "auto"):
        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        ckpt = torch.load(ckpt_path, map_location=self.device,
                          weights_only=False)
        # 구조는 ckpt 에서 읽는다 — 인자 hidden 은 ckpt 에 단서가 없을 때의 최후 수단.
        # 예전엔 기본 256 고정이라, --hidden 을 바꿔 학습하면 조용히 깨졌다.
        arch = checkpoint_arch(ckpt)
        state_dim = int(ckpt.get("state_dim", arch.get("state_dim") or STATE_DIM))
        action_dim = int(ckpt.get("action_dim", arch.get("action_dim") or ACTION_DIM))
        hidden = int(arch.get("hidden") or hidden or HIDDEN_DIM)

        self.policy = GaussianPolicy(state_dim=state_dim,
                                     action_dim=action_dim,
                                     hidden=hidden).to(self.device)
        self.policy.load_state_dict(ckpt["policy"])
        self.policy.eval()

        self.action_scale = ckpt["action_scale"].to(self.device)
        self.action_bias = ckpt["action_bias"].to(self.device)

    @property
    def alpha(self) -> torch.Tensor:
        # BC 에는 entropy temperature 가 없다. training_stats CSV logging 호환용 dummy
        return torch.tensor(0.0)

    def select_action(self, state: np.ndarray,
                      deterministic: bool = True) -> np.ndarray:
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if deterministic:
                a = self.policy.deterministic(s)
            else:
                a, _ = self.policy.sample(s)
            a = a * self.action_scale + self.action_bias
            return a.cpu().numpy().flatten()


class TD3BCAgent(ArchCheckMixin):
    """TD3+BC offline RL (Fujimoto+Gu 2021).

    Vanilla TD3 의 actor loss 에 BC regularizer 를 더한 것:
        actor_loss = -λ * Q(s, π(s)) + MSE(π(s), a_buffer)
        λ = bc_alpha / mean(|Q|)  # 논문 default α=2.5

    Bandit 환경(γ=0) 에선 target policy smoothing 이나 delayed update 효과가
    약하고, OOD action 으로 정책이 끌려가는 걸 막는 BC regularizer 가 핵심이다.
    Deterministic policy 를 쓴다 (entropy 항 없음).
    """

    def __init__(self,
                 state_dim: int = STATE_DIM,
                 action_dim: int = ACTION_DIM,
                 hidden: int = HIDDEN_DIM,
                 lr_actor: float = LR_ACTOR,
                 lr_critic: float = LR_CRITIC,
                 gamma: float = 0.0,
                 tau: float = TAU,
                 bc_alpha: float = 2.5,
                 action_low: np.ndarray = None,
                 action_high: np.ndarray = None,
                 device: str = "auto"):

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if action_low is None:
            action_low = np.array([-0.03, -0.03, -0.5], dtype=np.float32)
        if action_high is None:
            action_high = np.array([0.03, 0.03, 0.5], dtype=np.float32)
        self.action_scale = torch.FloatTensor(
            (action_high - action_low) / 2.0).to(self.device)
        self.action_bias = torch.FloatTensor(
            (action_high + action_low) / 2.0).to(self.device)

        self.gamma = gamma
        self.tau = tau
        self.bc_alpha = bc_alpha

        # Deterministic actor 로 GaussianPolicy 의 .deterministic() 를 쓴다
        self.actor = GaussianPolicy(state_dim, action_dim, hidden).to(self.device)
        self.critic = TwinQCritic(state_dim, action_dim, hidden).to(self.device)
        self.critic_target = TwinQCritic(state_dim, action_dim, hidden).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optim = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optim = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)
        self.update_count = 0

    def select_action(self, state: np.ndarray,
                      deterministic: bool = True) -> np.ndarray:
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            a = self.actor.deterministic(s)
            a = a * self.action_scale + self.action_bias
            return a.cpu().numpy().flatten()

    def update(self, batch: dict, batch_size: int = 256) -> dict:
        s = torch.FloatTensor(batch["states"]).to(self.device)
        a = torch.FloatTensor(batch["actions"]).to(self.device)
        r = torch.FloatTensor(batch["rewards"]).unsqueeze(-1).to(self.device)
        s2 = torch.FloatTensor(batch["next_states"]).to(self.device)
        d = torch.FloatTensor(batch["dones"].astype(np.float32)).unsqueeze(-1).to(self.device)

        # Critic update. bandit γ=0 이라 target=r 이지만 일반화된 식은 그대로 둔다
        with torch.no_grad():
            a2 = self.actor.deterministic(s2)
            a2_scaled = a2 * self.action_scale + self.action_bias
            q1_tgt, q2_tgt = self.critic_target(s2, a2_scaled)
            q_tgt = torch.min(q1_tgt, q2_tgt)
            y = r + (1.0 - d) * self.gamma * q_tgt

        q1, q2 = self.critic(s, a)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # Actor update — TD3+BC: -λ*Q + MSE(π, a)
        pi = self.actor.deterministic(s)                       # tanh ∈ [-1, 1]
        pi_scaled = pi * self.action_scale + self.action_bias  # real scale (critic 입력)
        q_pi = self.critic.q1_forward(s, pi_scaled)
        lmbda = self.bc_alpha / q_pi.abs().mean().detach().clamp(min=1e-3)
        # BC loss 는 정규화된 tanh space 에서 계산한다. real-scale MSE 로 하면
        # dim 별 action_scale² 가중치 차이 때문에 dim2(mass, scale=2.0) 가
        # dim0/1(xy, scale=0.15) 보다 178배 dominate 해서 xy 학습이 안 된다.
        # tanh space MSE 로 dim 을 균등하게 맞춘다.
        a_norm = (a - self.action_bias) / (self.action_scale + 1e-6)
        bc_loss = F.mse_loss(pi, a_norm)
        actor_loss = -lmbda * q_pi.mean() + bc_loss

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        # Target soft update
        for p, p_tgt in zip(self.critic.parameters(),
                            self.critic_target.parameters()):
            p_tgt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        self.update_count += 1

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "bc_loss": bc_loss.item(),
            "lambda": float(lmbda.item()),
            "alpha": 0.0,  # TD3+BC 에는 entropy 가 없다 (logging 호환용)
            "q_mean": q_pi.mean().item(),
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optim": self.actor_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "update_count": self.update_count,
            "algo": "td3_bc",
            "bc_alpha": self.bc_alpha,
            "arch": self.arch(),
            "action_scale": self.action_scale.detach().cpu(),
            "action_bias": self.action_bias.detach().cpu(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.assert_arch_match(ckpt, where=os.path.basename(path))
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_optim.load_state_dict(ckpt["actor_optim"])
        self.critic_optim.load_state_dict(ckpt["critic_optim"])
        self.update_count = ckpt.get("update_count", 0)
        return checkpoint_arch(ckpt)


class CQLAgent(SACAgent):
    """Conservative Q-Learning offline RL (Kumar et al. 2020).

    Vanilla SAC 위에 conservative penalty 를 얹은 것:
        cql_penalty = logsumexp(Q(s, a~uniform)) - mean(Q(s, a_buffer))
        critic_loss = SAC_critic_loss + cql_alpha * cql_penalty

    Buffer action 의 Q 는 올리고 OOD(uniform) action 의 Q 는 낮춘다. 데이터가
    적은 bandit 환경에서 OOD over-estimate 를 막는다.
    """

    def __init__(self, *args, cql_alpha: float = 1.0,
                 n_action_samples: int = 10, **kwargs):
        super().__init__(*args, **kwargs)
        self.cql_alpha = cql_alpha
        self.n_action_samples = n_action_samples

    def update(self, batch: dict, batch_size: int = 256) -> dict:
        s = torch.FloatTensor(batch["states"]).to(self.device)
        a = torch.FloatTensor(batch["actions"]).to(self.device)
        r = torch.FloatTensor(batch["rewards"]).unsqueeze(-1).to(self.device)
        s2 = torch.FloatTensor(batch["next_states"]).to(self.device)
        d = torch.FloatTensor(batch["dones"].astype(np.float32)).unsqueeze(-1).to(self.device)

        # 표준 SAC critic target 계산
        with torch.no_grad():
            a2, log_pi2 = self.actor.sample(s2, action_scale=self._logp_scale())
            a2_scaled = a2 * self.action_scale + self.action_bias
            q1_tgt, q2_tgt = self.critic_target(s2, a2_scaled)
            q_tgt = torch.min(q1_tgt, q2_tgt) - self.alpha * log_pi2
            y = r + (1.0 - d) * self.gamma * q_tgt

        q1, q2 = self.critic(s, a)
        sac_critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        # ── CQL conservative penalty ──
        # tanh 범위 [-1, 1] 에서 uniform action 을 뽑아 real scale 로 변환
        bs = s.shape[0]
        n = self.n_action_samples
        a_rand = torch.empty(bs, n, a.shape[-1],
                             device=self.device).uniform_(-1.0, 1.0)
        a_rand_scaled = a_rand * self.action_scale + self.action_bias  # (bs, n, ad)
        s_rep = s.unsqueeze(1).expand(-1, n, -1).reshape(bs * n, -1)
        a_rand_flat = a_rand_scaled.reshape(bs * n, -1)
        q1_rand, q2_rand = self.critic(s_rep, a_rand_flat)
        q1_rand = q1_rand.reshape(bs, n)
        q2_rand = q2_rand.reshape(bs, n)
        # logsumexp over n samples - log(n) (=log mean exp)
        logsumexp_q1 = torch.logsumexp(q1_rand, dim=1) - np.log(n)
        logsumexp_q2 = torch.logsumexp(q2_rand, dim=1) - np.log(n)
        # buffer Q
        cql_penalty = ((logsumexp_q1 - q1.squeeze(-1)).mean() +
                       (logsumexp_q2 - q2.squeeze(-1)).mean())
        critic_loss = sac_critic_loss + self.cql_alpha * cql_penalty

        self.critic_optim.zero_grad()
        critic_loss.backward()
        self.critic_optim.step()

        # 표준 SAC actor + alpha update (super().update 의 해당 부분 재현)
        a_new, log_pi = self.actor.sample(s, action_scale=self._logp_scale())
        a_new_scaled = a_new * self.action_scale + self.action_bias
        q1_new, q2_new = self.critic(s, a_new_scaled)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha.detach() * log_pi - q_new).mean()

        self.actor_optim.zero_grad()
        actor_loss.backward()
        self.actor_optim.step()

        alpha_loss = -(self.log_alpha *
                       (log_pi.detach() + self.target_entropy)).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        for p, p_tgt in zip(self.critic.parameters(),
                            self.critic_target.parameters()):
            p_tgt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        self.update_count += 1

        return {
            "critic_loss": critic_loss.item(),
            "sac_critic_loss": sac_critic_loss.item(),
            "cql_penalty": cql_penalty.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.alpha.item(),
            "q_mean": q_new.mean().item(),
        }

    def save(self, path: str):
        super().save(path)
        # load 호환을 위해 super().save() 후 메타데이터를 덧붙인다
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        ckpt["algo"] = "cql"
        ckpt["cql_alpha"] = self.cql_alpha
        torch.save(ckpt, path)
