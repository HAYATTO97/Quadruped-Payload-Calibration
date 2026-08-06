#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/train.py — Offline training (SAC / BC) from saved replay buffer.

Modes:
  offline_sac : γ=0 bandit SAC. Q regression + entropy-regularized actor.
  bc          : Behavior Cloning. Supervised MSE(π(s), a_buffer), no Q.

공통 기능:
  - Train / Val split (무작위, seed 고정)
  - Val critic MSE(SAC) / val MSE(BC) 주기적 로깅 + early stop
  - Action coverage 진단: policy action 이 buffer 분포 안에 들어오는지
  - buffer 3종 중 선택 (원본 / strict / relaxed)

버퍼 선택은 기본이 **가장 최근 세션**이다 (--buffer-dir 미지정 시 _resolve_buffer_dir()).
예전 세션으로 학습하려면 --buffer-dir 로 보관 폴더를, 또는 --buffer 로 파일을 직접 준다.

Usage:
  # Offline SAC on strict-filtered buffer (최신 세션)
  python3 -m payload_rl.train --mode offline_sac --buffer-variant strict \
      --steps 20000 --gamma 0.0 --out-tag strict_sac

  # BC baseline on original buffer
  python3 -m payload_rl.train --mode bc --buffer-variant original \
      --steps 10000 --out-tag orig_bc

  # 예전 세션 버퍼로 (보관 폴더 지정)
  python3 -m payload_rl.train --buffer-dir ~/chamdog_ws/results/payload_rl_stationary/buffer_20260612_210200

  # 경로 직접 지정
  python3 -m payload_rl.train --mode bc --buffer ~/custom/buf.npz
"""

import argparse
import glob
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Dict, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("ERROR: PyTorch not found. Activate venv first.")
    sys.exit(1)

from payload_rl.mdp import OBS_DIM, ACTION_DIM
from payload_rl.agent import SACAgent, GaussianPolicy, TD3BCAgent, CQLAgent

BASE = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")

# variant → 버퍼 폴더 안의 파일 이름. 폴더는 _resolve_buffer_dir() 이 고른다.
# (예전에는 절대 경로를 박아 뒀는데, 수집 스크립트가 이전 세션 버퍼를
#  buffer_YYYYMMDD_HHMMSS/ 로 보관하게 되면서 폴더가 여러 개가 됐다.)
BUFFER_VARIANTS = {
    "original":     "replay_buffer.npz",
    "strict":       "buffer_filtered_strict.npz",
    "relaxed":      "buffer_filtered_relaxed.npz",
    "1f_warmup":    "buffer_filtered_1f_warmup.npz",
    "1f_nowarmup":  "buffer_filtered_1f_nowarmup.npz",
    "1s_nowarmup":  "buffer_filtered_1s_nowarmup.npz",
    "2s_nowarmup":  "buffer_filtered_2s_nowarmup.npz",
    "3s_nowarmup":  "buffer_filtered_3s_nowarmup.npz",
    "marker_lost":  "buffer_filtered_marker_lost.npz",
    # 단일 프레임 pose flip 으로 잘못 종료된 trial 제거 (filter_buffer --mode pose_flip).
    # 그런 표본은 보상이 −132 급으로 튀어서, train 에 들어가면 Q 곡면에 가짜 구덩이를
    # 파고 val 에 들어가면 val MSE 의 90% 를 혼자 차지해 early stopping 을 눈멀게 한다.
    "pose_flip":    "buffer_filtered_pose_flip.npz",
}


def _resolve_buffer_dir(base: str = "") -> str:
    """가장 최근 버퍼 폴더.

    수집 중/직후에는 live `buffer/` 가 최신이다. 그게 없거나 비어 있으면
    (수집 전에 보관만 해둔 상태) 보관된 `buffer_YYYYMMDD_HHMMSS/` 중 stamp 가 가장 큰
    것을 쓴다. mtime 이 아니라 이름으로 고르는 이유는 resume 복원이 cp 로 이뤄져서
    폴더 mtime 이 '복사한 시각' 으로 바뀌기 때문이다 — 이름의 stamp 는 접두사가 같아
    사전순이 곧 시간순이다. stamp 형식이 아닌 이름(buffer_session1_20260612 처럼 손으로
    만든 것)만 있으면 사전순이 무의미하므로 mtime 으로 넘어간다.
    (scripts/_artifacts.sh 의 _artifacts_newest_archive() 와 같은 규칙)

    보관은 scripts/_artifacts.sh 의 artifacts_archive() 가 수집 시작 전에 한다.
    """
    base = base or BASE
    live = os.path.join(base, "buffer")
    if os.path.isdir(live) and any(f.endswith(".npz") for f in os.listdir(live)):
        return live
    archived = [d for d in glob.glob(os.path.join(base, "buffer_*"))
                if os.path.isdir(d)]
    if not archived:
        return live          # 없으면 live 경로 그대로 — 아래에서 파일 없음으로 잡힌다
    stamped = [d for d in archived
               if re.fullmatch(r"buffer_\d{8}_\d{6}", os.path.basename(d))]
    if stamped:
        return max(stamped)          # 사전순 = 시간순
    return max(archived, key=os.path.getmtime)


# ────────────────────────────────────────────────────────────────
# Data loading / split
# ────────────────────────────────────────────────────────────────

def load_buffer(path: str) -> Dict[str, np.ndarray]:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def train_val_split(data: Dict[str, np.ndarray],
                    val_ratio: float, seed: int
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    n = len(data["rewards"])
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = max(1, int(n * val_ratio))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train = {k: v[train_idx] for k, v in data.items()}
    val = {k: v[val_idx] for k, v in data.items()}
    return train, val


def sample_batch(data: Dict[str, np.ndarray], batch_size: int
                 ) -> Dict[str, np.ndarray]:
    n = len(data["rewards"])
    idx = np.random.randint(0, n, size=batch_size)
    return {k: v[idx] for k, v in data.items()}


# ────────────────────────────────────────────────────────────────
# Diagnostics
# ────────────────────────────────────────────────────────────────

@torch.no_grad()
def val_critic_mse(agent: SACAgent, val: Dict[str, np.ndarray]
                   ) -> Tuple[float, float]:
    """γ=0 bandit 이므로 target 은 곧 reward. Q regression MSE 를 잰다."""
    s = torch.FloatTensor(val["states"]).to(agent.device)
    a = torch.FloatTensor(val["actions"]).to(agent.device)
    r = torch.FloatTensor(val["rewards"]).unsqueeze(-1).to(agent.device)
    q1, q2 = agent.critic(s, a)
    mse1 = F.mse_loss(q1, r).item()
    mse2 = F.mse_loss(q2, r).item()
    return mse1, mse2


@torch.no_grad()
def action_coverage(agent_or_policy, states: np.ndarray,
                    buffer_actions: np.ndarray,
                    is_bc: bool = False) -> Dict[str, float]:
    """policy 의 deterministic action 이 buffer action 범위 안에 드는 비율."""
    if is_bc:
        # BC 는 GaussianPolicy 모듈을 직접 다룬다
        policy = agent_or_policy["policy"]
        scale = agent_or_policy["action_scale"]
        bias = agent_or_policy["action_bias"]
        device = agent_or_policy["device"]
        s = torch.FloatTensor(states).to(device)
        a_pred = policy.deterministic(s) * scale + bias
        a_pred = a_pred.cpu().numpy()
    else:
        agent = agent_or_policy
        s = torch.FloatTensor(states).to(agent.device)
        a_norm = agent.actor.deterministic(s)
        a_pred = (a_norm * agent.action_scale + agent.action_bias).cpu().numpy()

    lo = buffer_actions.min(axis=0)
    hi = buffer_actions.max(axis=0)
    inside = np.all((a_pred >= lo) & (a_pred <= hi), axis=1).mean()
    return {
        "action_coverage_inside": float(inside),
        "action_mean_x": float(a_pred[:, 0].mean()),
        "action_mean_y": float(a_pred[:, 1].mean()),
        "action_abs_x": float(np.abs(a_pred[:, 0]).mean()),
        "action_abs_y": float(np.abs(a_pred[:, 1]).mean()),
    }


# ────────────────────────────────────────────────────────────────
# Offline SAC training
# ────────────────────────────────────────────────────────────────

def _action_bounds_from_data(actions: np.ndarray, margin: float = 0.05
                             ) -> Tuple[np.ndarray, np.ndarray]:
    lo = actions.min(axis=0)
    hi = actions.max(axis=0)
    span = hi - lo
    return (lo - span * margin).astype(np.float32), (hi + span * margin).astype(np.float32)


def train_offline_sac(args, buffer_data, train_data, val_data):
    """Q 기반 offline RL 학습. SAC / TD3+BC / CQL 이 같은 loop 를 공유."""
    state_dim = train_data["states"].shape[1]
    a_lo, a_hi = _action_bounds_from_data(buffer_data["actions"])
    common = dict(
        state_dim=state_dim, action_dim=ACTION_DIM, hidden=args.hidden,
        lr_actor=args.lr, lr_critic=args.lr,
        gamma=args.gamma, tau=args.tau,
        action_low=a_lo, action_high=a_hi,
    )
    if args.mode == "offline_sac":
        agent = SACAgent(lr_alpha=args.lr, init_alpha=args.init_alpha, **common)
    elif args.mode == "td3_bc":
        agent = TD3BCAgent(bc_alpha=args.bc_alpha, **common)
    elif args.mode == "cql":
        agent = CQLAgent(lr_alpha=args.lr, init_alpha=args.init_alpha,
                         cql_alpha=args.cql_alpha,
                         n_action_samples=args.cql_n_samples, **common)
    else:
        raise ValueError(f"unknown mode: {args.mode}")

    tag = args.mode.upper()
    print(f"  [{tag}] device={agent.device} γ={args.gamma} hidden={args.hidden}")
    print(f"  [{tag}] action bounds: low={a_lo} high={a_hi}")
    if args.mode == "td3_bc":
        print(f"  [{tag}] bc_alpha={args.bc_alpha}")
    elif args.mode == "cql":
        print(f"  [{tag}] cql_alpha={args.cql_alpha} "
              f"n_samples={args.cql_n_samples}")

    log_path, ckpt_path = _prepare_outputs(args)
    _write_log_header(log_path, [
        "step", "critic_loss", "actor_loss", "alpha", "q_mean",
        "val_q1_mse", "val_q2_mse", "coverage", "elapsed_sec"])

    best_val = float("inf")
    patience = args.patience
    stale = 0
    losses_buf = []

    start = time.time()
    for i in range(1, args.steps + 1):
        batch = sample_batch(train_data, args.batch_size)
        info = agent.update(batch, args.batch_size)
        losses_buf.append(info)

        if i % args.eval_interval == 0:
            val_q1, val_q2 = val_critic_mse(agent, val_data)
            cov = action_coverage(agent, val_data["states"],
                                  buffer_data["actions"], is_bc=False)
            avg = {k: np.mean([b[k] for b in losses_buf[-args.eval_interval:]])
                   for k in ("critic_loss", "actor_loss", "alpha", "q_mean")}
            elapsed = time.time() - start
            print(f"  {i:6d}  critic={avg['critic_loss']:7.2f}  "
                  f"actor={avg['actor_loss']:6.2f}  α={avg['alpha']:.3f}  "
                  f"q={avg['q_mean']:6.2f}  val_q1={val_q1:7.2f}  "
                  f"val_q2={val_q2:7.2f}  cov={cov['action_coverage_inside']:.2f}")
            with open(log_path, "a") as f:
                f.write(f"{i},{avg['critic_loss']:.4f},{avg['actor_loss']:.4f},"
                        f"{avg['alpha']:.4f},{avg['q_mean']:.4f},"
                        f"{val_q1:.4f},{val_q2:.4f},"
                        f"{cov['action_coverage_inside']:.4f},{elapsed:.1f}\n")

            val_mean = 0.5 * (val_q1 + val_q2)
            if val_mean < best_val - args.min_delta:
                best_val = val_mean
                stale = 0
                agent.save(ckpt_path.replace(".pt", "_best.pt"))
            else:
                stale += 1
                if patience and stale >= patience:
                    print(f"  [early-stop] val_mse 개선 {patience}회 없음 → 중단")
                    break

        if i % args.save_interval == 0:
            agent.save(ckpt_path)

    agent.save(ckpt_path)
    print(f"  [done] steps={agent.update_count} elapsed={time.time()-start:.1f}s")
    return agent


# ────────────────────────────────────────────────────────────────
# BC training
# ────────────────────────────────────────────────────────────────

def train_bc(args, buffer_data, train_data, val_data):
    state_dim = train_data["states"].shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = GaussianPolicy(state_dim=state_dim,
                            action_dim=ACTION_DIM,
                            hidden=args.hidden).to(device)
    optim = torch.optim.Adam(policy.parameters(), lr=args.lr)

    # Action scaling 은 buffer 분포에 margin 을 더해 잡는다
    action_low, action_high = _action_bounds_from_data(buffer_data["actions"])
    scale = torch.FloatTensor((action_high - action_low) / 2.0).to(device)
    bias = torch.FloatTensor((action_high + action_low) / 2.0).to(device)

    print(f"  [BC] device={device} hidden={args.hidden}")
    print(f"  [BC] action bounds: low={action_low} high={action_high}")

    log_path, ckpt_path = _prepare_outputs(args)
    _write_log_header(log_path, [
        "step", "train_mse", "val_mse", "coverage", "elapsed_sec"])

    def compute_mse(data: Dict[str, np.ndarray]) -> float:
        with torch.no_grad():
            s = torch.FloatTensor(data["states"]).to(device)
            a = torch.FloatTensor(data["actions"]).to(device)
            # BC loss 는 정규화된 tanh space 에서 잰다. real-scale MSE 로 하면
            # dim 별 scale² 가중치 차이로 mass(dim2)가 지배해 xy 학습이 망가진다.
            pi = policy.deterministic(s)                  # tanh ∈ [-1, 1]
            a_norm = (a - bias) / (scale + 1e-6)
            return F.mse_loss(pi, a_norm).item()

    best_val = float("inf")
    patience = args.patience
    stale = 0
    losses_buf = []

    start = time.time()
    for i in range(1, args.steps + 1):
        batch = sample_batch(train_data, args.batch_size)
        s = torch.FloatTensor(batch["states"]).to(device)
        a = torch.FloatTensor(batch["actions"]).to(device)

        # tanh space MSE (compute_mse 와 동일하게 dim 을 균등화)
        pi = policy.deterministic(s)
        a_norm = (a - bias) / (scale + 1e-6)
        loss = F.mse_loss(pi, a_norm)

        optim.zero_grad()
        loss.backward()
        optim.step()
        losses_buf.append(loss.item())

        if i % args.eval_interval == 0:
            val_mse = compute_mse(val_data)
            train_mse = float(np.mean(losses_buf[-args.eval_interval:]))
            cov = action_coverage({
                "policy": policy,
                "action_scale": scale, "action_bias": bias, "device": device,
            }, val_data["states"], buffer_data["actions"], is_bc=True)
            elapsed = time.time() - start
            print(f"  {i:6d}  train={train_mse:.5f}  val={val_mse:.5f}  "
                  f"cov={cov['action_coverage_inside']:.2f}  "
                  f"abs_x={cov['action_abs_x']:.4f}  abs_y={cov['action_abs_y']:.4f}")
            with open(log_path, "a") as f:
                f.write(f"{i},{train_mse:.6f},{val_mse:.6f},"
                        f"{cov['action_coverage_inside']:.4f},{elapsed:.1f}\n")

            if val_mse < best_val - args.min_delta:
                best_val = val_mse
                stale = 0
                _save_bc(policy, scale, bias, ckpt_path.replace(".pt", "_best.pt"))
            else:
                stale += 1
                if patience and stale >= patience:
                    print(f"  [early-stop] val_mse 개선 {patience}회 없음 → 중단")
                    break

        if i % args.save_interval == 0:
            _save_bc(policy, scale, bias, ckpt_path)

    _save_bc(policy, scale, bias, ckpt_path)
    print(f"  [done] step={args.steps} elapsed={time.time()-start:.1f}s "
          f"best_val_mse={best_val:.5f}")


def _save_bc(policy, scale, bias, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "policy": policy.state_dict(),
        "action_scale": scale.cpu(),
        "action_bias": bias.cpu(),
        "state_dim": policy.net[0].in_features,
        "action_dim": ACTION_DIM,
    }, path)


# ────────────────────────────────────────────────────────────────
# Utilities
# ────────────────────────────────────────────────────────────────

def _prepare_outputs(args) -> Tuple[str, str]:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.out_tag or f"{args.mode}_{args.buffer_variant}"
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    ckpt_path = os.path.join(args.ckpt_dir, f"{tag}_{ts}.pt")
    log_path = os.path.join(args.log_dir, f"{tag}_{ts}.csv")
    print(f"  [io] ckpt={ckpt_path}\n  [io] log={log_path}")
    return log_path, ckpt_path


def _write_log_header(path: str, cols):
    with open(path, "w") as f:
        f.write(",".join(cols) + "\n")


def _resolve_buffer(args) -> str:
    if args.buffer:
        return os.path.expanduser(args.buffer)
    if args.buffer_variant not in BUFFER_VARIANTS:
        raise ValueError(f"unknown buffer-variant: {args.buffer_variant}")
    bdir = (os.path.expanduser(args.buffer_dir) if args.buffer_dir
            else _resolve_buffer_dir())
    path = os.path.join(bdir, BUFFER_VARIANTS[args.buffer_variant])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"버퍼가 없다: {path}\n"
            f"  버퍼 폴더: {bdir} "
            f"({'지정' if args.buffer_dir else '자동=최신'})\n"
            f"  다른 세션 것을 쓰려면 --buffer-dir 또는 --buffer 로 지정할 것. "
            f"후보: {sorted(os.path.basename(d) for d in glob.glob(f'{BASE}/buffer*') if os.path.isdir(d))}")
    return path


# ────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",
                   choices=["offline_sac", "bc", "td3_bc", "cql"],
                   default="offline_sac")
    p.add_argument("--buffer-variant", choices=list(BUFFER_VARIANTS.keys()),
                   default="strict")
    p.add_argument("--buffer-dir", default="",
                   help="버퍼 폴더 지정 (기본: 최신 — live buffer/, 없으면 "
                        "보관된 buffer_YYYYMMDD_HHMMSS/ 중 최신)")
    p.add_argument("--buffer", default="",
                   help="파일 경로를 직접 주면 buffer-variant/buffer-dir 는 무시")
    p.add_argument("--out-tag", default="",
                   help="출력 파일명 prefix (비우면 mode_variant 사용)")

    base = f"{BASE}"
    p.add_argument("--ckpt-dir", default=f"{base}/offline_ckpts")
    p.add_argument("--log-dir", default=f"{base}/offline_logs")

    # Training
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--save-interval", type=int, default=5000)
    p.add_argument("--patience", type=int, default=10,
                   help="val MSE 개선 없는 eval 이 이만큼 이어지면 early stop (0=off)")
    p.add_argument("--min-delta", type=float, default=0.01)

    # Split
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)

    # SAC hyperparams
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.0, help="bandit=0.0")
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--init-alpha", type=float, default=0.2)

    # TD3+BC / CQL hyperparams
    p.add_argument("--bc-alpha", type=float, default=2.5,
                   help="TD3+BC: actor loss = -λ*Q + MSE(π,a), λ=bc_alpha/mean|Q|")
    p.add_argument("--cql-alpha", type=float, default=1.0,
                   help="CQL: critic loss += cql_alpha * (logsumexp Q_OOD - Q_buffer)")
    p.add_argument("--cql-n-samples", type=int, default=10,
                   help="CQL: OOD action sample 수")
    return p.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"\n{'=' * 70}")
    print(f"  {args.mode.upper()} offline training")
    print(f"{'=' * 70}")

    buffer_path = _resolve_buffer(args)
    print(f"  [data] buffer={buffer_path}")
    data = load_buffer(buffer_path)
    n = len(data["rewards"])
    print(f"  [data] n={n}  state_dim={data['states'].shape[1]}  "
          f"reward [{data['rewards'].min():.2f}, {data['rewards'].max():.2f}] "
          f"mean={data['rewards'].mean():.2f}")

    train, val = train_val_split(data, args.val_ratio, args.seed)
    print(f"  [split] train={len(train['rewards'])} val={len(val['rewards'])} "
          f"(seed={args.seed})")

    if len(train["rewards"]) < args.batch_size:
        print(f"  [warn] train set ({len(train['rewards'])}) < batch_size "
              f"({args.batch_size}) — sampling with replacement")

    if args.mode in ("offline_sac", "td3_bc", "cql"):
        train_offline_sac(args, data, train, val)
    elif args.mode == "bc":
        train_bc(args, data, train, val)


if __name__ == "__main__":
    main()
