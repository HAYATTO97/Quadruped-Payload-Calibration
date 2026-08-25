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
from payload_rl.agent import (SACAgent, GaussianPolicy, TD3BCAgent, CQLAgent,
                              ObsNorm)

BASE = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")

# 노드가 망을 짓는 값과 같은 파일을 본다. 예전에는 config `hidden_dim: 128` 과
# 여기 `--hidden` 기본값 256 이 따로 놀았고, 아무 데서도 티가 안 났다:
#   (1) 평가 — 노드가 128 로 망을 짓고 256 ckpt 를 얹으려다 조용히 실패해서
#       조건 C 가 **학습된 적 없는 무작위 정책**으로 돌았다 (06-12·08-07·08-11 무효)
#   (2) 학습 — config 주석에 "bandit 이라 작게 잡았다, 과파라미터화 방지" 라고
#       설계 의도가 적혀 있는데 오프라인 학습에는 한 번도 적용되지 않았다
# 기본값을 두 곳에 두지 않는 것이 유일한 근본 대책이다.
CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config", "sac_stationary_config.yaml")


def config_hidden(path: str = "") -> Tuple[int, str]:
    """config 의 hidden_dim 을 읽는다. 실패하면 (None, 사유) 를 준다."""
    path = path or CONFIG_PATH
    try:
        import yaml
        with open(path) as f:
            v = yaml.safe_load(f)["sac_calibrator"]["ros__parameters"]["hidden_dim"]
        return int(v), path
    except Exception as e:                     # 파일 이동/키 변경도 조용히 넘기지 않는다
        return None, f"{path} 읽기 실패: {type(e).__name__}: {e}"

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
                    val_ratio: float, seed: int, mode: str = "random"
                    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """train/val 분할.

    mode="random"   기존 동작. 버퍼 순서를 섞는다.
    mode="temporal" **뒤쪽** val_ratio 를 검증으로 쓴다 (수집 순서 = 시간 순서).
    mode="psh"      R120 사전등록 3분할 P/S/H 중 **P 로만 학습**한다 (T1, 2026-08-25).
                    val 은 S 블록이며, **H 는 어느 쪽에도 들어가지 않는다** — 선택이 끝난 뒤
                    딱 한 번 열어야 하므로 학습 파이프라인이 만져서는 안 된다.

    왜 temporal 이 필요한가 (2026-08-21) — 세션 안에서 응답이 표류한다
    (O100 에서 `bias ~ y + time` 의 time 계수 t=+3.06, 83분에 y* 가 1.8 cm 이동).
    무작위 분할은 시간 이웃을 학습에 넣으므로 "이후 시점에도 통하는가" 를 물을 수 없다.
    O100 실측: 상수예측 기준선 MSE 가 무작위(seed 42) 0.4627 vs temporal 0.0935 로
    5배 다르다 — 같은 R² 라도 "기준선을 이겼다" 의 의미가 전혀 다르다.
    """
    n = len(data["rewards"])
    n_val = max(1, int(n * val_ratio))
    if mode == "psh":
        # 사전등록 §4: 시간순 연속 P 60% / S 20% / H 20%. `offline_selection` 이 정본이다.
        from payload_rl.offline_selection import time_ordered_split
        sp = time_ordered_split(n)
        train_idx, val_idx = sp.P, sp.S
        # H(sp.H) 는 반환하지 않는다 — 학습·조기종료·모형선택 어디에도 쓰지 않는다.
    elif mode == "temporal":
        val_idx = np.arange(n - n_val, n)
        train_idx = np.arange(0, n - n_val)
    elif mode == "random":
        rng = np.random.RandomState(seed)
        perm = rng.permutation(n)
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    else:
        raise ValueError(f"unknown val-split mode: {mode}")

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


def build_training_manifest(args, buffer_path: str, n_bounds_rows: int) -> dict:
    """학습 계약을 ckpt·sidecar 에 남긴다 (F3, Codex `20260825_202325` 조건 4).

    selector 는 이 값들을 **exact match** 로 검증한다. cid·파일명은 증거가 아니다.
    """
    import hashlib
    def _sha(path):
        if not path or not os.path.exists(os.path.expanduser(path)):
            return ""
        h = hashlib.sha256()
        with open(os.path.expanduser(path), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    prereg = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "results", "payload_rl", "docs",
        "phase1_r120_prereg_20260825.md")
    return {
        "seed": int(args.seed),
        "mode": str(args.mode),
        "steps": int(args.steps),
        "gamma": float(args.gamma),
        "hidden": int(args.hidden) if args.hidden else None,
        "entropy_coords": str(args.entropy_coords),
        "val_split": str(args.val_split),
        "bounds_rows": int(n_bounds_rows),          # psh 면 72 (P-only)
        "reward_clip": (None if args.reward_clip is None else float(args.reward_clip)),
        "patience": int(args.patience),
        "require_beat_baseline": bool(getattr(args, "require_beat_baseline", False)),
        "obs_whiten": bool(args.obs_whiten),
        "buffer_path": os.path.realpath(os.path.expanduser(buffer_path)) if buffer_path else "",
        "buffer_sha256": _sha(buffer_path),
        "prereg_path": prereg,
        "prereg_sha256": _sha(prereg),
    }


def write_manifest_sidecar(ckpt_path: str, manifest: dict) -> str:
    """`<ckpt>.manifest.json` — ckpt 내부와 **같은 hash** 를 갖는다."""
    from payload_rl.agent import manifest_sha256
    side = ckpt_path + ".manifest.json"
    with open(side, "w") as f:
        json.dump({"training_manifest": manifest,
                   "training_manifest_sha256": manifest_sha256(manifest),
                   "ckpt": os.path.realpath(ckpt_path)},
                  f, indent=2, ensure_ascii=False, sort_keys=True)
    return side


def train_offline_sac(args, buffer_data, train_data, val_data):
    """Q 기반 offline RL 학습. SAC / TD3+BC / CQL 이 같은 loop 를 공유."""
    state_dim = train_data["states"].shape[1]
    a_lo, a_hi = _action_bounds_from_data(buffer_data["actions"])
    _manifest = build_training_manifest(args, getattr(args, "buffer", ""),
                                        len(buffer_data["actions"]))
    common = dict(
        state_dim=state_dim, action_dim=ACTION_DIM, hidden=args.hidden,
        lr_actor=args.lr, lr_critic=args.lr,
        gamma=args.gamma, tau=args.tau,
        action_low=a_lo, action_high=a_hi,
    )
    if args.weight_decay and args.mode == "offline_sac":
        common["weight_decay"] = args.weight_decay
    if args.mode == "offline_sac":
        agent = SACAgent(lr_alpha=args.lr, init_alpha=args.init_alpha,
                         entropy_coords=args.entropy_coords, **common)
    elif args.mode == "td3_bc":
        agent = TD3BCAgent(bc_alpha=args.bc_alpha, **common)
    elif args.mode == "cql":
        agent = CQLAgent(lr_alpha=args.lr, init_alpha=args.init_alpha,
                         cql_alpha=args.cql_alpha,
                         entropy_coords=args.entropy_coords,
                         n_action_samples=args.cql_n_samples, **common)
    else:
        raise ValueError(f"unknown mode: {args.mode}")

    agent.obs_norm = getattr(args, "_obs_norm", None)
    # 학습 계약을 agent 에 붙인다 → `save()` 가 ckpt 안에 manifest 와 그 hash 를 넣는다 (F3)
    agent.training_manifest = _manifest

    # 상수예측 기준선: Q ≡ train reward 평균. γ=0 이라 target 은 곧 reward 이므로
    # 이걸 못 이기면 critic 이 아무것도 배우지 않은 것이다. 08-19 Site-A 학습은
    # best 로 뽑힌 ckpt 조차 이 기준선보다 나빴다 (37.81 vs 34.79).
    baseline_mse = float(((val_data["rewards"] - train_data["rewards"].mean()) ** 2
                          ).mean())

    tag = args.mode.upper()
    coords = getattr(agent, "entropy_coords", "n/a")
    print(f"  [{tag}] device={agent.device} γ={args.gamma} hidden={args.hidden} "
          f"entropy_coords={coords}")
    if coords == "real":
        print(f"  [{tag}] 경고: entropy_coords=real 은 2026-08-21 수정 이전 거동 재현용 "
              f"ablation 이다. 결과를 정상 학습으로 서술하지 말 것")
    print(f"  [{tag}] 상수예측 기준선 val MSE = {baseline_mse:.4f} "
          f"(이걸 못 이기면 학습 실패)")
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
    side = write_manifest_sidecar(ckpt_path, _manifest)
    print(f"  [done] steps={agent.update_count} elapsed={time.time()-start:.1f}s")
    print(f"  [manifest] {side}  (ckpt 내부 hash 와 동일해야 한다)")

    # ── 기준선 대조 (best ckpt 가 상수예측을 이겼는지) ──
    r2 = 1.0 - best_val / baseline_mse if baseline_mse > 0 else float("nan")
    verdict = "PASS" if best_val < baseline_mse else "FAIL"
    print(f"  [select] best val MSE={best_val:.4f}  기준선={baseline_mse:.4f}  "
          f"R²={r2:+.3f}  → {verdict}")
    if verdict == "FAIL":
        msg = ("best ckpt 가 상수예측보다 나쁘다 — critic 이 reward 를 배우지 못했다. "
               "이 ckpt 를 조건 C 로 쓰면 사실상 학습되지 않은 정책을 평가하는 것이다.")
        if args.require_beat_baseline:
            sys.exit(f"ERROR: {msg}")
        print(f"  [select] 경고: {msg}")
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
    p.add_argument("--seed", type=int, default=42,
                   help="network init 과 batch 추출 seed")
    # 2026-08-21: seed 하나가 분할·init·batch 추출을 전부 결정해서 "seed 민감도" 가
    # 분할 운과 교락됐다. O100 은 보상 분산이 단일 표본에 30.2% 몰려 있어 상수예측
    # 기준선 MSE 가 split seed 에 따라 5.4배(0.084~0.454) 흔들린다. 분할을 고정하고
    # seed 만 바꿔야 학습의 seed 민감도를 잴 수 있다.
    p.add_argument("--split-seed", type=int, default=-1,
                   help="train/val 분할 전용 seed. -1 이면 --seed 를 쓴다(구 동작). "
                        "ablation 에서는 이걸 고정하고 --seed 만 바꿀 것")
    p.add_argument("--val-split", choices=["random", "temporal", "psh"], default="random",
                   help="temporal = 뒤쪽 val_ratio 를 검증으로 (세션 내 표류 대응). "
                        "psh = R120 사전등록 3분할, **P 로만 학습하고 H 는 건드리지 않는다**")
    p.add_argument("--entropy-coords", choices=["normalized", "real"],
                   default="normalized",
                   help="SAC/CQL 엔트로피 항의 좌표계. real 은 2026-08-21 수정 이전 "
                        "거동을 재현하는 ablation 전용 (alpha 목표가 달성 불가해진다)")

    # 데이터 전처리 (기본 off — 예전 산출물 재현을 깨지 않으려고 opt-in 이다)
    p.add_argument("--reward-clip", type=float, default=0.0,
                   help="reward 하한 클리핑 (예: -5.0). 0=off. d_lateral_limit 의 "
                        "−23~−30 꼬리가 val MSE 를 지배하는 걸 막는다")
    p.add_argument("--obs-whiten", action="store_true",
                   help="상태를 train split 통계로 z-정규화하고 죽은 차원을 마스킹한다. "
                        "ckpt 에는 가중치에 접어 넣어 저장하므로 평가 노드는 그대로 "
                        "raw 상태를 넣으면 된다")
    p.add_argument("--obs-dead-eps", type=float, default=1e-3,
                   help="이 sd 이하인 상태 차원은 죽은 것으로 보고 0 으로 지운다")
    p.add_argument("--require-beat-baseline", action="store_true",
                   help="상수예측(train reward 평균) 보다 val MSE 가 나쁘면 실패 처리. "
                        "'학습이 안 됐는데 best 로 뽑히는' 사고를 막는다")

    # SAC hyperparams
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.0, help="bandit=0.0")
    p.add_argument("--tau", type=float, default=0.005)
    p.add_argument("--hidden", type=int, default=0,
                   help="0 = config 의 hidden_dim 을 따른다 (기본). 노드가 망을 짓는 "
                        "값과 어긋나면 평가 때 ckpt 로드가 실패한다")
    p.add_argument("--config", default="",
                   help=f"hidden_dim 을 읽을 config (기본: {CONFIG_PATH})")
    p.add_argument("--init-alpha", type=float, default=0.2)
    p.add_argument("--weight-decay", type=float, default=0.0,
                   help="actor/critic 정칙화 (AdamW). 상태 차원이 많고 표본이 적을 때 "
                        "상태 경로를 0 으로 수축시켜 잡음 암기를 막는다")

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

    if args.hidden:
        print(f"  [arch] hidden={args.hidden} (명령행 지정) — config 값과 다르면 "
              f"평가 시 노드가 ckpt 를 못 얹는다. 진단용이 아니면 config 를 고칠 것")
    else:
        h, src = config_hidden(args.config)
        if h is None:
            sys.exit(f"ERROR: config 에서 hidden_dim 을 못 읽었다 — {src}\n"
                     f"       --hidden 으로 직접 주거나 config 경로를 --config 로 지정할 것. "
                     f"(임의 기본값으로 넘어가면 06-12~08-11 의 조건 C 무효화가 재발한다)")
        args.hidden = h
        print(f"  [arch] hidden={h} ← {src}")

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

    # ── reward 클리핑 ─────────────────────────────────────────────────────
    # d_lateral_limit 종료는 terminal_reward −10 에 α·d² 가 겹쳐 −23~−30 이 된다.
    # 나머지 96 표본은 −0.11~−2.5 라 4 표본이 분산의 87% 를 만든다. γ=0 밴딧에서
    # critic 은 곧 reward 회귀이므로, 이 꼬리가 val MSE 를 지배해 model selection 이
    # 무의미해진다 (08-19: 최적으로 뽑힌 ckpt 의 val MSE 37.8 > 상수예측 34.8).
    # 순서를 보존하는 클리핑이라 "한계 초과가 훨씬 나쁘다" 는 신호는 남는다.
    if args.reward_clip:
        n_clipped = int((data["rewards"] < args.reward_clip).sum())
        data["rewards"] = np.maximum(data["rewards"], args.reward_clip)
        print(f"  [reward] clip at {args.reward_clip} → {n_clipped}/{n} 표본 절단, "
              f"var {data['rewards'].var():.4f}")

    if args.val_split == "psh":
        # 분할보다 **먼저** R120 계약을 본다 (엉뚱한 분할을 출력하지 않게)
        from payload_rl.offline_selection import assert_r120_buffer as _ar
        _e = _ar(data)
        if _e:
            sys.exit(f"ERROR: psh(R120) 계약 위반 — {_e}")
    split_seed = args.seed if args.split_seed < 0 else args.split_seed
    train, val = train_val_split(data, args.val_ratio, split_seed,
                                 mode=args.val_split)
    print(f"  [split] train={len(train['rewards'])} val={len(val['rewards'])} "
          f"mode={args.val_split} split_seed={split_seed} "
          f"(init/batch seed={args.seed})")
    if args.val_split == "psh":
        # H 가 학습·검증 어디에도 없음을 매 실행에서 확인한다 (사전등록 §3.3 "1회 개봉").
        from payload_rl.offline_selection import assert_r120_buffer, time_ordered_split
        err = assert_r120_buffer(data)      # F2: 정확히 120행·3축·유한값 (fail-closed)
        if err:
            sys.exit(f"ERROR: psh(R120) 계약 위반 — {err}")
        _sp = time_ordered_split(n)
        _n_h = len(_sp.H)
        assert len(train["rewards"]) == len(_sp.P), "P 블록 크기 불일치"
        assert len(val["rewards"]) == len(_sp.S), "S 블록 크기 불일치"
        assert len(train["rewards"]) + len(val["rewards"]) + _n_h == n, "분할 합 불일치"
        print(f"  [split] psh — P={len(_sp.P)}(학습) S={len(_sp.S)}(검증) "
              f"H={_n_h}(**미개봉**: 학습·조기종료·모형선택에 쓰지 않는다)")
    if args.val_split == "random" and args.split_seed < 0:
        print("  [split] 주의: 분할 seed 가 init seed 와 묶여 있다 — seed 민감도를 "
              "재려면 --split-seed 를 고정할 것")

    # ── 상태 whitening (train split 통계로만) ──────────────────────────────
    obs_norm = None
    if args.obs_whiten:
        obs_norm = ObsNorm(train["states"].mean(axis=0), train["states"].std(axis=0),
                           dead_eps=args.obs_dead_eps)
        dead = obs_norm.dead_dims
        print(f"  [obs] whiten on (train split 통계) — 죽은 차원 {len(dead)}/"
              f"{data['states'].shape[1]}개 마스킹: {dead}")
        for d in (data, train, val):
            for k in ("states", "next_states"):
                if k in d:
                    d[k] = obs_norm.apply(d[k])
    args._obs_norm = obs_norm

    if len(train["rewards"]) < args.batch_size:
        print(f"  [warn] train set ({len(train['rewards'])}) < batch_size "
              f"({args.batch_size}) — sampling with replacement")

    # ── F1 (Codex `20260825_193212`) — 학습 경로에 넘기는 "buffer_data" 는
    #    action bounds/scale/bias 와 validation coverage 의 근거다. 전체 data 를 넘기면
    #    **H 가 checkpoint 의 action scale 에 들어간다** → "H 는 어디에도 없다" 가 거짓이 된다.
    #    psh 모드에서는 **P(train) 만** 넘긴다.
    bounds_data = train if args.val_split == "psh" else data
    if args.val_split == "psh":
        print("  [split] psh — action bounds/coverage 근거도 **P 만** 쓴다 "
              "(H 는 scale·통계·진단 어디에도 들어가지 않는다)")
        # 승격 자유도 차단: final checkpoint 만 채점한다는 사전등록 §3 을 코드로 강제한다.
        if args.patience and args.patience > 0:
            sys.exit("ERROR: psh(R120) 경로에서는 early stop 을 쓰지 않는다 — "
                     "--patience 0 으로 실행할 것 (사전등록 §3: final checkpoint 만 채점)")
        if getattr(args, "require_beat_baseline", False):
            sys.exit("ERROR: psh(R120) 경로에서는 --require-beat-baseline 을 쓰지 않는다 "
                     "(기준선 비교는 H 에서 한 번만 의미를 갖는다)")
    if args.mode in ("offline_sac", "td3_bc", "cql"):
        train_offline_sac(args, bounds_data, train, val)
    elif args.mode == "bc":
        train_bc(args, bounds_data, train, val)


if __name__ == "__main__":
    main()
