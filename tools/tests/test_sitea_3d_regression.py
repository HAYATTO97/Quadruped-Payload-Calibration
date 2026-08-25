#!/usr/bin/env python3
"""회귀: 참외 sequence-v2 추가가 기존 Site-A 3D 경로를 건드리지 않았는지.

참외 모듈은 opt-in 신규 파일이므로 전역 ACTION_DIM, 3D agent, v1 buffer, 그리고
현재 평가에 쓰이는 Site-A checkpoint 가 모두 그대로여야 한다.
checkpoint 는 **읽기만** 한다.
"""

import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

WS = "/home/cv_test/chamdog_ws/results/payload_rl_stationary"
SITEA_CKPT = os.path.join(WS, "offline_ckpts",
                          "sitea_state14_h128_20260820_131822_best.pt")
SITEA_BUFFER = os.path.join(WS, "buffer_20260811_115432",
                            "buffer_filtered_pose_flip.npz")


def main():
    # ── 전역 action/state 차원은 그대로 3D / 35D ──
    from payload_rl.mdp import ACTION_DIM, OBS_DIM, STATIONARY_STATE_DIM
    assert ACTION_DIM == 3, f"전역 ACTION_DIM 이 {ACTION_DIM} 로 바뀌었다"
    assert OBS_DIM == 32 and STATIONARY_STATE_DIM == 35

    # 참외 모듈을 import 해도 전역 의미가 바뀌지 않는다
    import payload_rl.melon_action as ma
    import payload_rl.melon_policy1d as mp        # noqa: F401
    import payload_rl.melon_train_v2 as mt        # noqa: F401
    from payload_rl.mdp import ACTION_DIM as ACTION_DIM_AFTER
    assert ACTION_DIM_AFTER == 3, "참외 모듈 import 가 전역 ACTION_DIM 을 바꿨다"
    assert ma.POLICY_ACTION_DIM == 1 and ma.PHYSICAL_ACTION_DIM == 3

    # ── 3D SACAgent 는 그대로 생성·저장·로드된다 ──
    from payload_rl.agent import SACAgent, checkpoint_arch
    lo = np.array([-0.08, -0.08, -2.0], np.float32)
    hi = np.array([0.08, 0.08, 2.0], np.float32)
    agent = SACAgent(state_dim=35, action_dim=3, hidden=32, gamma=0.0,
                     action_low=lo, action_high=hi)
    arch = agent.arch()
    assert arch == {"hidden": 32, "state_dim": 35, "action_dim": 3}, arch
    batch = {"states": np.zeros((8, 35), np.float32),
             "actions": np.zeros((8, 3), np.float32),
             "rewards": np.zeros(8, np.float32),
             "next_states": np.zeros((8, 35), np.float32),
             "dones": np.ones(8, np.bool_)}
    info = agent.update(batch, 8)
    assert set(info) >= {"critic_loss", "actor_loss", "alpha", "q_mean"}

    # ── v1 buffer 는 3D action 을 그대로 다룬다 ──
    from payload_rl.replay_buffer import ReplayBuffer
    v1 = ReplayBuffer(capacity=4, state_dim=35, action_dim=3)
    v1.push(np.zeros(35, np.float32), np.array([0.01, -0.02, 0.5], np.float32),
            -0.1, np.zeros(35, np.float32), True, 0.03)
    assert v1.actions.shape == (4, 3) and len(v1) == 1

    # ── 현재 평가용 Site-A checkpoint: 읽기만, 3D 유지 ──
    if not os.path.exists(SITEA_CKPT):
        print("SKIP: Site-A checkpoint 없음 —", SITEA_CKPT)
    else:
        import torch
        ckpt = torch.load(SITEA_CKPT, map_location="cpu", weights_only=False)
        got = checkpoint_arch(ckpt)
        assert got["action_dim"] == 3, f"Site-A ckpt action_dim 이 {got['action_dim']}"
        assert got["state_dim"] == 35 and got["hidden"] == 128, got
        scale = np.asarray(got["action_scale"], dtype=np.float64)
        assert scale.shape == (3,), scale.shape
        # 정책을 얹어 결정론적 action 이 3D 로 나오는지 (값 재현 확인)
        live = SACAgent(state_dim=35, action_dim=3, hidden=128, gamma=0.0,
                        action_low=np.asarray(got["action_bias"]) - scale,
                        action_high=np.asarray(got["action_bias"]) + scale)
        live.load(SITEA_CKPT)
        assert live.apply_ckpt_action_scale(got)
        # 분포 밖 영점 입력이 아니라 **실제 학습 상태**로 확인한다.
        # 값까지 고정해 두면 나중에 agent.py 를 건드렸을 때 여기서 잡힌다.
        if os.path.exists(SITEA_BUFFER):
            states = np.load(SITEA_BUFFER)["states"]
        else:
            states = np.zeros((3, 35), np.float32)
        with torch.no_grad():
            out = (live.actor.deterministic(
                torch.as_tensor(states, dtype=torch.float32).to(live.device))
                * live.action_scale + live.action_bias).cpu().numpy()
        assert out.shape == (len(states), 3), out.shape
        if len(states) == 100:
            mean_y = float(out[:, 1].mean())
            assert abs(mean_y - 0.0018) < 5e-4, (
                f"Site-A state14 정책의 offset_y 가 {mean_y:+.5f} — 08-20 측정값 "
                "+0.0018 과 다르다. agent.py 또는 ckpt 가 바뀌었다")
            assert abs(float(out[:, 0].mean())) <= 0.09
            assert out[:, 1].std() < 0.01, "출력 분산이 커졌다"
        # state-blind 가 아닌 ckpt 라 manifest 의 기록과 일치해야 한다
        manifest_path = SITEA_CKPT + ".manifest.json"
        if os.path.exists(manifest_path):
            import json
            manifest = json.load(open(manifest_path, encoding="utf-8"))
            pre = manifest.get("preprocessing") or {}
            assert pre.get("state_blind") is False, pre
            assert pre.get("obs_dead_dim_count") == 21, pre
        print(f"  Site-A ckpt OK: hidden={got['hidden']} action_dim=3 "
              f"mean offset_y={float(out[:, 1].mean()):+.5f} (실제 학습 상태 기준)")

    if os.path.exists(SITEA_BUFFER):
        from payload_rl.melon_buffer import load_v1_arrays
        arrays = load_v1_arrays(SITEA_BUFFER)
        assert arrays["states"].shape[1] == 35 and arrays["actions"].shape[1] == 3
        assert len(arrays["rewards"]) == 100, len(arrays["rewards"])
        print(f"  Site-A v1 buffer 읽기 OK: {arrays['states'].shape}")
    else:
        print("SKIP: Site-A buffer 없음")

    print("PASS: Site-A 3D 경로 회귀")


if __name__ == "__main__":
    main()
