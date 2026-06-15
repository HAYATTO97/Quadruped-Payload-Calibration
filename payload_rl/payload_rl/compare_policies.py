#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""dirty99 vs clean82 오프라인 정책 비교.

bandit 이라 매 trial 중립(0,0,8.0) + 센서 obs 에서 델타를 정하고, 그 델타가 곧
권장 보정이 된다. 두 ckpt 를 같은 buffer 상태(states)에 deterministic 으로 먹여
권장 델타 분포를 비교한다. 오염 라벨이 학습된 정책을 (특히 y축에서) 얼마나
틀어놨는지 정량화하는 게 목적이다.
"""
import sys
import numpy as np
import torch
import torch.nn as nn

# tanh→real 스케일 (config: ss_delta_xy_range=0.08, ss_delta_mass_range=1.0)
SCALE = np.array([0.08, 0.08, 1.0])
AXES = ["delta_x", "delta_y", "delta_mass"]


def load_actor(ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu")["actor"]
    # 차원은 weight shape 에서 자동 추론
    w_in = sd["net.0.weight"]          # (hidden, state_dim)
    w_mean = sd["mean_head.weight"]    # (action_dim, hidden)
    hidden, state_dim = w_in.shape
    action_dim = w_mean.shape[0]
    net = nn.Sequential(
        nn.Linear(state_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU())
    mean_head = nn.Linear(hidden, action_dim)
    net.load_state_dict({k[len("net."):]: v for k, v in sd.items()
                         if k.startswith("net.")})
    mean_head.load_state_dict({k[len("mean_head."):]: v for k, v in sd.items()
                               if k.startswith("mean_head.")})
    net.eval(); mean_head.eval()

    def policy(states):  # states: (N, state_dim) → real delta (N, 3)
        with torch.no_grad():
            h = net(torch.FloatTensor(states))
            a = torch.tanh(mean_head(h)).numpy()
        return a * SCALE
    return policy, (state_dim, hidden, action_dim)


def main():
    dirty_ckpt, clean_ckpt, buf_path = sys.argv[1], sys.argv[2], sys.argv[3]
    states = np.load(buf_path)["states"]
    print(f"[states] {buf_path}  shape={states.shape}")

    p_dirty, dims = load_actor(dirty_ckpt)
    p_clean, _ = load_actor(clean_ckpt)
    print(f"[dims] state_dim={dims[0]} hidden={dims[1]} action_dim={dims[2]}")

    a_dirty = p_dirty(states)
    a_clean = p_clean(states)

    print(f"\n{'axis':>10} {'dirty99 μ±σ':>18} {'clean82 μ±σ':>18} "
          f"{'Δμ(clean-dirty)':>16} {'|Δ| mean':>10}")
    for j, ax in enumerate(AXES):
        d, c = a_dirty[:, j], a_clean[:, j]
        dmu = c.mean() - d.mean()
        absdiff = np.mean(np.abs(c - d))
        print(f"{ax:>10} {d.mean():+.4f}±{d.std():.4f}    "
              f"{c.mean():+.4f}±{c.std():.4f}    "
              f"{dmu:+.4f}{'':8s}{absdiff:.4f}")

    # 권장 보정은 중립 기준 델타. offset_y 가 핵심 축이다
    print(f"\n[권장 offset_y] dirty99={a_dirty[:,1].mean():+.4f}m  "
          f"clean82={a_clean[:,1].mean():+.4f}m  "
          f"(참고: 데이터 분석상 y*≈-0.03m)")
    # 두 정책 action 의 상관. 높을수록 라벨 오염 영향이 작다는 뜻
    for j, ax in enumerate(AXES):
        r = np.corrcoef(a_dirty[:, j], a_clean[:, j])[0, 1]
        print(f"  corr({ax}) = {r:+.3f}")


if __name__ == "__main__":
    main()
