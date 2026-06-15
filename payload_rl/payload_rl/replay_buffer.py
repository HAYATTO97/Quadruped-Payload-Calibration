#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/replay_buffer.py — numpy 기반 replay buffer

저장/로드: .npz (numpy compressed)
SAC 학습 시 sample()로 mini-batch 추출.
"""

import os
import numpy as np


class ReplayBuffer:

    def __init__(self, capacity: int = 100_000,
                 state_dim: int = 105, action_dim: int = 3):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.bool_)
        self.d_laterals = np.zeros(capacity, dtype=np.float32)  # 분석용

        self.ptr = 0
        self.size = 0

    def push(self, state: np.ndarray, action: np.ndarray,
             reward: float, next_state: np.ndarray,
             done: bool, d_lateral: float = 0.0):
        i = self.ptr
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done
        self.d_laterals[i] = d_lateral

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int = 256, indices: np.ndarray = None):
        """Random mini-batch sample.

        indices: 주어지면 그 idx pool 에서만 sample (with replacement).
            val/train split leakage 방지용 — calibrator 가 train_idx 만 넘기면
            val transition 이 학습에 들어가지 않음.
            None 이면 전체 buffer 에서 sample (default).
        """
        if indices is None:
            idx = np.random.randint(0, self.size, size=batch_size)
        else:
            pool = np.random.randint(0, len(indices), size=batch_size)
            idx = indices[pool]
        return {
            "states": self.states[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_states": self.next_states[idx],
            "dones": self.dones[idx],
        }

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(
            path,
            states=self.states[:self.size],
            actions=self.actions[:self.size],
            rewards=self.rewards[:self.size],
            next_states=self.next_states[:self.size],
            dones=self.dones[:self.size],
            d_laterals=self.d_laterals[:self.size],
        )

    def load(self, path: str):
        data = np.load(path)
        n = len(data["rewards"])
        if n > self.capacity:
            n = self.capacity
        self.states[:n] = data["states"][:n]
        self.actions[:n] = data["actions"][:n]
        self.rewards[:n] = data["rewards"][:n]
        self.next_states[:n] = data["next_states"][:n]
        self.dones[:n] = data["dones"][:n]
        if "d_laterals" in data:
            self.d_laterals[:n] = data["d_laterals"][:n]
        self.size = n
        self.ptr = n % self.capacity

    def __len__(self):
        return self.size

    def __repr__(self):
        return f"ReplayBuffer(size={self.size}/{self.capacity})"
