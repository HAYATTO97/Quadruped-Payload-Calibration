#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/mdp.py — V60 페이로드 보정 MDP 정의

Observation 구성 (32D):
  Proprioception (29D): attitude(2) + angular_rate(3) + joint_pos(12) + joint_vel(12)
  Agent state    (3D) : offset_x, offset_y, payload_mass

  odom velocity 제외: 센서 장애 시 학습/배포 모두 위험.
  yaw 제외: drift 가 심해 노이즈만 늘어남.
  d_lateral 은 reward 에만 쓰고 state 에는 안 넣음 (배포 시 GPS 불가).

Action (3D): Δoffset_x, Δoffset_y, Δpayload_mass
Reward     : -α·d_lateral² - β·(|Δx| + |Δy| + |Δm|)

State = 최근 K 프레임의 (obs, action) 연결 → policy input = K × (obs + action)

설계 근거:
  - History augmentation: Haarnoja+ 2019 "Learning to Walk via Deep RL".
    하드웨어 latency 와 partial observation 때문에 non-Markovian 해지는 것을
    history 로 보완한다.
  - Obs 에는 배포 시에도 받을 수 있는 정보만 담는다 (IMU, joints, agent 변수).
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# ── Observation 키 ──
# Proprioception (29D): 배포 환경에서도 늘 들어오는, 가장 믿을 만한 센서
# Agent state (3D): agent 가 직접 설정한 값이라 노이즈 없음
OBS_KEYS: List[str] = [
    # attitude (2D): IMU, 페이로드 불균형의 직접 신호
    "roll_deg", "pitch_deg",
    # angular rate (3D): IMU, 동적 안정성
    "gyro_x", "gyro_y", "gyro_z",
    # joint position (12D): 보행 패턴과 페이로드 보상 자세
    "jp_0", "jp_1", "jp_2", "jp_3", "jp_4", "jp_5",
    "jp_6", "jp_7", "jp_8", "jp_9", "jp_10", "jp_11",
    # joint velocity (12D): 보행 동역학
    "jv_0", "jv_1", "jv_2", "jv_3", "jv_4", "jv_5",
    "jv_6", "jv_7", "jv_8", "jv_9", "jv_10", "jv_11",
    # agent state (3D): 현재 보정 파라미터 (스스로 설정한 값)
    "offset_x", "offset_y", "payload_mass",
]

ACTION_KEYS: List[str] = ["delta_x", "delta_y", "delta_mass"]

OBS_DIM = len(OBS_KEYS)       # 32
ACTION_DIM = len(ACTION_KEYS)  # 3
HISTORY_K = 3                  # 최근 K 프레임의 (obs + action) 을 이어 붙임

# Policy 입력 차원: K × (obs + action)
STATE_DIM = HISTORY_K * (OBS_DIM + ACTION_DIM)  # 3 × 35 = 105

# ── Lateral source options ──
LATERAL_RTK = "rtk"              # 실외: GNSS1/GNSS2 avg
LATERAL_BODY_ODOM = "body_odom"  # 실내: body_odom yaw + pos
LATERAL_ZED_BODY = "zed_body_vec"  # 실내 권장: ZED-body 위치차 벡터
LATERAL_ODOM_UTM = "odom_utm"    # 실외 권장: GX5 mscl IMU+RTK 융합 (utm_local_frame)
LATERAL_MARKER = "marker"        # 실내 (권장): AprilTag 기준선 기반 d_lateral


class HistoryBuffer:
    """최근 K 프레임의 (obs, action) 을 모아 policy input 을 만든다."""

    def __init__(self, k: int = HISTORY_K, obs_dim: int = OBS_DIM,
                 action_dim: int = ACTION_DIM):
        self.k = k
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.frame_dim = obs_dim + action_dim
        self.reset()

    def reset(self):
        self._frames: List[np.ndarray] = []

    def push(self, obs: np.ndarray, action: np.ndarray = None):
        """obs(32D) + action(3D) → frame(35D). action 이 None 이면 zeros."""
        if action is None:
            action = np.zeros(self.action_dim, dtype=np.float32)
        frame = np.concatenate([obs, action]).astype(np.float32)
        self._frames.append(frame)
        if len(self._frames) > self.k:
            self._frames.pop(0)

    def get_state(self) -> np.ndarray:
        """K frames 를 이어 (K × frame_dim,) flat vector 로 반환.
        K 개 미만이면 (에피소드 초반) 앞쪽을 zeros 로 패딩한다."""
        padded = []
        n_pad = self.k - len(self._frames)
        for _ in range(n_pad):
            padded.append(np.zeros(self.frame_dim, dtype=np.float32))
        padded.extend(self._frames)
        return np.concatenate(padded)

    @property
    def ready(self) -> bool:
        return len(self._frames) >= 1


@dataclass
class CalibrationMDP:
    # ── Dimensions ──
    obs_dim: int = OBS_DIM       # 32 (단일 프레임 관측 차원)
    action_dim: int = ACTION_DIM  # 3
    history_k: int = HISTORY_K    # 3
    state_dim: int = STATE_DIM    # 105 (policy input = K × (obs + action))

    # ── Action range (per step) ──
    delta_x_range: Tuple[float, float] = (-0.03, 0.03)    # m
    delta_y_range: Tuple[float, float] = (-0.03, 0.03)    # m
    delta_mass_range: Tuple[float, float] = (-0.5, 0.5)   # kg

    # ── Cumulative limits ──
    offset_x_limit: Tuple[float, float] = (-0.50, 0.50)   # m
    offset_y_limit: Tuple[float, float] = (-0.50, 0.50)   # m
    mass_limit: Tuple[float, float] = (0.0, 15.0)         # kg

    # ── Reward ──
    alpha: float = 10.0    # lateral deviation penalty
    beta: float = 1.0      # action magnitude penalty
    soft_d_lateral_m: float = 0.25   # soft boundary 시작점 (m)
    boundary_coeff: float = 100.0    # soft boundary 페널티 계수

    # ── Discount ──
    gamma: float = 0.99

    # ── Episode ──
    max_steps: int = 20
    step_interval_sec: float = 2.0  # 0.6m 전진해 d_lateral SNR 확보

    # ── Lateral source ──
    lateral_source: str = LATERAL_RTK  # "rtk" / "body_odom" / "zed_body_vec"

    def compute_reward(self, d_lateral: float,
                       delta_x: float, delta_y: float,
                       delta_mass: float) -> float:
        r = (-self.alpha * d_lateral ** 2
             - self.beta * (abs(delta_x) + abs(delta_y) + abs(delta_mass)))
        # Soft boundary: soft_d_lateral_m 을 넘은 만큼 페널티를 급격히 키운다
        excess = max(0.0, abs(d_lateral) - self.soft_d_lateral_m)
        r -= self.boundary_coeff * excess ** 2
        return r

    def clip_action(self, dx: float, dy: float, dm: float,
                    cur_x: float, cur_y: float, cur_m: float,
                    ) -> Tuple[float, float, float]:
        dx = np.clip(dx, *self.delta_x_range)
        dy = np.clip(dy, *self.delta_y_range)
        dm = np.clip(dm, *self.delta_mass_range)

        new_x = np.clip(cur_x + dx, *self.offset_x_limit)
        new_y = np.clip(cur_y + dy, *self.offset_y_limit)
        new_m = np.clip(cur_m + dm, *self.mass_limit)

        return new_x - cur_x, new_y - cur_y, new_m - cur_m

    def random_action(self) -> np.ndarray:
        return np.array([
            np.random.uniform(*self.delta_x_range),
            np.random.uniform(*self.delta_y_range),
            np.random.uniform(*self.delta_mass_range),
        ])


# ──────────────────────────────────────────────
# Stationary MDP (bandit, horizon=1)
# ──────────────────────────────────────────────
# 정지 상태에서 Δoffset 을 한 번에 크게 정하고, D 만큼 전진한 뒤 d_lateral RMS 로
# terminal 처리한다.
# - history_k = 1: 정지엔 temporal dynamics 가 없어 평균낸 obs 한 장만 쓴다
# - max_steps = 1: bandit, 1 에피소드 = 1 transition
# - gamma = 0: 미래 reward 를 bootstrap 하지 않음
# - delta_x/y_range 확대: one-shot 이라 per-step 누적이 없음
STATIONARY_STATE_DIM = OBS_DIM + ACTION_DIM  # 35 (K=1)


def make_stationary_mdp(
    delta_xy_range: float = 0.15,
    delta_mass_range: float = 2.0,
    alpha: float = 10.0,
    beta: float = 0.5,
    soft_d_lateral_m: float = 0.25,
    boundary_coeff: float = 100.0,
    delta_x_range: float = None,
    delta_y_range: float = None,
) -> CalibrationMDP:
    """Bandit 설정으로 초기화한 CalibrationMDP.

    주의: state_dim = OBS_DIM + ACTION_DIM (= 35), 즉 policy 네트워크의 input dim.

    delta_x_range / delta_y_range (2026-08-21 추가): 주면 축별 half-range 를 따로 쓴다.
    안 주면 `delta_xy_range` 를 양축에 적용한다(기존 동작). y 만 넓히는 설계를 위해서다 —
    08-10 실측에서 `d_lateral_limit` 4건이 전부 y>=+0.0508 이었고 음수쪽 실패는 0건이라
    축·방향별 위험이 다르다. x 를 같이 넓히면 회귀이므로 축을 분리한다.
    """
    dx = delta_xy_range if delta_x_range is None else float(delta_x_range)
    dy = delta_xy_range if delta_y_range is None else float(delta_y_range)
    return CalibrationMDP(
        obs_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        history_k=1,
        state_dim=STATIONARY_STATE_DIM,
        delta_x_range=(-dx, dx),
        delta_y_range=(-dy, dy),
        delta_mass_range=(-delta_mass_range, delta_mass_range),
        alpha=alpha,
        beta=beta,
        soft_d_lateral_m=soft_d_lateral_m,
        boundary_coeff=boundary_coeff,
        gamma=0.0,          # bandit
        max_steps=1,        # 1 trial = 1 transition
        step_interval_sec=0.0,  # 시간 기반 step 없음, distance-based
        lateral_source=LATERAL_MARKER,
    )
