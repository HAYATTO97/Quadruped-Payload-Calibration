#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/sac_calibrator.py — Online SAC payload calibration node

자동 학습 루프:
  에피소드 시작 → 전진 + action → reward → SAC update → 에피소드 종료
  → (auto_continue) 자동 다음 에피소드 / (긴급정지) 수동 대기

Features:
  - Online SAC: warmup(random) → policy training → checkpoint 저장
  - Auto-continue: 정상 종료 → 자동 다음 에피소드
  - 장애물 감지(ZED depth) → 회전 → heading 갱신 → 재시작
  - 넘어짐/한계 감지 → 긴급 정지 → 수동 재시작 (학습 이어서)
  - Ctrl+C → 체크포인트 저장 후 종료 → 다음 실행 시 이어서
  - 파라미터 YAML/CLI 조정 가능

Usage:
  # 새 학습
  ros2 run payload_rl sac_calibrator

  # 이어서 학습
  ros2 run payload_rl sac_calibrator --ros-args -p resume:=true

  # 파라미터 조정
  ros2 run payload_rl sac_calibrator --ros-args -p step_interval_sec:=3.0

  # YAML 설정
  ros2 run payload_rl sac_calibrator --ros-args \\
    --params-file src/payload_rl/config/sac_config.yaml

  # 평가 모드 (학습 없이 policy 실행)
  ros2 run payload_rl sac_calibrator --ros-args -p eval_mode:=true -p resume:=true

Keys (학습 중):
  [f/Enter] 에피소드 시작 (수동)
  [p]       auto_continue 토글
  [s]       긴급 정지
  [q]       저장 후 종료
"""

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:
    print("ERROR: PyTorch not found. Activate venv first:")
    print("  source ~/torch_env/bin/activate")
    sys.exit(1)

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import Imu, JointState, NavSatFix, Image, CompressedImage
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import Twist, Point, PoseStamped, TransformStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import UInt32, Float32, String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

try:
    from ghost_manager_interfaces.srv import SetParam as SetParamSrv
    _HAS_SETPARAM_SRV = True
except ImportError:
    SetParamSrv = None
    _HAS_SETPARAM_SRV = False

from payload_rl.common import (
    NAN, _fmt, quaternion_to_rpy_deg, dual_antenna_heading_deg,
    CSV_HEADER, CSVWriter, StepTransitionLogger,
    ImuSnapshot, OdomSnapshot, GnssFixSnapshot, JointStateSnapshot,
    OdomLateralTracker, GpsLateralTracker,
)
from payload_rl.mdp import (
    CalibrationMDP, OBS_DIM, ACTION_DIM, HistoryBuffer,
    LATERAL_RTK, LATERAL_BODY_ODOM, LATERAL_ZED_BODY, LATERAL_ODOM_UTM,
    LATERAL_MARKER, make_stationary_mdp, STATIONARY_STATE_DIM,
)
from payload_rl.replay_buffer import ReplayBuffer
from payload_rl.agent import SACAgent, BCPolicyWrapper
from payload_rl.marker_tracker import MarkerReferenceLineTracker

# AprilTag (optional, only if lateral_source=="marker")
try:
    import cv2
    from pupil_apriltags import Detector as _AprilTagDetector
    _HAS_APRILTAG = True
except ImportError:
    _HAS_APRILTAG = False

# Terminal UI
try:
    from rich.console import Console as _RichConsole
    from rich.live import Live as _RichLive
    from rich.panel import Panel as _RichPanel
    from rich.table import Table as _RichTable
    from rich.text import Text as _RichText
    _HAS_RICH = True
except ImportError:
    _HAS_RICH = False

# ZED 2i intrinsics (used when marker_source == "marker")
_ZED2I_HD1080 = {"fx": 1133.28, "fy": 1133.28, "cx": 960.02, "cy": 541.67}
_ZED2I_HD720 = {"fx": 551.14, "fy": 551.14, "cx": 638.00, "cy": 359.73}
_ZED2I_PROFILES = {(1280, 720): _ZED2I_HD720, (1920, 1080): _ZED2I_HD1080}


def _resolve_camera_params(w, h):
    prof = _ZED2I_PROFILES.get((w, h))
    if prof:
        return [prof["fx"], prof["fy"], prof["cx"], prof["cy"]]
    sx, sy = w / 1920, h / 1080
    return [_ZED2I_HD1080["fx"] * sx, _ZED2I_HD1080["fy"] * sy, w / 2.0, h / 2.0]


# ── State machine states ──
ST_INIT = "INIT"
ST_IDLE = "IDLE"             # 에피소드 대기 (사용자 재배치 중)
ST_EP_INIT = "EP_INIT"       # 에피소드 초기화 (4초 standstill + 20프레임 평균 → 기준선 확정)
ST_EP_READY = "EP_READY"     # 기준선 확정 후 사용자 확인 대기 ([f]/서비스 재호출 시 전진)
ST_EPISODE = "EPISODE"       # 주행 + 학습
ST_ROTATING = "ROTATING"
ST_EMERGENCY = "EMERGENCY"
ST_QUITTING = "QUITTING"


class SACCalibratorNode(Node):

    def __init__(self):
        super().__init__("sac_calibrator")

        # ═══════════════════════════════════════
        # Parameters
        # ═══════════════════════════════════════
        self._declare_params()
        self._p = lambda name: self.get_parameter(name).value

        # ═══════════════════════════════════════
        # Paths
        # ═══════════════════════════════════════
        base = os.path.expanduser(self._p("results_dir"))
        self._ckpt_dir = f"{base}/checkpoints"
        self._buffer_dir = f"{base}/buffer"
        _date = datetime.now().strftime("%Y%m%d")
        _ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._ts = _ts
        self._log_dir = f"{base}/{_date}/log"
        self._stats_dir = f"{base}/{_date}/stats"
        for d in [self._ckpt_dir, self._buffer_dir, self._log_dir, self._stats_dir]:
            os.makedirs(d, exist_ok=True)

        # ═══════════════════════════════════════
        # MDP (mode 분기)
        # ═══════════════════════════════════════
        self._mode = str(self._p("mode"))
        if self._mode == "stationary":
            # Bandit (horizon=1), K=1, action scale 확대, gamma=0, marker lateral
            self.mdp = make_stationary_mdp(
                delta_xy_range=float(self._p("ss_delta_xy_range")),
                delta_mass_range=float(self._p("ss_delta_mass_range")),
                alpha=float(self._p("reward_alpha")),
                beta=float(self._p("reward_beta")),
                soft_d_lateral_m=float(self._p("soft_d_lateral_m")),
                boundary_coeff=float(self._p("reward_boundary")),
            )
            self._history_k = 1
            state_dim = STATIONARY_STATE_DIM
            self.get_logger().info(
                f"[MODE] stationary (bandit): state_dim={state_dim}, "
                f"Δxy=±{self._p('ss_delta_xy_range')}m, "
                f"D={self._p('ss_forward_distance_m')}m, "
                f"N_trials={self._p('ss_n_trials')}")
        else:
            self._history_k = int(self._p("history_k"))
            self.mdp = CalibrationMDP(
                history_k=self._history_k,
                max_steps=int(self._p("max_steps")),
                step_interval_sec=float(self._p("step_interval_sec")),
                alpha=float(self._p("reward_alpha")),
                beta=float(self._p("reward_beta")),
                soft_d_lateral_m=float(self._p("soft_d_lateral_m")),
                boundary_coeff=float(self._p("reward_boundary")),
                gamma=float(self._p("gamma")),
                lateral_source=str(self._p("lateral_source")),
            )
            state_dim = self._history_k * (OBS_DIM + ACTION_DIM)
            self.mdp.state_dim = state_dim

        # ═══════════════════════════════════════
        # SAC Agent
        # ═══════════════════════════════════════
        # action range를 MDP에서 그대로 받아 actor의 tanh 출력 scale을 일치시킴.
        # 누락 시 default ±0.03/±0.5 가 사용되어 mdp range (stationary ±0.15/±2.0)
        # 와 어긋나 critic/actor action space mismatch 가 발생함.
        action_low = np.array([
            self.mdp.delta_x_range[0],
            self.mdp.delta_y_range[0],
            self.mdp.delta_mass_range[0],
        ], dtype=np.float32)
        action_high = np.array([
            self.mdp.delta_x_range[1],
            self.mdp.delta_y_range[1],
            self.mdp.delta_mass_range[1],
        ], dtype=np.float32)
        lr = float(self._p("lr"))
        self.agent = SACAgent(
            state_dim=state_dim,
            action_dim=ACTION_DIM,
            hidden=int(self._p("hidden_dim")),
            lr_actor=lr, lr_critic=lr, lr_alpha=lr,
            gamma=self.mdp.gamma,
            tau=float(self._p("tau")),
            init_alpha=float(self._p("init_alpha")),
            action_low=action_low,
            action_high=action_high,
        )
        self.get_logger().info(
            f"[AGENT] action range: low={action_low.tolist()}, "
            f"high={action_high.tolist()} (from MDP)")

        # ═══════════════════════════════════════
        # Replay Buffer
        # ═══════════════════════════════════════
        self._buffer_path = f"{self._buffer_dir}/replay_buffer.npz"
        self.buffer = ReplayBuffer(capacity=100_000,
                                   state_dim=state_dim, action_dim=ACTION_DIM)
        # transition idx ↔ val 멤버십 (seed=42, ~20%) — buffer capacity 만큼
        # 한 번 결정되어 buffer 가 늘어나도 멤버십 불변. val_critic_mse 평가와
        # _do_sac_updates 의 train batch sampling 양쪽에서 공유 → data leakage 방지.
        _val_rng = np.random.default_rng(42)
        self._val_split_mask = _val_rng.random(self.buffer.capacity) < 0.2

        # ═══════════════════════════════════════
        # Resume / Fresh
        # ═══════════════════════════════════════
        self._total_episodes = 0
        self._total_steps = 0
        if self._p("resume"):
            self._load_checkpoint()

        # eval 모드인데 체크포인트 없으면 경고
        if self._p("eval_mode") and not self._p("resume"):
            self.get_logger().error(
                "eval_mode=true 인데 resume=false → 랜덤 policy 실행됩니다! "
                "학습된 policy를 쓰려면 resume:=true 를 추가하세요.")
        if self._p("eval_mode") and self._total_episodes == 0:
            self.get_logger().warn(
                "eval_mode=true 인데 학습 이력이 없습니다 (episodes=0). "
                "학습을 먼저 진행하세요.")

        # ═══════════════════════════════════════
        # History Buffer
        # ═══════════════════════════════════════
        self._history = HistoryBuffer(k=self._history_k,
                                      obs_dim=OBS_DIM, action_dim=ACTION_DIM)

        # ═══════════════════════════════════════
        # Sensor Snapshots
        # ═══════════════════════════════════════
        self.imu_snap = ImuSnapshot()
        self.odom_snap = OdomSnapshot()       # gx5/nav/odom (RTK heading)
        self.body_odom_snap = OdomSnapshot()   # /odom (body, heading ref)
        self.zed_odom_snap = OdomSnapshot()    # ZED VIO
        self.utm_odom_snap = OdomSnapshot()    # /odom_utm (GX5 IMU+RTK 융합, utm_local_frame)
        self.gnss1_snap = GnssFixSnapshot()
        self.gnss2_snap = GnssFixSnapshot()
        self.joint_snap = JointStateSnapshot()

        # ═══════════════════════════════════════
        # Callback groups (MultiThreadedExecutor 전제)
        # ═══════════════════════════════════════
        # IMU / marker image 는 fall 감지 · 마커 갱신을 위해 다른 콜백이 블로킹돼도
        # 독립적으로 처리되어야 함 → ReentrantCallbackGroup (다른 thread 에서 동시 실행).
        # set_param service client 도 async future 를 다른 thread 에서 완료시키기 위해
        # ReentrantCallbackGroup. 그 외 (timer·service server·느린 subscription) 는
        # MutuallyExclusive (default) 로 FSM race 방지.
        self._sensor_cb_group = ReentrantCallbackGroup()
        self._svc_cb_group = ReentrantCallbackGroup()
        self._default_cb_group = MutuallyExclusiveCallbackGroup()

        # /set_param service client (V60 payload 파라미터 반영용)
        self._set_param_client = None
        if _HAS_SETPARAM_SRV:
            self._set_param_client = self.create_client(
                SetParamSrv, "/set_param",
                callback_group=self._svc_cb_group)
        else:
            self.get_logger().warn(
                "ghost_manager_interfaces 미설치 — set_param 호출 비활성")

        # ── Lateral trackers (reward 용) ──
        self.odom_lateral = OdomLateralTracker()
        self.utm_lateral = OdomLateralTracker()
        self.gnss1_lateral = GpsLateralTracker()
        self.gnss2_lateral = GpsLateralTracker()

        # ── Marker (AprilTag) 기반 tracker (실내 학습 전용) ──
        # subprocess 기반 _set_param 이 timer 블로킹 → marker detection 갱신 지연
        # 대응: stationary 모드는 age 허용치를 크게 (set_param 3회 후에도 유효)
        _marker_age = 8.0 if self._mode == "stationary" else 1.0
        self.marker_tracker = MarkerReferenceLineTracker(
            detection_max_age_sec=_marker_age)
        self._marker_detector = None
        self._marker_camera_params = None
        self._marker_last_detect_t = 0.0
        self._marker_consec_lost = 0
        # 시각화 전용 EMA (학습에는 영향 없음) — 노이즈 스무딩
        self._viz_robot_pos_ema = None       # np.array (3,)
        self._viz_robot_hdg_ema = None       # np.array (3,)
        self._marker_use = (self.mdp.lateral_source == LATERAL_MARKER
                             or bool(self._p("enable_marker")))
        if self._marker_use:
            if not _HAS_APRILTAG:
                self.get_logger().error(
                    "lateral_source='marker' 또는 enable_marker=true 인데 "
                    "cv2/pupil_apriltags 미설치. 마커 비활성.")
                self._marker_use = False
            else:
                profile, qsigma, sharp, qdecimate = self._resolve_detector_profile()
                self._marker_detector = _AprilTagDetector(
                    families=str(self._p("marker_family")),
                    nthreads=4, quad_decimate=qdecimate, quad_sigma=qsigma,
                    decode_sharpening=sharp, refine_edges=True)
                self.get_logger().info(
                    f"AprilTag detector initialized (family={self._p('marker_family')}, "
                    f"profile={profile}, quad_sigma={qsigma}, "
                    f"decode_sharpening={sharp}, quad_decimate={qdecimate})")

        # ── 프레임 단위 raw 로깅 CSV 경로 ──
        self._marker_frames_csv = f"{self._log_dir}/marker_frames_{_ts}.csv"

        # ── Obstacle detection ──
        self._min_depth = float("inf")
        self._min_depth_narrow = float("inf")
        self._depth_lock = threading.Lock()

        # ═══════════════════════════════════════
        # Subscriptions
        # ═══════════════════════════════════════
        # IMU 는 fall 감지 · safety 용 → ReentrantCallbackGroup 로 블로킹 회피
        self.create_subscription(
            Imu, "/mcu/state/imu", self._imu_cb, 50,
            callback_group=self._sensor_cb_group)
        self.create_subscription(Odometry, "/gx5/nav/odom", self._gx5_odom_cb, 10)
        self.create_subscription(Odometry, "/odom", self._body_odom_cb, 10)
        self.create_subscription(Odometry, "/zed/zed_node/odom", self._zed_odom_cb, 10)
        self.create_subscription(Odometry, "/odom_utm", self._utm_odom_cb, 10)
        self.create_subscription(NavSatFix, "/gx5/gnss1/fix", self._gnss1_cb, 10)
        self.create_subscription(NavSatFix, "/gx5/gnss2/fix", self._gnss2_cb, 10)
        self.create_subscription(JointState, "/mcu/state/jointURDF", self._joint_cb, 25)

        depth_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(
            Image, "/zed/zed_node/depth/depth_registered",
            self._depth_cb, depth_qos)

        # Marker image 구독 (marker mode 일 때만) — sensor group 으로 블로킹 회피
        if self._marker_use:
            marker_topic = str(self._p("marker_topic"))
            img_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST, depth=1)
            self.create_subscription(
                Image, marker_topic, self._marker_img_cb, img_qos,
                callback_group=self._sensor_cb_group)
            self.get_logger().info(f"Marker image 구독: {marker_topic}")

        # ═══════════════════════════════════════
        # Publishers
        # ═══════════════════════════════════════
        self.pub_action = self.create_publisher(UInt32, "/command/setAction", 10)
        self.pub_control = self.create_publisher(UInt32, "/command/setControlMode", 10)
        self.pub_twist = self.create_publisher(Twist, "/mcu/command/manual_twist", 10)

        # Visualization
        self.pub_d_lateral = self.create_publisher(Float32, "/payload_rl/d_lateral", 10)
        # 별도 터미널 모니터용 (marker_monitor -p state_topic:=/payload_rl/marker_state)
        self.pub_marker_state = self.create_publisher(
            String, "/payload_rl/marker_state", 10)
        self.pub_heading = self.create_publisher(Marker, "/payload_rl/heading_line", 10)
        self.pub_trajectory = self.create_publisher(Path, "/payload_rl/trajectory", 10)
        # Marker mode 전용 시각화
        self.pub_ref_line = self.create_publisher(
            Marker, "/payload_rl/episode_reference_line", 10)
        self.pub_ep_traj = self.create_publisher(
            Path, "/payload_rl/episode_trajectory", 10)
        self.pub_marker_pose = self.create_publisher(
            Marker, "/payload_rl/marker_pose", 10)
        self.pub_dlat_arrow = self.create_publisher(
            Marker, "/payload_rl/d_lateral_vector", 10)
        self.pub_marker_debug_image = self.create_publisher(
            CompressedImage, "/payload_rl/marker_debug_image/compressed", 10)

        # ── Static TF: payload_rl_marker 를 Foxglove TF tree 에 등록 ──
        # marker frame (code 규약): +x=right, +y=up, +z=toward robot
        # world (REP-103): +x=forward, +y=left, +z=up
        # 매핑: marker_x→world_+y, marker_y→world_+z, marker_z→world_+x
        # 해당 rotation 의 quaternion: (w, x, y, z) = (0.5, 0.5, 0.5, 0.5)
        self._static_tf_bc = StaticTransformBroadcaster(self)
        _tf = TransformStamped()
        _tf.header.stamp = self.get_clock().now().to_msg()
        _tf.header.frame_id = "world"
        _tf.child_frame_id = "payload_rl_marker"
        _tf.transform.rotation.w = 0.5
        _tf.transform.rotation.x = 0.5
        _tf.transform.rotation.y = 0.5
        _tf.transform.rotation.z = 0.5
        self._static_tf_bc.sendTransform(_tf)

        # ═══════════════════════════════════════
        # Service: 수동 에피소드 시작
        # ═══════════════════════════════════════
        self.srv_start = self.create_service(
            Trigger, "/payload_rl/start_episode", self._start_episode_service_cb)
        self.srv_abort = self.create_service(
            Trigger, "/payload_rl/abort", self._abort_service_cb)

        # ═══════════════════════════════════════
        # Twist streaming
        # ═══════════════════════════════════════
        self._twist_thread = None
        self._twist_stop = threading.Event()
        self._twist_lin_x = 0.0
        self._twist_ang_z = 0.0

        # ═══════════════════════════════════════
        # Episode state
        # ═══════════════════════════════════════
        self._fsm = ST_INIT
        self._episode_step = 0
        self._episode_start_time = 0.0
        self._episode_rewards = []
        self._episode_d_laterals = []
        self._agent_timer = None
        self._prev_state = None
        self._prev_action = None
        self._prev_obs: Optional[np.ndarray] = None
        self._auto_continue = bool(self._p("auto_continue"))
        self._last_end_reason = "none"
        # M1: walk 모드 진입 여부 플래그 — 세션 중엔 stand/walk 재전환 반복 방지
        # (stationary bandit 은 매 trial 전진 시작 시 _ensure_walk_mode 호출되므로 유효).
        self._walking_active = False
        # SAC loss 추적 (stationary 는 start_episode 를 안 거치므로 여기서도 초기화)
        self._last_critic_loss = 0.0
        self._last_actor_loss = 0.0
        self._episode_rewards = []
        self._episode_d_laterals = []

        # ── Step-level raw transition log (offline 재학습용, SAC 독립) ──
        self._step_log_path = f"{self._log_dir}/step_transitions_{_ts}.npz"
        self._step_logger = StepTransitionLogger(
            self._step_log_path, obs_dim=OBS_DIM, action_dim=ACTION_DIM)

        # ── Offset/mass ──
        self._offset_x = float(self._p("init_offset_x"))
        self._offset_y = float(self._p("init_offset_y"))
        self._payload_mass = float(self._p("payload_mass"))

        # ── Event CSV ──
        self._event_csv = CSVWriter(f"{self._log_dir}/sac_{_ts}.csv")

        # ── Stats CSV ──
        self._stats_path = f"{self._stats_dir}/training_stats_{_ts}.csv"
        with open(self._stats_path, "w") as f:
            f.write("episode,total_steps,ep_steps,ep_reward,d_lat_mean,"
                    "d_lat_max,critic_loss,actor_loss,alpha,buffer_size,"
                    "offset_x,offset_y,mass,reason\n")

        # ── Rosbag ──
        self._bag_proc = None
        if self._p("enable_rosbag"):
            self._start_rosbag()

        # ── Stationary session (mode=stationary 일 때만 attach) ──
        self._stationary: Optional["StationarySession"] = None
        if self._mode == "stationary":
            from payload_rl.stationary_fsm import StationarySession
            self._stationary = StationarySession(self)
            self.get_logger().info(
                "[MODE] Stationary session attached. "
                "/payload_rl/start_session 서비스 호출로 세션 시작.")

        # ── Main tick ──
        self.create_timer(0.1, self._tick)

        self._print_params()
        self.get_logger().info(f"SAC Calibrator initialized. Session: {_ts}")

        # 평가 메타 저장 (deferred — _stats_path 등이 정의된 이후 시점)
        if getattr(self, "_eval_meta_pending", False):
            self._save_eval_meta()

    # ═══════════════════════════════════════════
    # Parameter Declaration
    # ═══════════════════════════════════════════

    def _resolve_detector_profile(self):
        """detector_profile 파라미터 해석 → (profile_name, quad_sigma, decode_sharpening, quad_decimate).

        auto 인 경우 현재 시각 기준 18:00 ≤ h or h < 6 → night, else day.
        수동 override 는 -p detector_profile:=night|day.
        """
        req = str(self._p("detector_profile")).lower()
        if req == "auto":
            h = datetime.now().hour
            profile = "night" if (h < 6 or h >= 18) else "day"
        elif req in ("night", "day"):
            profile = req
        else:
            self.get_logger().warn(
                f"detector_profile='{req}' 알 수 없음 — auto 로 처리")
            h = datetime.now().hour
            profile = "night" if (h < 6 or h >= 18) else "day"
        qsigma = float(self._p(f"marker_quad_sigma_{profile}"))
        sharp = float(self._p(f"marker_decode_sharpening_{profile}"))
        qdecimate = float(self._p("marker_quad_decimate"))
        return profile, qsigma, sharp, qdecimate

    def _declare_params(self):
        D = self.declare_parameter
        # Training mode
        D("resume", False)
        D("eval_mode", False)
        D("eval_ckpt_path", "")                  # 명시 ckpt 평가용 (빈 값=ckpt_dir/latest.pt). SAC/BC 자동 감지.
        # ── Stationary bandit 모드 (정지 보정, horizon=1) ──
        # "walking" (기본, 기존 보행 중 K-step SAC) | "stationary" (정지 one-shot SAC)
        D("mode", "walking")
        D("ss_n_trials", 20)                     # 세션당 trial 수
        D("ss_standstill_duration_sec", 4.0)     # 정지 obs 평균 + 마커 기준선 수집 시간
        D("ss_standstill_sample_hz", 4.0)        # standstill 중 obs 샘플링 주파수
        D("ss_post_action_settle_sec", 0.5)      # action 적용 후 전진 시작 전 대기 (param propagation)
        D("ss_forward_lin_x", 0.3)               # 전진 속도 (m/s)
        D("ss_forward_distance_m", 3.0)          # 전진 거리 백업 캡 (m). 2026-06-09: 5.0→4.0→3.0 (4m 출발 1.5m 도착 = 2.5m). 정상 정지는 ss_min_marker_dist_m=1.5 주도. odom 기반 캡은 마커 lost 시에만 발동
        D("ss_max_forward_sec", 30.0)            # 전진 안전 타임아웃 (마커 미검출·장애물 대응)
        D("ss_post_forward_settle_sec", 0.5)     # 전진 종료 후 d_lat 측정 안정화 대기
        D("ss_min_frames_forward", 20)           # 전진 중 최소 검출 프레임 (미달 시 trial 폐기)
        # ★ high-payload caution: config 에서 2026-04-21 기준 0.08 / 1.0 로 override.
        #    declared default (여기) 는 일반 payload 기준. 실운용은 yaml 값 사용.
        D("ss_delta_xy_range", 0.15)             # Δoffset one-shot 범위 (일반 payload 기준)
        D("ss_delta_mass_range", 2.0)            # Δmass one-shot 범위 (일반 payload 기준)
        D("ss_checkpoint_every_trials", 5)       # N trials 마다 checkpoint
        D("ss_min_marker_dist_m", 1.5)           # 마커 근접 시 전진 중지 (= 정지 지점). 2026-06-09: →2.0→1.5 (4m 출발 1.5m 도착)
        D("ss_placement_target_dist_m", 4.0)     # 배치 목표 거리 (모니터 안내 표시용 — 동작에는 영향 없음)
        D("ss_fall_reward", -50.0)               # fall 시 buffer push 할 penalty reward
        D("ss_marker_forward_max_age", 0.5)      # 전진 중 마커 검출 허용 지연 (초)
        D("ss_marker_grace_frames", 10)
        D("ss_dlat_limit_consec_frames", 3)      # d_lat 한계 연속 초과 폴 수 (outlier 가드, 10Hz×3=0.3s)          # 전진 중 연속 미검출 허용 poll 수 (10Hz × 10 = 1s)
        # marker_lost 분류 (2026-06-12): 마지막 유효 검출이 |d_lat|>drift_dlat AND dist>=near_dist
        # 일 때만 진짜 drift 로 보고 페널티 유지. 그 외(근거리 검출한계·일시 노이즈)는 buffer 제외.
        D("ss_marker_lost_drift_dlat", 0.25)     # drift 판정 횡편차 임계 (= soft_d_lateral_m)
        D("ss_marker_lost_near_dist", 2.0)       # 이 거리 미만에서 끊기면 근거리 검출한계로 간주(제외)
        D("ss_reset_offset_each_trial", True)    # true=one-shot bandit (기본), false=contextual
        D("ss_ref_refresh_sec", 1.0)             # forward 시작 직전 ref 재고정 시간 (0=disable). 2026-04-24: 0.5→1.0 (옵션 C, session 4 에서 7건 false d_lat_limit 재발).
        # MDP
        D("history_k", 3)
        D("step_interval_sec", 2.0)
        D("max_steps", 20)
        D("reward_alpha", 14.0)          # 2026-06-09: 10.0→14.0 (이동 2.5m 로 d²항 ~0.69배 축소 보상)
        D("reward_beta", 1.0)
        D("soft_d_lateral_m", 0.25)     # soft boundary 시작점 (m)
        D("reward_boundary", 100.0)     # soft boundary 페널티 계수
        D("gamma", 0.99)
        D("lateral_source", "rtk")
        # Robot
        D("lin_x", 0.3)
        D("init_offset_x", 0.0)
        D("init_offset_y", 0.0)
        D("payload_mass", 8.0)
        D("reset_offset_each_episode", True)
        D("randomize_init_offset", True)         # 매 에피소드 ±range 무작위 초기 offset (domain randomization)
        D("init_offset_range_x", 0.2)            # m
        D("init_offset_range_y", 0.2)            # m
        D("init_mass_range", 0.5)                # kg
        # SAC
        D("hidden_dim", 256)
        D("lr", 0.0003)                  # SAC 표준값 (Haarnoja 2018)
        D("tau", 0.005)
        D("init_alpha", 0.2)
        D("batch_size", 256)
        D("warmup_steps", 500)          # 랜덤 action step 수 (step 기반)
        D("warmup_episodes", 0)          # 0 이면 warmup_steps 사용, >0 이면 에피소드 기반 (backward compat)
        D("updates_per_step", 1)
        # Safety
        D("max_roll_deg", 30.0)
        D("max_pitch_deg", 30.0)
        D("max_d_lateral_m", 1.0)       # 물리 안전 한계 (m) → 초과 시 에피소드 종료
        D("d_lateral_terminal_reward", -10.0)  # 한계 초과 시 추가 페널티
        D("min_obstacle_dist_m", 1.5)
        D("obstacle_clear_dist_m", 2.5)
        D("depth_roi_width", 0.6)           # 좌우 ROI 비율 (0.0~1.0, 중앙 기준)
        D("depth_roi_height", 0.5)          # 상하 ROI 비율 (0.0~1.0, 중앙 기준)
        # Auto-training
        D("auto_continue", False)        # 실내 마커 모드: 수동 재배치 필요 → 기본 false
        D("inter_episode_pause_sec", 3.0)
        D("rotation_speed", 0.3)
        # Recording
        D("save_interval_episodes", 5)
        D("enable_rosbag", False)
        D("results_dir", "~/chamdog_ws/results/payload_rl")
        # ── Marker (AprilTag) 실내 학습 전용 ──
        D("enable_marker", False)                # lateral_source="marker" 일 때 자동 true 처럼 동작
        D("marker_topic", "/zed/zed_node/rgb/image_rect_color")
        D("marker_size", 0.50)                   # AprilTag 한 변 (m)
        D("marker_family", "tag36h11")
        D("marker_detect_hz", 10.0)              # AprilTag 검출 주기 상한 (시각화 업데이트율에도 영향)
        D("marker_init_standstill_sec", 4.0)     # 에피소드 시작 전 standstill 시간
        D("marker_init_min_frames", 10)          # 기준선 최소 프레임 (미달 시 실패)
        D("marker_grace_lost_frames", 5)         # 연속 미검출 허용 프레임 수
        D("marker_min_frames_per_step", 5)       # step 당 최소 검출 프레임 (이하면 step 폐기 + marker_lost 종료)
        # ── AprilTag 검출 프로파일 (조명 조건별) ──
        # detector_profile: "auto" | "night" | "day"
        #   auto: 현재 시각 기준 — 18:00 ≤ h or h < 6 → night, else day
        #   night: 야간 인공조명 (균일·약한 광원, motion blur 영향 작음)
        #   day:   주광 환경 (강한 highlight/shadow, blur 시 패턴 깨짐 — TBD 튜닝 필요)
        D("detector_profile", "auto")
        D("marker_quad_decimate", 1.0)           # 공통 (낮추면 정확도↑ 속도↓)
        D("marker_quad_sigma_night", 0.8)        # 2026-04-20 야간 검증값
        D("marker_decode_sharpening_night", 0.5) # 2026-04-20 야간 검증값
        D("marker_quad_sigma_day", 0.8)          # TBD — 주광 학습 시 실측 튜닝
        D("marker_decode_sharpening_day", 0.5)   # TBD — 주광 학습 시 실측 튜닝
        D("marker_success_distance_m", 1.3)      # 마커까지 남은 거리 < 이 값 → 성공 종료 (truncation, bootstrap)
        D("marker_camera_height_m", 0.50)        # ZED 카메라 마운트 높이 (body 기준, 3D viz 용)
        D("marker_debug_image", True)            # 2D 검출 오버레이 이미지 publish (JPEG encode 부담 있음)
        D("enable_viz", True)                    # 통합 시각화 스위치: False 면 3D marker + 2D debug image 둘 다 끔 (학습 중 리소스 절약)
        D("viz_ema_alpha", 0.3)                  # 시각화 EMA 계수 (10fps에서 α=0.3 ≈ 5프레임 평균, 응답성↑ 스무딩↓ 균형)
        # ── 터미널 UI ──
        D("rich_display", True)                  # rich 기반 실시간 터미널 UI
        D("live_marker_log_hz", 2.0)             # IDLE 등 실시간 마커 로그 주기

    # ═══════════════════════════════════════════
    # Sensor Callbacks
    # ═══════════════════════════════════════════

    def _imu_cb(self, msg): self.imu_snap.update(msg)
    def _gx5_odom_cb(self, msg): self.odom_snap.update(msg)
    def _body_odom_cb(self, msg): self.body_odom_snap.update(msg)

    def _zed_odom_cb(self, msg): self.zed_odom_snap.update(msg)
    def _utm_odom_cb(self, msg): self.utm_odom_snap.update(msg)
    def _gnss1_cb(self, msg): self.gnss1_snap.update(msg)
    def _gnss2_cb(self, msg): self.gnss2_snap.update(msg)
    def _joint_cb(self, msg): self.joint_snap.update(msg)

    @staticmethod
    def _raw_image_to_gray(msg: Image):
        """raw sensor_msgs/Image → grayscale ndarray (AprilTag 검출용).

        JPEG 디코드 없이 raw 버퍼를 직접 grayscale 로 변환 (compressed 대비
        edge ringing 없음 → 원거리 코너 정밀도↑). ZED image_rect_color 는
        보통 bgra8. step(행 stride) 패딩까지 고려해 안전하게 reshape.
        """
        enc = (msg.encoding or "").lower()
        ch = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3,
              "mono8": 1, "8uc1": 1}.get(enc)
        if ch is None:
            return None
        h, w = msg.height, msg.width
        buf = np.frombuffer(msg.data, dtype=np.uint8)
        step = msg.step if msg.step else w * ch
        img = buf.reshape(h, step)[:, :w * ch].reshape(h, w, ch)
        if ch == 1:
            return img.reshape(h, w)
        code = {"bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY,
                "bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY}[enc]
        return cv2.cvtColor(img, code)

    def _marker_img_cb(self, msg: Image):
        """ZED rectified raw image → AprilTag 검출 → marker_tracker 갱신."""
        if self._marker_detector is None:
            return
        now = time.time()
        hz = float(self._p("marker_detect_hz"))
        if hz > 0 and (now - self._marker_last_detect_t) < (1.0 / hz):
            return
        self._marker_last_detect_t = now
        try:
            gray = self._raw_image_to_gray(msg)
            if gray is None:
                self.get_logger().warn(
                    f"지원 안 되는 image encoding: '{msg.encoding}' — 마커 검출 스킵",
                    throttle_duration_sec=5.0)
                return
            h, w = gray.shape[:2]
            if self._marker_camera_params is None:
                self._marker_camera_params = _resolve_camera_params(w, h)
                self.get_logger().info(
                    f"Marker camera params: {w}x{h} fx={self._marker_camera_params[0]:.1f}")
            marker_size = float(self._p("marker_size"))
            results = self._marker_detector.detect(
                gray, estimate_tag_pose=True,
                camera_params=self._marker_camera_params, tag_size=marker_size)
            if results:
                r = results[0]
                self.marker_tracker.update(r.pose_R, r.pose_t, now)
                self._marker_consec_lost = 0

                # ── 실시간 success-distance 체크 (viz 전에 실행 — 안전 최우선) ──
                if self._fsm == ST_EPISODE:
                    inst_dist = float(np.linalg.norm(r.pose_t))
                    success_dist_m = float(self._p("marker_success_distance_m"))
                    # 주기적 로그 (매 검출마다 찍히면 spam → throttle)
                    if not hasattr(self, "_last_dist_log_t"):
                        self._last_dist_log_t = 0.0
                    if now - self._last_dist_log_t > 0.5:
                        self.get_logger().info(
                            f"[inst] dist={inst_dist:.2f}m "
                            f"(threshold={success_dist_m}m)")
                        self._last_dist_log_t = now
                    if inst_dist < success_dist_m:
                        self.get_logger().warn(
                            f"마커까지 {inst_dist:.2f}m < {success_dist_m}m "
                            f"(instant) — SUCCESS")
                        self._finish_episode("success_distance")
                        return  # viz publish 건너뜀 (이미 종료)

                # 3D 시각화 (enable_viz=False 시 생략)
                if self._p("enable_viz"):
                    try:
                        self._publish_marker_pose_viz(r.pose_R, r.pose_t)
                    except Exception as e:
                        self.get_logger().warn(f"viz publish 실패: {e}")
            else:
                self._marker_consec_lost += 1
                self.marker_tracker.note_missed_detection(now)

                # ── 실시간 marker_lost terminal ──
                if self._fsm == ST_EPISODE:
                    grace_lost = int(self._p("marker_grace_lost_frames"))
                    if self._marker_consec_lost > grace_lost:
                        self.get_logger().warn(
                            f"마커 연속 미검출 {self._marker_consec_lost} > "
                            f"{grace_lost} — TERMINAL (instant)")
                        self._finish_episode("marker_lost")
                        return

            # ── 2D 오버레이 이미지 publish ── (enable_viz=False 시 생략)
            if self._p("enable_viz") and self._p("marker_debug_image"):
                try:
                    # 컬러 오버레이용 3채널 배경 (검출은 gray 로 했으므로 복원)
                    vis_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    self._publish_marker_debug_image(vis_bgr, msg.header, results)
                except Exception as e:
                    self.get_logger().warn(f"debug image publish 실패: {e}")
        except Exception as e:
            self.get_logger().warn(f"marker_img_cb error: {e}")

    def _start_episode_service_cb(self, request, response):
        """서비스 호출:
        - walking 모드: IDLE → 기준선 수집 / EP_READY → 전진 시작
        - stationary 모드: IDLE → 세션 시작 / WAIT_RETURN → 다음 trial 시작
        """
        # ── Stationary 모드 분기 ──
        if self._mode == "stationary" and self._stationary is not None:
            from payload_rl.stationary_fsm import (
                SS_IDLE, SS_WAIT_RETURN, SS_DONE, SS_EMERGENCY)
            s = self._stationary.state
            self.get_logger().info(
                f"[service] /payload_rl/start_episode (stationary trigger) in state {s}")
            try:
                if s in (SS_IDLE, SS_DONE):
                    n = int(self._p("ss_n_trials"))
                    self._stationary.start_session(n)
                    response.success = True
                    response.message = f"Stationary session started ({n} trials)"
                elif s == SS_WAIT_RETURN:
                    msg = self._stationary.on_service_call()
                    response.success = True
                    response.message = msg
                elif s == SS_EMERGENCY:
                    self._stationary.clear_emergency()
                    response.success = True
                    response.message = "EMERGENCY 해제 — IDLE 복귀. 재호출로 새 세션."
                else:
                    response.success = False
                    response.message = f"세션 진행 중 (state={s}) — 무시"
            except Exception as e:
                response.success = False
                response.message = f"Stationary start failed: {e}"
            return response

        # ── 기존 walking 모드 ──
        self.get_logger().info(f"[service] start_episode called in state {self._fsm}")
        try:
            if self._fsm in (ST_IDLE, ST_EMERGENCY):
                self.start_episode()
                response.success = True
                response.message = f"Episode #{self._total_episodes} baseline collecting"
            elif self._fsm == ST_EP_READY:
                self._begin_forward()
                response.success = True
                response.message = f"Episode #{self._total_episodes} forward start"
            elif self._fsm == ST_EP_INIT:
                response.success = False
                response.message = "기준선 수집 중 (EP_INIT) — 4초 기다린 뒤 EP_READY 에서 재호출"
            else:
                response.success = False
                response.message = f"Cannot advance from state {self._fsm}"
        except Exception as e:
            response.success = False
            response.message = f"Start failed: {e}"
        self.get_logger().info(f"[service] response: success={response.success} msg={response.message}")
        return response

    def _abort_service_cb(self, request, response):
        """현재 진행 중인 에피소드/세션 즉시 중단 → IDLE. 노드 유지."""
        try:
            self.on_stop()
            response.success = True
            response.message = "Abort OK — IDLE 복귀"
        except Exception as e:
            response.success = False
            response.message = f"Abort failed: {e}"
        return response

    def _depth_cb(self, msg):
        """ZED depth → wide/narrow ROI 최소 거리 갱신 + 실시간 장애물 체크."""
        try:
            if msg.encoding == "32FC1":
                depth = np.frombuffer(msg.data, dtype=np.float32
                                      ).reshape(msg.height, msg.width)
            elif msg.encoding == "16UC1":
                depth = np.frombuffer(msg.data, dtype=np.uint16
                                      ).reshape(msg.height, msg.width).astype(np.float32) / 1000.0
            else:
                return
            h, w = depth.shape
            rw = float(self._p("depth_roi_width"))
            rh = float(self._p("depth_roi_height"))
            margin_w = int(w * (1.0 - rw) / 2)
            margin_h = int(h * (1.0 - rh) / 2)
            roi = depth[margin_h: h - margin_h, margin_w: w - margin_w]
            valid = roi[np.isfinite(roi) & (roi > 0.1)]
            with self._depth_lock:
                self._min_depth = float(np.percentile(valid, 5)) if len(valid) > 10 else float("inf")
            # 실시간 장애물 체크 — 에피소드 중이면 즉시 회피
            if self._fsm == ST_EPISODE and self._min_depth < float(self._p("min_obstacle_dist_m")):
                self.get_logger().warn(f"Depth obstacle: {self._min_depth:.2f}m — stopping")
                self._handle_obstacle()
        except Exception as e:
            self.get_logger().debug(f"depth_cb error: {e}")

    # ═══════════════════════════════════════════
    # Observation (32D) — policy input 의 single frame
    # ═══════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        """32D: attitude(2) + gyro(3) + joints(24) + agent_state(3)."""
        r, p, _y, gx, gy, gz = self.imu_snap.get_full()
        jp, jv = self.joint_snap.get()

        vec = [r, p, gx, gy, gz]
        vec.extend(jp)   # 12
        vec.extend(jv)   # 12
        vec.extend([self._offset_x, self._offset_y, self._payload_mass])
        return np.array([0.0 if math.isnan(v) else v for v in vec],
                        dtype=np.float32)

    # ═══════════════════════════════════════════
    # Lateral Deviation (reward 계산 전용)
    # ═══════════════════════════════════════════

    def _get_d_lateral(self) -> float:
        src = self.mdp.lateral_source
        if src == LATERAL_MARKER:
            # 마커 모드: _agent_step 에서 수집 종료 후 별도로 계산. 여기서는 fallback 0.
            return 0.0
        if src == LATERAL_ODOM_UTM:
            ux, uy = self.utm_odom_snap.get()
            if not math.isnan(ux) and self.utm_lateral._initialized:
                d = self.utm_lateral.compute(ux, uy)
                if not math.isnan(d):
                    return d
            # fallback: body_odom (RTK 끊김 대비)
            ox, oy = self.body_odom_snap.get()
            if not math.isnan(ox) and self.odom_lateral._initialized:
                d = self.odom_lateral.compute(ox, oy)
                if not math.isnan(d):
                    return d
        if src == LATERAL_RTK:
            g1lat, g1lon = self.gnss1_snap.get()
            if not math.isnan(g1lat) and self.gnss1_lateral._initialized:
                d = self.gnss1_lateral.compute(g1lat, g1lon)
                if not math.isnan(d):
                    return d
        if src in (LATERAL_BODY_ODOM, LATERAL_RTK):
            ox, oy = self.body_odom_snap.get()
            if not math.isnan(ox) and self.odom_lateral._initialized:
                d = self.odom_lateral.compute(ox, oy)
                if not math.isnan(d):
                    return d
        if src == LATERAL_ZED_BODY:
            bx, by = self.body_odom_snap.get()
            zx, zy = self.zed_odom_snap.get()
            if not any(math.isnan(v) for v in (bx, by, zx, zy)):
                heading_rad = math.atan2(zx - bx, zy - by)
                if self.odom_lateral._initialized:
                    d = self.odom_lateral.compute(bx, by)
                    if not math.isnan(d):
                        return d
        return 0.0

    def _set_reference(self):
        """heading 기준선 갱신 — 에피소드 시작 시 항상 호출."""
        ox, oy = self.body_odom_snap.get()
        g1lat, g1lon = self.gnss1_snap.get()
        g2lat, g2lon = self.gnss2_snap.get()
        gx5_hdg = self.odom_snap.get_heading()
        ux, uy = self.utm_odom_snap.get()
        utm_hdg = self.utm_odom_snap.get_heading()

        if not (math.isnan(g1lat) or math.isnan(g2lat)):
            da_hdg = dual_antenna_heading_deg(g1lat, g1lon, g2lat, g2lon)
        else:
            da_hdg = gx5_hdg if not math.isnan(gx5_hdg) else self.body_odom_snap.get_heading()

        self.odom_lateral.set_reference(ox, oy,
                                        self.body_odom_snap.get_heading())
        self.utm_lateral.set_reference(ux, uy, utm_hdg)
        self.gnss1_lateral.set_reference(g1lat, g1lon, da_hdg)
        self.gnss2_lateral.set_reference(g2lat, g2lon, da_hdg)

        hdg_used = utm_hdg if self.mdp.lateral_source == LATERAL_ODOM_UTM else da_hdg
        self._log_event("REF_SET", f"hdg={hdg_used:.1f} src={self.mdp.lateral_source}")
        self._publish_heading_marker()

    # ═══════════════════════════════════════════
    # Robot Control
    # ═══════════════════════════════════════════

    def _set_param_async(self, name: str, value: float):
        """/set_param 에 단일 파라미터 async 전송. future 반환 (호출자가 대기)."""
        if self._set_param_client is None:
            self.get_logger().error(
                f"/set_param client 없음 (ghost_manager_interfaces 미설치?) — {name} 미적용")
            return None
        if not self._set_param_client.service_is_ready():
            if not self._set_param_client.wait_for_service(timeout_sec=0.5):
                self.get_logger().warn(f"/set_param 미준비 — skip {name}")
                return None
        req = SetParamSrv.Request()
        req.param.name = name
        req.param.val = [float(value)]
        return self._set_param_client.call_async(req)

    def _wait_futures(self, items, timeout_sec: float = 2.0) -> bool:
        """[(label, future), ...] 를 병렬로 대기. 전부 성공 시 True.

        MultiThreadedExecutor + ReentrantCallbackGroup 조합이라 response callback 은
        다른 thread 에서 처리됨 — 현재 콜백은 sleep 으로 양보만 하면 됨.
        2026-06-11: fail-open 수정 — None/timeout/reject/exception 을 False 로
        반환해 호출자(stationary trial)가 폐기 판단할 수 있게 함.
        """
        all_ok = True
        deadline = time.time() + timeout_sec
        for label, fut in items:
            if fut is None:
                all_ok = False
                continue
            while not fut.done() and time.time() < deadline:
                time.sleep(0.005)
            if not fut.done():
                self.get_logger().warn(f"/set_param {label} timeout")
                all_ok = False
                continue
            try:
                res = fut.result()
                if res is not None and hasattr(res, "result") and not res.result:
                    msg = getattr(res, "result_str", "")
                    self.get_logger().warn(
                        f"/set_param {label} rejected: {msg}")
                    all_ok = False
            except Exception as e:
                self.get_logger().warn(f"/set_param {label} exception: {e}")
                all_ok = False
        return all_ok

    def _apply_offset(self, ox: float, oy: float, mass: float) -> bool:
        """V60 payload 파라미터 3개를 async 로 병렬 갱신 (약 0.05~0.3s). 전부 성공 시 True."""
        futures = [
            ("PC_PEXTB_X", self._set_param_async("PC_PEXTB_X", ox)),
            ("PC_PEXTB_Y", self._set_param_async("PC_PEXTB_Y", oy)),
            ("PAYLOAD_MASS", self._set_param_async("PAYLOAD_MASS", mass)),
        ]
        return self._wait_futures(futures, timeout_sec=2.0)

    def _start_twist(self, lin_x: float, ang_z: float = 0.0):
        self._twist_lin_x = lin_x
        self._twist_ang_z = ang_z
        if self._twist_thread and self._twist_thread.is_alive():
            return
        self._twist_stop.clear()
        self._twist_thread = threading.Thread(target=self._twist_loop, daemon=True)
        self._twist_thread.start()

    def _stop_twist(self):
        # V60 규약 (memory: v60_twist_gait_behavior): Twist(0) 1회만 발행해야 gait 정지.
        # 반복 발행하면 gait cycle 유지되어 제자리 걸음 계속됨.
        self._twist_stop.set()
        if self._twist_thread:
            self._twist_thread.join(timeout=1.0)
        self._twist_thread = None
        self.pub_twist.publish(Twist())

    def _twist_loop(self):
        while not self._twist_stop.is_set():
            t = Twist()
            t.linear.x = self._twist_lin_x
            t.angular.z = self._twist_ang_z
            self.pub_twist.publish(t)
            time.sleep(0.05)  # 20Hz

    # ═══════════════════════════════════════════
    # State Machine
    # ═══════════════════════════════════════════

    def _tick(self):
        if self._fsm == ST_INIT:
            self._do_init()
        elif self._fsm == ST_IDLE:
            self._do_idle()
        elif self._fsm == ST_EP_INIT:
            self._do_ep_init()
        elif self._fsm == ST_EP_READY:
            pass  # 사용자 [f]/서비스 재호출 대기
        elif self._fsm == ST_ROTATING:
            self._do_rotating()
        # 전 상태에서 실시간 터미널 UI + 미탐지 카운트 업데이트
        self._update_live_ui()
        # 별도 터미널 모니터용 상태 발행 (rich_display 와 무관)
        self._publish_marker_state()

    def _do_init(self):
        # 로봇 명령은 보내지 않음 — 에피소드 시작([f]) 시에만 stand/walk 진입
        if (self._mode == "stationary"
                and bool(self._p("ss_reset_offset_each_trial"))):
            # one-shot bandit: resume 직후에도 checkpoint 의 실험 offset 을 들고
            # 있지 않는다 — 배치/복귀 구간은 항상 중립 (2026-06-12 복귀 중 전도)
            ox0 = float(self._p("init_offset_x"))
            oy0 = float(self._p("init_offset_y"))
            m0 = float(self._p("payload_mass"))
            self._offset_x, self._offset_y, self._payload_mass = ox0, oy0, m0
            self._apply_offset(ox0, oy0, m0)
        elif self._offset_x != 0 or self._offset_y != 0:
            self._apply_offset(self._offset_x, self._offset_y, self._payload_mass)
        self._log_event("START", f"session resume={self._p('resume')} "
                        f"episodes={self._total_episodes} buffer={len(self.buffer)}")
        self._fsm = ST_IDLE
        self._print_menu()

    def _ensure_walk_mode(self):
        """매 trial stand → walk 시퀀스 재진입.

        2026-04-23: M1 의 `_walking_active` 가드 제거. stationary 워크플로우에서
        사용자가 컨트롤러로 수동 후진하면 V60 가 walk 모드를 벗어나는데 플래그는
        True 로 남아 다음 trial 의 walk 재진입이 skip 되는 버그 발생.
        """
        self.pub_control.publish(UInt32(data=140))
        self.pub_action.publish(UInt32(data=1))  # stand
        time.sleep(0.5)
        self.pub_action.publish(UInt32(data=2))  # walk
        time.sleep(0.5)
        self._walking_active = True

    def _do_idle(self):
        """Auto-continue 로직."""
        if (self._auto_continue
                and self._last_end_reason in ("max_steps", "obstacle", "auto", "d_lateral_limit")
                and self._fsm == ST_IDLE):
            pause = float(self._p("inter_episode_pause_sec"))
            if not hasattr(self, "_idle_since"):
                self._idle_since = time.time()
            if time.time() - self._idle_since >= pause:
                del self._idle_since
                self.start_episode()

    def _do_rotating(self):
        """장애물 회피 회전 중 — 전방 clear 되면 정지."""
        with self._depth_lock:
            d = self._min_depth
        clear_dist = float(self._p("obstacle_clear_dist_m"))
        if d > clear_dist:
            self._stop_twist()
            time.sleep(1.0)  # settle
            self.get_logger().info(f"Obstacle cleared (depth={d:.1f}m). Resuming.")
            self._log_event("ROTATE_END", f"depth={d:.1f}")
            self._last_end_reason = "obstacle"
            self._fsm = ST_IDLE
            if hasattr(self, "_idle_since"):
                del self._idle_since
            self._idle_since = time.time()

    # ═══════════════════════════════════════════
    # Episode Management
    # ═══════════════════════════════════════════

    def start_episode(self):
        if self._fsm not in (ST_IDLE, ST_EMERGENCY):
            self.get_logger().warn(f"Cannot start in state {self._fsm}")
            return
        if hasattr(self, "_idle_since"):
            del self._idle_since

        # ── Offset 초기화/랜덤화 ──
        if self._p("reset_offset_each_episode"):
            self._offset_x = float(self._p("init_offset_x"))
            self._offset_y = float(self._p("init_offset_y"))
            self._payload_mass = float(self._p("payload_mass"))
        if self._p("randomize_init_offset"):
            rx = float(self._p("init_offset_range_x"))
            ry = float(self._p("init_offset_range_y"))
            rm = float(self._p("init_mass_range"))
            self._offset_x += np.random.uniform(-rx, rx)
            self._offset_y += np.random.uniform(-ry, ry)
            self._payload_mass += np.random.uniform(-rm, rm)
            self._offset_x = float(np.clip(self._offset_x, *self.mdp.offset_x_limit))
            self._offset_y = float(np.clip(self._offset_y, *self.mdp.offset_y_limit))
        self._apply_offset(self._offset_x, self._offset_y, self._payload_mass)

        # ── Lateral tracker 리셋 + heading 갱신 ──
        self.odom_lateral.reset()
        self.utm_lateral.reset()
        self.gnss1_lateral.reset()
        self.gnss2_lateral.reset()

        self._total_episodes += 1
        self._episode_rewards = []
        self._episode_d_laterals = []
        self._last_critic_loss = 0.0
        self._last_actor_loss = 0.0

        if self._marker_use and self.mdp.lateral_source == LATERAL_MARKER:
            # 마커 모드: ST_EP_INIT 에서 standstill + 20프레임 평균 → 기준선 확정
            self.marker_tracker.reset_for_new_episode(self._total_episodes)
            self._viz_robot_pos_ema = None   # 시각화 EMA 리셋
            self._viz_robot_hdg_ema = None
            self.marker_tracker.start_collecting("init")
            self._ep_init_started_at = time.time()
            self._episode_start_time = time.time()
            self._log_event("EP_INIT_START",
                            f"ep={self._total_episodes} standstill 시작 "
                            f"(기준선 수집)")
            # Standstill 로 진입 — 로봇이 움직이지 않게 stop_twist + stand
            self._stop_twist()
            # stand 자세 유지 (이미 stand 상태라고 가정, 안전차 apply 1번)
            self.pub_control.publish(UInt32(data=140))
            self.pub_action.publish(UInt32(data=1))
            self._fsm = ST_EP_INIT
            print(f"\n>>> Episode #{self._total_episodes} INIT "
                  f"(standstill {self._p('marker_init_standstill_sec')}s 동안 기준선 수집)")
            return

        # ── (non-marker 모드) 기존 방식: 즉시 EPISODE 진입 ──
        time.sleep(0.3)
        self._set_reference()

        # ── Trajectory 리셋 ──
        self._traj_msg = Path()
        self._traj_msg.header.frame_id = (
            "utm_local_frame" if self.mdp.lateral_source == LATERAL_ODOM_UTM else "world"
        )

        # ── History 리셋 ──
        self._history.reset()
        obs = self._get_obs()
        self._history.push(obs)

        # ── Episode 초기화 ──
        self._episode_step = 0
        self._episode_start_time = time.time()

        # ── 첫 action ──
        state = self._history.get_state()
        action = self._select_action(state)
        self._apply_action(action)
        self._prev_state = state
        self._prev_action = action
        self._episode_step = 1

        # ── 로봇 walk 모드 진입 + 전진 시작 ──
        self._ensure_walk_mode()
        lin_x = float(self._p("lin_x"))
        self._start_twist(lin_x)

        step_int = float(self._p("step_interval_sec"))
        self._agent_timer = self.create_timer(step_int, self._agent_step)

        self._log_event("EP_START",
                        f"ep={self._total_episodes} offset=({self._offset_x:+.3f},"
                        f"{self._offset_y:+.3f}) mass={self._payload_mass:.1f}")

        print(f"\n>>> Episode #{self._total_episodes} START "
              f"(max {self.mdp.max_steps} steps x {step_int}s)")
        self._fsm = ST_EPISODE

    def _do_ep_init(self):
        """마커 모드 에피소드 초기화: standstill 중 프레임 수집 → 기준선 확정 → EPISODE 진입."""
        duration = float(self._p("marker_init_standstill_sec"))
        elapsed = time.time() - self._ep_init_started_at
        if elapsed < duration:
            return  # 계속 수집 대기

        # 수집 종료 + 기준선 확정
        min_frames = int(self._p("marker_init_min_frames"))
        n_collected = self.marker_tracker.get_reference_init_frames()
        if n_collected < min_frames:
            # 실패 — IDLE 로 되돌림 (사용자 재배치 후 재시작)
            self.marker_tracker.stop_collecting()
            self.get_logger().error(
                f"기준선 수집 실패: {n_collected}/{min_frames} 프레임. "
                f"마커가 카메라 시야에 있는지 확인하고 재시작하세요.")
            self._log_event("EP_INIT_FAIL",
                            f"frames={n_collected}/{min_frames}")
            self._fsm = ST_IDLE
            self._last_end_reason = "init_fail"
            return

        ok = self.marker_tracker.finalize_reference_line()
        if not ok:
            self.get_logger().error("기준선 finalize 실패 (수치 문제) — IDLE 로 복귀")
            self._fsm = ST_IDLE
            self._last_end_reason = "init_fail"
            return

        # 기준선 확정 — 시각화 publish 1회
        self._publish_reference_line_viz()

        p0, h0 = self.marker_tracker.get_reference()
        p0_str = f"({p0[0]:+.3f}, {p0[1]:+.3f}, {p0[2]:+.3f})" if p0 is not None else "?"
        self.get_logger().info(
            f"기준선 확정 ({n_collected} frames) — p0_marker={p0_str}")
        self._log_event("EP_INIT_OK", f"frames={n_collected} p0={p0_str}")

        # 사용자 확인 대기 상태로 전환 ([f]/서비스 재호출 시 _begin_forward)
        self._fsm = ST_EP_READY
        print(f"\n>>> Episode #{self._total_episodes} READY "
              f"(기준선 확정 — [f] 또는 /payload_rl/start_episode 재호출로 전진 시작)")

    def _begin_forward(self):
        """EP_READY → EPISODE: walk + 전진 + agent timer 시작."""
        if self._fsm != ST_EP_READY:
            self.get_logger().warn(f"_begin_forward: wrong state {self._fsm}")
            return

        # ── EPISODE 진입 준비 ──
        self._traj_msg = Path()
        self._traj_msg.header.frame_id = "odom"
        self._ep_traj_msg = Path()
        self._ep_traj_msg.header.frame_id = "odom"

        self._history.reset()
        obs = self._get_obs()
        self._history.push(obs)

        self._episode_step = 0

        state = self._history.get_state()
        action = self._select_action(state)
        self._apply_action(action)
        self._prev_state = state
        self._prev_action = action
        self._prev_obs = obs.copy()
        self._episode_step = 1

        # walk 모드 진입 + 전진 시작 + step 타이머 시작
        self._ensure_walk_mode()
        lin_x = float(self._p("lin_x"))
        self._start_twist(lin_x)

        # 첫 step 수집 시작 (프레임 평균용)
        self.marker_tracker.start_collecting("step", step_idx=1)

        step_int = float(self._p("step_interval_sec"))
        self._agent_timer = self.create_timer(step_int, self._agent_step)

        self._episode_start_time = time.time()
        self._log_event("EP_START",
                        f"ep={self._total_episodes} offset=({self._offset_x:+.3f},"
                        f"{self._offset_y:+.3f}) mass={self._payload_mass:.1f}")

        print(f"\n>>> Episode #{self._total_episodes} RUNNING "
              f"(max {self.mdp.max_steps} steps × {step_int}s, "
              f"success_dist={self._p('marker_success_distance_m')}m)")
        self._fsm = ST_EPISODE

    def _agent_step(self):
        """매 step_interval 마다: transition 저장 → update → 새 action.

        done/truncated 분리:
          - terminal (buffer done=True): d_lat_exceeded, marker_lost, fall
          - truncation (buffer done=False, episode 종료): max_steps, success_distance, user_stop
        """
        if self._fsm != ST_EPISODE:
            return

        marker_mode = (self.mdp.lateral_source == LATERAL_MARKER)

        # ── 관측 + d_lateral ──
        obs = self._get_obs()
        self._history.push(obs, self._prev_action)
        s_next = self._history.get_state()

        # d_lateral 계산 (마커 모드: step 내 수집 프레임 평균)
        if marker_mode:
            d_lat, fwd_dist, dist_to_marker, n_used = self.marker_tracker.get_step_stats()
            min_frames = int(self._p("marker_min_frames_per_step"))
            marker_this_step_ok = (n_used >= min_frames) and not math.isnan(d_lat)
            if not marker_this_step_ok:
                # 프레임 부족 → step 폐기 + 에피소드 종료 (buffer push 안 함)
                self.get_logger().warn(
                    f"step 프레임 부족 ({n_used} < {min_frames}) — "
                    f"noisy transition 방지 위해 marker_lost 로 종료")
                self._finish_episode("marker_lost_low_frames")
                return
        else:
            d_lat = self._get_d_lateral()
            fwd_dist = NAN
            dist_to_marker = NAN
            marker_this_step_ok = True

        # ── Reward ──
        a = self._prev_action
        reward = self.mdp.compute_reward(d_lat, a[0], a[1], a[2])

        # ── 종료 판정 ──
        max_d_lat = float(self._p("max_d_lateral_m"))
        d_lat_exceeded = abs(d_lat) > max_d_lat and marker_this_step_ok

        # 마커 연속 미검출 허용치 초과 → terminal
        grace_lost = int(self._p("marker_grace_lost_frames"))
        marker_lost_terminal = (marker_mode and
                                 self._marker_consec_lost > grace_lost)

        # 성공 조건: 마커까지 남은 거리 < success_distance_m
        success_dist_m = float(self._p("marker_success_distance_m"))
        success = (marker_mode and marker_this_step_ok and
                    dist_to_marker < success_dist_m)

        # terminal: 미래 가치 없음 (bootstrap 안 함)
        terminal = d_lat_exceeded or marker_lost_terminal
        # truncation: 미래 가치 있음 (bootstrap) — episode 만 종료
        time_limit = self._episode_step >= self.mdp.max_steps
        episode_end = terminal or success or time_limit

        if d_lat_exceeded:
            reward += float(self._p("d_lateral_terminal_reward"))

        # ── Buffer 저장 (done 은 terminal 만 True) ──
        self.buffer.push(self._prev_state, a, reward, s_next, terminal, d_lat)
        self._total_steps += 1
        self._episode_rewards.append(reward)
        self._episode_d_laterals.append(d_lat)

        # ── Step-level raw log (offline 재학습용, history_k/알고리즘 독립) ──
        if self._prev_obs is not None:
            self._step_logger.push(
                ep_id=self._total_episodes,
                step_idx=self._episode_step,
                prev_obs=self._prev_obs,
                action=a,
                reward=reward,
                next_obs=obs,
                d_lateral=d_lat,
                terminal=terminal,
                truncated=(time_limit or success),
                success=success,
                offset_x=self._offset_x,
                offset_y=self._offset_y,
                payload_mass=self._payload_mass,
            )

        # ── SAC Update (online) ──
        if not self._p("eval_mode"):
            self._do_sac_updates()

        # ── Step 로그 (CSV) ──
        fwd_str = f"{fwd_dist:+.3f}" if not math.isnan(fwd_dist) else "na"
        dist_str = f"{dist_to_marker:.3f}" if not math.isnan(dist_to_marker) else "na"
        self._log_event("STEP",
            f"step={self._episode_step} d_lat={d_lat:+.4f} fwd={fwd_str} "
            f"mdist={dist_str} reward={reward:+.4f} "
            f"action=({a[0]:+.4f},{a[1]:+.4f},{a[2]:+.3f}) "
            f"critic={self._last_critic_loss:.4f} alpha={self.agent.alpha.item():.4f}",
            delta_x=a[0], delta_y=a[1], delta_mass=a[2], reward=reward)

        # ── 시각화 publish ──
        self.pub_d_lateral.publish(Float32(data=d_lat))
        if marker_mode:
            self._publish_episode_trajectory_viz()
            self._publish_dlat_arrow_viz(d_lat)
        else:
            self._publish_trajectory()

        # ── Terminal 출력 ──
        if marker_mode:
            print(f"  step {self._episode_step:2d}/{self.mdp.max_steps}  "
                  f"d_lat={d_lat:+.4f}m  fwd={fwd_str}m  mdist={dist_str}m  "
                  f"r={reward:+.3f}  offset=({self._offset_x:+.3f},{self._offset_y:+.3f})  "
                  f"buf={len(self.buffer)}")
        else:
            print(f"  step {self._episode_step:2d}/{self.mdp.max_steps}  "
                  f"d_lat={d_lat:+.4f}m  r={reward:+.3f}  "
                  f"offset=({self._offset_x:+.3f},{self._offset_y:+.3f})  "
                  f"buf={len(self.buffer)}")

        # ── 종료 분기 ──
        if d_lat_exceeded:
            self.get_logger().warn(
                f"d_lateral={d_lat:+.3f}m > limit {max_d_lat}m — TERMINAL")
            self._finish_episode("d_lateral_limit")
            return
        if marker_lost_terminal:
            self.get_logger().warn(
                f"마커 연속 미검출 {self._marker_consec_lost} 프레임 > {grace_lost} — TERMINAL")
            self._finish_episode("marker_lost")
            return
        if success:
            self.get_logger().info(
                f"마커까지 {dist_to_marker:.2f}m < {success_dist_m}m — SUCCESS")
            self._finish_episode("success_distance")
            return
        if time_limit:
            self._finish_episode("max_steps")
            return

        # ── 안전 체크 ──
        safety = self._check_safety()
        if safety:
            self._finish_episode(safety)
            return

        # ── 장애물 체크 ──
        if self._check_obstacle():
            self._handle_obstacle()
            return

        # ── 다음 action ──
        self._prev_state = s_next
        self._prev_obs = obs.copy()
        self._prev_action = self._select_action(s_next)
        self._apply_action(self._prev_action)
        self._episode_step += 1

        # 마커 모드: 다음 step 용 프레임 수집 시작
        if marker_mode:
            self.marker_tracker.start_collecting("step", step_idx=self._episode_step)

    def _finish_episode(self, reason: str):
        if self._agent_timer:
            self._agent_timer.cancel()
            self._agent_timer = None
        self._stop_twist()

        # ── 미완성 step은 buffer에 넣지 않음 (2s 미달 → action-결과 불일치) ──

        elapsed = time.time() - self._episode_start_time
        self._prev_state = None
        self._prev_action = None
        self._prev_obs = None

        # ── 마커 frame 로그 flush (마커 모드) ──
        if self._marker_use:
            try:
                n = self.marker_tracker.flush_frame_log(self._marker_frames_csv, append=True)
                if n > 0:
                    self.get_logger().debug(f"marker frames saved: {n} rows")
            except Exception as e:
                self.get_logger().warn(f"marker frame log flush 실패: {e}")

        # ── Step-level raw transition log flush (offline 재학습용) ──
        try:
            n_step = self._step_logger.flush_episode(end_reason=reason)
            if n_step > 0:
                self.get_logger().debug(
                    f"step transitions saved: {n_step} rows → {self._step_log_path}")
        except Exception as e:
            self.get_logger().warn(f"step transition log flush 실패: {e}")

        # ── Stats ──
        ep_reward = sum(self._episode_rewards) if self._episode_rewards else 0.0
        d_lats = self._episode_d_laterals
        d_mean = np.mean(np.abs(d_lats)) if d_lats else 0.0
        d_max = np.max(np.abs(d_lats)) if d_lats else 0.0

        # ── 체크포인트 저장 ──
        save_int = int(self._p("save_interval_episodes"))
        if self._total_episodes % save_int == 0 or reason in ("fall", "quit"):
            self._save_checkpoint()

        # ── 로그 ──
        self._log_event("EP_END",
                        f"ep={self._total_episodes} {reason} steps={self._episode_step} "
                        f"{elapsed:.1f}s d_lat_mean={d_mean:.4f}")
        self._write_stats(reason, ep_reward, d_mean, d_max)
        self._print_episode_summary(elapsed, reason, ep_reward, d_mean, d_max)

        # ── 상태 전이 ──
        self._last_end_reason = reason
        if reason == "fall":
            self._fsm = ST_EMERGENCY
            print("\n  *** EMERGENCY STOP (넘어짐) *** [f] 로 수동 재시작")
        else:
            self._fsm = ST_IDLE
            if hasattr(self, "_idle_since"):
                del self._idle_since
            self._idle_since = time.time()

    # ═══════════════════════════════════════════
    # SAC Learning
    # ═══════════════════════════════════════════

    def _select_action(self, state: np.ndarray) -> np.ndarray:
        # eval_mode 는 warmup 가드 우회 — eval 시 meta.json 을 안 읽어
        # _total_steps=0 으로 남아 모든 trial 이 random_action 이 되는
        # 버그 수정 (2026-06-11. 과거 4/28-29 평가 전부 random 이었음)
        if self._p("eval_mode"):
            return self.agent.select_action(state, deterministic=True)
        warmup_steps = int(self._p("warmup_steps"))
        warmup_eps = int(self._p("warmup_episodes"))
        if warmup_steps > 0:
            in_warmup = self._total_steps < warmup_steps
        else:
            in_warmup = self._total_episodes <= warmup_eps
        if in_warmup:
            return self.mdp.random_action()
        return self.agent.select_action(state, deterministic=self._p("eval_mode"))

    def _apply_action(self, action: np.ndarray) -> bool:
        dx, dy, dm = self.mdp.clip_action(
            action[0], action[1], action[2],
            self._offset_x, self._offset_y, self._payload_mass)
        self._offset_x += dx
        self._offset_y += dy
        self._payload_mass += dm
        return self._apply_offset(self._offset_x, self._offset_y, self._payload_mass)

    def _do_sac_updates(self):
        batch_size = int(self._p("batch_size"))
        n_updates = int(self._p("updates_per_step"))
        n = len(self.buffer)
        if n < batch_size:
            return
        # val transition 을 train 에서 제외 — _evaluate_val_critic_mse 와
        # 동일한 mask 사용 (data leakage 방지).
        train_idx = np.where(~self._val_split_mask[:n])[0]
        # 초기엔 train 표본이 batch_size 미만일 수 있음 — 그 동안만 전체에서 sample
        # (warmup 직후 1~2 update 한정). 이후엔 val 제외하고 학습.
        sample_idx = train_idx if len(train_idx) >= batch_size else None
        for _ in range(n_updates):
            batch = self.buffer.sample(batch_size, indices=sample_idx)
            info = self.agent.update(batch, batch_size)
            self._last_critic_loss = info["critic_loss"]
            self._last_actor_loss = info["actor_loss"]

    # ═══════════════════════════════════════════
    # Safety
    # ═══════════════════════════════════════════

    def _check_safety(self) -> Optional[str]:
        r, p, _ = self.imu_snap.get()
        max_r = float(self._p("max_roll_deg"))
        max_p = float(self._p("max_pitch_deg"))
        if not math.isnan(r) and abs(r) > max_r:
            self.get_logger().error(f"FALL DETECTED: roll={r:.1f} > {max_r}")
            return "fall"
        if not math.isnan(p) and abs(p) > max_p:
            self.get_logger().error(f"FALL DETECTED: pitch={p:.1f} > {max_p}")
            return "fall"
        return None

    def _check_obstacle(self) -> bool:
        with self._depth_lock:
            d = self._min_depth
        threshold = float(self._p("min_obstacle_dist_m"))
        return d < threshold

    def _handle_obstacle(self):
        """에피소드 중 장애물 → 정지 → 회전 모드 전환."""
        if self._agent_timer:
            self._agent_timer.cancel()
            self._agent_timer = None

        # ── 미완성 step은 buffer에 넣지 않음 (장애물 중단 → 2s 미달) ──

        self._stop_twist()
        self._prev_state = None
        self._prev_action = None

        with self._depth_lock:
            d = self._min_depth
        self.get_logger().warn(f"Obstacle at {d:.1f}m — rotating to clear")
        self._log_event("OBSTACLE", f"depth={d:.1f}")

        # 회전 시작
        rot_speed = float(self._p("rotation_speed"))
        self._start_twist(0.0, rot_speed)
        self._fsm = ST_ROTATING

    # ═══════════════════════════════════════════
    # Checkpoint
    # ═══════════════════════════════════════════

    def _save_checkpoint(self):
        ckpt_path = f"{self._ckpt_dir}/latest.pt"
        self.agent.save(ckpt_path)
        self.buffer.save(self._buffer_path)

        meta = {
            "total_episodes": self._total_episodes,
            "total_steps": self._total_steps,
            "offset_x": self._offset_x,
            "offset_y": self._offset_y,
            "payload_mass": self._payload_mass,
            "timestamp": datetime.now().isoformat(),
        }
        import json
        with open(f"{self._ckpt_dir}/meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        # 에피소드 번호 별 백업 (매 save_interval)
        ep_path = f"{self._ckpt_dir}/ep_{self._total_episodes:04d}.pt"
        self.agent.save(ep_path)

        # ── best.pt 자동 갱신 (val critic MSE 기준, 2026-04-27 추가) ──
        # buffer 의 fixed split (seed 42, 20%) 으로 평가. bandit γ=0 이므로
        # target = reward (terminal=True 가정).
        val_mse = self._evaluate_val_critic_mse()
        if val_mse is not None:
            if val_mse < getattr(self, "_best_val_mse", float("inf")):
                self._best_val_mse = val_mse
                best_path = f"{self._ckpt_dir}/best.pt"
                self.agent.save(best_path)
                with open(f"{self._ckpt_dir}/best_meta.json", "w") as f:
                    json.dump({
                        "episode": self._total_episodes,
                        "total_steps": self._total_steps,
                        "val_critic_mse": float(val_mse),
                        "buffer_size": len(self.buffer),
                        "timestamp": datetime.now().isoformat(),
                    }, f, indent=2)
                self.get_logger().info(
                    f"  best.pt updated (val_mse={val_mse:.3f} "
                    f"@ ep={self._total_episodes})")

        self.get_logger().info(
            f"Checkpoint saved: ep={self._total_episodes} buf={len(self.buffer)}")

    def _evaluate_val_critic_mse(self) -> "Optional[float]":
        """Buffer 의 transition-idx 기반 deterministic split (seed 42, ~20%) 으로
        critic MSE 평가.

        bandit (γ=0) 이라 target=reward. 최소 32 transition 이상일 때만 평가.

        주의: 이전 구현은 rng.permutation(n) 을 썼는데 n 이 매번 증가하면
        같은 seed 라도 permutation 결과가 바뀜 → val 멤버십 흔들림 →
        val MSE noisy → best.pt 선정 불안정. transition idx 별로 한 번
        결정된 val/train 멤버십이 buffer 가 늘어나도 불변하도록 수정.
        """
        n = len(self.buffer)
        if n < 32:
            return None
        try:
            import torch
            # __init__ 에서 한 번 생성한 mask 공유 — _do_sac_updates 의 train_idx
            # 와 정확히 disjoint (val ∪ train = buffer 전체, leakage 0).
            val_idx = np.where(self._val_split_mask[:n])[0]
            if len(val_idx) < 8:
                return None  # val 표본 부족 (초기 buffer 가 작아 val 8개 미만)
            states = self.buffer.states[val_idx]
            actions = self.buffer.actions[val_idx]
            rewards = self.buffer.rewards[val_idx]
            with torch.no_grad():
                s = torch.FloatTensor(states).to(self.agent.device)
                a = torch.FloatTensor(actions).to(self.agent.device)
                q1, q2 = self.agent.critic(s, a)
                target = torch.FloatTensor(rewards).unsqueeze(-1)
                target = target.to(self.agent.device)
                mse_q1 = ((q1 - target) ** 2).mean().item()
                mse_q2 = ((q2 - target) ** 2).mean().item()
            return float((mse_q1 + mse_q2) / 2.0)
        except Exception as e:
            self.get_logger().warn(f"val critic 평가 실패: {e}")
            return None

    def _save_eval_meta(self):
        """평가 모드 ckpt ↔ session csv 매핑용 메타 저장.

        init 시 _load_checkpoint 직후엔 self._stats_path 등이 미정의이므로
        모든 path 가 set 된 init 끝 시점에 호출.
        """
        try:
            import json
            eval_meta = {
                "session_ts": self._ts,
                "eval_ckpt_path": getattr(self, "_eval_loaded_ckpt_path", ""),
                "eval_kind": getattr(self, "_eval_kind", "?"),
                "training_stats_csv": os.path.abspath(self._stats_path),
                "marker_frames_csv": os.path.abspath(self._marker_frames_csv),
                "sac_event_csv": os.path.abspath(
                    f"{self._log_dir}/sac_{self._ts}.csv"),
                "payload_mass": float(self._payload_mass),
                "ss_n_trials": int(self._p("ss_n_trials")),
                "mode": str(self._p("mode")),
                "started_at": datetime.now().isoformat(timespec="seconds"),
            }
            date_dir = os.path.dirname(self._log_dir)
            meta_path = f"{date_dir}/eval_meta_{self._ts}.json"
            with open(meta_path, "w") as f:
                json.dump(eval_meta, f, indent=2, ensure_ascii=False)
            self.get_logger().info(f"eval meta saved: {meta_path}")
        except Exception as e:
            self.get_logger().warn(f"eval meta save 실패: {e}")

    def _load_checkpoint(self) -> bool:
        # eval_ckpt_path 가 지정되면 그 경로 우선, 아니면 ckpt_dir/latest.pt
        eval_path = str(self._p("eval_ckpt_path") or "").strip()
        ckpt_path = eval_path if eval_path else f"{self._ckpt_dir}/latest.pt"
        is_eval = bool(self._p("eval_mode"))
        if not os.path.exists(ckpt_path):
            self.get_logger().warn(
                f"No checkpoint at {ckpt_path} — starting fresh")
            return False
        try:
            # ckpt key 로 SAC vs BC 자동 감지
            import torch
            ckpt_data = torch.load(ckpt_path, map_location="cpu",
                                   weights_only=False)
            if "policy" in ckpt_data and "actor" not in ckpt_data:
                # BC ckpt — eval_mode 에서만 의미 있음 (학습 path 없음)
                if not is_eval:
                    self.get_logger().error(
                        "BC ckpt 는 eval_mode=true 에서만 사용 가능")
                    return False
                self.agent = BCPolicyWrapper(ckpt_path)
                self._eval_kind = "bc"
                self.get_logger().info(f"BC ckpt loaded: {ckpt_path}")
            elif "actor" in ckpt_data:
                self.agent.load(ckpt_path)
                self._eval_kind = "sac"
                self.get_logger().info(f"SAC ckpt loaded: {ckpt_path}")
            else:
                raise KeyError(f"Unknown ckpt format keys={list(ckpt_data.keys())}")

            # buffer / meta 는 평가 시 의미 없으므로 skip
            if not is_eval:
                if os.path.exists(self._buffer_path):
                    self.buffer.load(self._buffer_path)

                import json
                meta_path = f"{self._ckpt_dir}/meta.json"
                if os.path.exists(meta_path):
                    with open(meta_path) as f:
                        meta = json.load(f)
                    self._total_episodes = meta.get("total_episodes", 0)
                    self._total_steps = meta.get("total_steps", 0)

                self.get_logger().info(
                    f"Resumed: ep={self._total_episodes} "
                    f"steps={self._total_steps} buf={len(self.buffer)}")
            else:
                # 평가 모드: 메타 저장은 init 끝에서 deferred 호출
                # (이 시점에 self._stats_path/_marker_frames_csv 가 아직 정의 안 됨)
                self._eval_loaded_ckpt_path = os.path.abspath(ckpt_path)
                self._eval_meta_pending = True
            return True
        except Exception as e:
            self.get_logger().error(
                f"Checkpoint load failed: {e} — starting fresh")
            return False

    # ═══════════════════════════════════════════
    # Visualization
    # ═══════════════════════════════════════════

    def _publish_heading_marker(self):
        """heading 기준선 Marker (Foxglove/RViz2 용)."""
        use_utm = self.mdp.lateral_source == LATERAL_ODOM_UTM
        m = Marker()
        m.header.frame_id = "utm_local_frame" if use_utm else "world"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "heading"
        m.id = 0
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.05
        m.color.r = 0.0
        m.color.g = 1.0
        m.color.b = 0.0
        m.color.a = 0.8

        if use_utm:
            ox, oy = self.utm_odom_snap.get()
            hdg = self.utm_odom_snap.get_heading()
        else:
            ox, oy = self.body_odom_snap.get()
            hdg = self.body_odom_snap.get_heading()
        if any(math.isnan(v) for v in (ox, oy, hdg)):
            return
        hdg_rad = math.radians(hdg)
        length = 5.0
        p1 = Point(x=ox, y=oy, z=0.3)
        p2 = Point(x=ox + length * math.cos(hdg_rad),
                    y=oy + length * math.sin(hdg_rad), z=0.3)
        m.points = [p1, p2]
        self.pub_heading.publish(m)

    def _publish_reference_line_viz(self):
        """에피소드 기준선 — marker frame 의 (p0, h0) 그대로 사용 (odom 불필요).

        p0 = robot 시작 위치 (marker frame), h0 = 시작 heading (unit vector, 로봇→마커 방향).
        p0 부터 p0 + length·h0 (마커/전진 방향) 선 그림.
        """
        p0, h0 = self.marker_tracker.get_reference()
        if p0 is None or h0 is None:
            return
        length = 6.0
        p1 = (p0[0] + length * h0[0],
              p0[1] + length * h0[1],
              p0[2] + length * h0[2])
        m = Marker()
        m.header.frame_id = "payload_rl_marker"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "payload_rl"
        m.id = 100
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.06
        m.color.r = 1.0; m.color.g = 0.85; m.color.b = 0.0; m.color.a = 0.9
        m.points = [
            Point(x=float(p0[0]), y=float(p0[1]), z=float(p0[2])),
            Point(x=float(p1[0]), y=float(p1[1]), z=float(p1[2])),
        ]
        self.pub_ref_line.publish(m)

    def _publish_marker_pose_viz(self, pose_R=None, pose_t=None):
        """3D 시각화 — 모두 marker frame 기준 (odom 불필요).

        Foxglove Display frame 을 'payload_rl_marker' 로 설정하면 통째로 보임.
        frame 정의 (pupil_apriltags): +x right, +y up, +z toward robot.

        이 함수에서 publish:
          - marker_pose:  마커 판 (원점)
          - heading_line: 로봇 현재 위치 + 방향 화살표
          - (ref_line 은 에피소드 시작시 별도 1회)
        """
        if pose_R is None or pose_t is None:
            return
        R = np.asarray(pose_R, dtype=np.float64)
        t = np.asarray(pose_t, dtype=np.float64).flatten()
        robot_pos_raw = (-R.T @ t).astype(float)
        robot_hdg_raw = (R.T @ np.array([0., 0., 1.])).astype(float)
        robot_hdg_raw /= (np.linalg.norm(robot_hdg_raw) + 1e-9)

        # ── 시각화 전용 EMA 스무딩 (학습에는 영향 없음) ──
        alpha = float(self._p("viz_ema_alpha"))
        if self._viz_robot_pos_ema is None:
            self._viz_robot_pos_ema = robot_pos_raw.copy()
            self._viz_robot_hdg_ema = robot_hdg_raw.copy()
        else:
            self._viz_robot_pos_ema = (alpha * robot_pos_raw +
                                        (1 - alpha) * self._viz_robot_pos_ema)
            self._viz_robot_hdg_ema = (alpha * robot_hdg_raw +
                                        (1 - alpha) * self._viz_robot_hdg_ema)
            # heading 정규화 유지
            n = np.linalg.norm(self._viz_robot_hdg_ema) + 1e-9
            self._viz_robot_hdg_ema = self._viz_robot_hdg_ema / n
        robot_pos = self._viz_robot_pos_ema
        robot_hdg = self._viz_robot_hdg_ema

        stamp = self.get_clock().now().to_msg()
        frame = "payload_rl_marker"
        # 검출 갭 동안 flicker 방지: 2초 lifetime (2초 안에 재검출 없으면 사라짐)
        life = DurationMsg(sec=2, nanosec=0)

        # ── 1. 마커 판 (CUBE at origin) ──
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = stamp
        m.ns = "payload_rl"
        m.id = 101
        m.type = Marker.CUBE
        m.action = Marker.ADD
        m.lifetime = life
        m.scale.x = float(self._p("marker_size"))
        m.scale.y = float(self._p("marker_size"))
        m.scale.z = 0.02                                # 얇은 판 (z 쪽이 두께)
        m.color.r = 0.0; m.color.g = 1.0; m.color.b = 0.2; m.color.a = 0.8
        m.pose.orientation.w = 1.0                      # marker frame 원점
        self.pub_marker_pose.publish(m)

        # ── 2. 로봇 현재 위치 + 방향 (ARROW) ──
        h = Marker()
        h.header.frame_id = frame
        h.header.stamp = stamp
        h.ns = "payload_rl"
        h.id = 102
        h.type = Marker.ARROW
        h.action = Marker.ADD
        h.lifetime = life
        h.scale.x = 0.04    # shaft 두께
        h.scale.y = 0.08    # head 두께
        h.scale.z = 0.10    # head 길이
        h.color.r = 1.0; h.color.g = 0.3; h.color.b = 0.0; h.color.a = 0.9
        arrow_len = 0.8
        # 화살표: 로봇 위치 + heading 방향 (robot_hdg = R^T @ [0,0,1] = 로봇→마커 방향)
        h.points = [
            Point(x=float(robot_pos[0]),
                  y=float(robot_pos[1]),
                  z=float(robot_pos[2])),
            Point(x=float(robot_pos[0] + arrow_len * robot_hdg[0]),
                  y=float(robot_pos[1] + arrow_len * robot_hdg[1]),
                  z=float(robot_pos[2] + arrow_len * robot_hdg[2])),
        ]
        self.pub_heading.publish(h)

        # ── 3. 카메라 위치 SPHERE (명확한 점) ──
        s = Marker()
        s.header.frame_id = frame
        s.header.stamp = stamp
        s.ns = "payload_rl"
        s.id = 103
        s.type = Marker.SPHERE
        s.action = Marker.ADD
        s.lifetime = life
        s.scale.x = 0.15; s.scale.y = 0.15; s.scale.z = 0.15
        s.color.r = 1.0; s.color.g = 1.0; s.color.b = 0.0; s.color.a = 1.0
        s.pose.position.x = float(robot_pos[0])
        s.pose.position.y = float(robot_pos[1])
        s.pose.position.z = float(robot_pos[2])
        s.pose.orientation.w = 1.0
        self.pub_heading.publish(s)

    def _publish_marker_debug_image(self, img, src_header, results):
        """검출 결과를 이미지 위에 오버레이하여 compressed 로 publish.

        오버레이:
          - 4 코너 녹색 polyline
          - 중심 원 + ID/거리 텍스트
          - 3축 투영 (x=빨강, y=초록, z=파랑) — 마커 자세 시각 확인
        """
        try:
            vis = img.copy()
            cam = self._marker_camera_params   # [fx, fy, cx, cy]
            axis_len = float(self._p("marker_size")) * 0.5
            for r in results:
                corners = np.asarray(r.corners, dtype=np.int32)
                cv2.polylines(vis, [corners], isClosed=True,
                              color=(0, 255, 0), thickness=2)
                cx, cy = int(r.center[0]), int(r.center[1])
                dist = float(np.linalg.norm(r.pose_t))
                label = f"ID{r.tag_id} {dist:.2f}m"
                cv2.putText(vis, label, (cx - 60, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2, cv2.LINE_AA)
                cv2.circle(vis, (cx, cy), 4, (0, 255, 255), -1)

                # ── 3축 투영 (marker origin + x/y/z 방향 end point 를 camera 로 변환) ──
                if cam is not None:
                    fx, fy, ccx, ccy = cam
                    R = np.asarray(r.pose_R, dtype=np.float64)
                    t = np.asarray(r.pose_t, dtype=np.float64).flatten()
                    pts_marker = np.array([
                        [0, 0, 0],                  # origin
                        [axis_len, 0, 0],           # x
                        [0, axis_len, 0],           # y
                        [0, 0, axis_len],           # z
                    ], dtype=np.float64)
                    pts_cam = (R @ pts_marker.T).T + t     # (4,3) in camera frame
                    pix = []
                    for p in pts_cam:
                        if p[2] <= 0.01:
                            pix.append(None)
                        else:
                            pix.append((int(fx * p[0] / p[2] + ccx),
                                        int(fy * p[1] / p[2] + ccy)))
                    if pix[0] is not None:
                        if pix[1] is not None:
                            cv2.arrowedLine(vis, pix[0], pix[1],
                                            (0, 0, 255), 3, tipLength=0.2)  # x = 빨강 (BGR)
                        if pix[2] is not None:
                            cv2.arrowedLine(vis, pix[0], pix[2],
                                            (0, 255, 0), 3, tipLength=0.2)  # y = 초록
                        if pix[3] is not None:
                            cv2.arrowedLine(vis, pix[0], pix[3],
                                            (255, 0, 0), 3, tipLength=0.2)  # z = 파랑 (robot 방향)
            ok, buf = cv2.imencode(".jpg", vis,
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ok:
                return
            out = CompressedImage()
            out.header = src_header
            out.format = "jpeg"
            out.data = buf.tobytes()
            self.pub_marker_debug_image.publish(out)
        except Exception as e:
            self.get_logger().debug(f"marker debug image publish 실패: {e}")

    def _publish_dlat_arrow_viz(self, d_lat: float):
        """현재 d_lateral 을 화살표로 (로봇 현재 위치 기준)."""
        ox, oy = self.body_odom_snap.get()
        hdg = self.body_odom_snap.get_heading()
        if any(math.isnan(v) for v in (ox, oy, hdg)) or math.isnan(d_lat):
            return
        # d_lat 은 body 의 "기준선 법선 방향" 거리.
        # heading 의 수직 방향으로 화살표 끝점.
        hdg_rad = math.radians(hdg)
        perp_rad = hdg_rad + math.pi / 2.0
        end_x = ox + d_lat * math.cos(perp_rad)
        end_y = oy + d_lat * math.sin(perp_rad)
        m = Marker()
        m.header.frame_id = "odom"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "payload_rl"
        m.id = 102
        m.type = Marker.ARROW
        m.action = Marker.ADD
        m.scale.x = 0.04
        m.scale.y = 0.08
        m.scale.z = 0.08
        m.color.r = 1.0; m.color.g = 0.1; m.color.b = 0.1; m.color.a = 0.9
        m.points = [Point(x=ox, y=oy, z=0.25), Point(x=end_x, y=end_y, z=0.25)]
        self.pub_dlat_arrow.publish(m)

    def _publish_episode_trajectory_viz(self):
        """에피소드 중 실제 이동 궤적."""
        ox, oy = self.body_odom_snap.get()
        if math.isnan(ox) or math.isnan(oy):
            return
        if not hasattr(self, "_ep_traj_msg"):
            self._ep_traj_msg = Path()
            self._ep_traj_msg.header.frame_id = "odom"
        ps = PoseStamped()
        ps.header.frame_id = "odom"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = ox
        ps.pose.position.y = oy
        ps.pose.position.z = 0.0
        self._ep_traj_msg.header.stamp = ps.header.stamp
        self._ep_traj_msg.poses.append(ps)
        self.pub_ep_traj.publish(self._ep_traj_msg)

    def _publish_trajectory(self):
        """현재 위치를 trajectory path에 누적 publish."""
        use_utm = self.mdp.lateral_source == LATERAL_ODOM_UTM
        frame = "utm_local_frame" if use_utm else "world"
        if use_utm:
            ox, oy = self.utm_odom_snap.get()
        else:
            ox, oy = self.body_odom_snap.get()
        if math.isnan(ox) or math.isnan(oy):
            return
        ps = PoseStamped()
        ps.header.frame_id = frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = ox
        ps.pose.position.y = oy
        ps.pose.position.z = 0.0
        if not hasattr(self, "_traj_msg") or self._traj_msg.header.frame_id != frame:
            self._traj_msg = Path()
            self._traj_msg.header.frame_id = frame
        self._traj_msg.header.stamp = ps.header.stamp
        self._traj_msg.poses.append(ps)
        self.pub_trajectory.publish(self._traj_msg)

    # ═══════════════════════════════════════════
    # CSV / Stats
    # ═══════════════════════════════════════════

    def _log_event(self, event: str, detail: str = "",
                   delta_x: float = NAN, delta_y: float = NAN,
                   delta_mass: float = NAN, reward: float = NAN):
        now = time.time()
        r, p, y, gx, gy, gz = self.imu_snap.get_full()
        jp, jv = self.joint_snap.get()

        row = [
            datetime.now().isoformat(timespec="milliseconds"),
            event, f"{now - self._event_csv.start_time:.3f}",
            _fmt(r), _fmt(p), _fmt(y),
            _fmt(gx), _fmt(gy), _fmt(gz),
        ]
        # velocity — CSV 기록은 유지 (분석용), 단 state에는 안 들어감
        vx, vy, vz, wx, wy, wz = self.odom_snap.get_velocity()
        row.extend([_fmt(vx), _fmt(vy), _fmt(vz), _fmt(wx), _fmt(wy), _fmt(wz)])
        row.extend(_fmt(v) for v in jp)
        row.extend(_fmt(v) for v in jv)
        row.extend([_fmt(self._offset_x), _fmt(self._offset_y),
                     _fmt(self._payload_mass)])
        # action (3) + d_lateral_odom + reward
        d_odom = self.odom_lateral.compute(*self.body_odom_snap.get()) if self.odom_lateral._initialized else NAN
        row.extend([_fmt(delta_x), _fmt(delta_y), _fmt(delta_mass)])
        row.extend([_fmt(d_odom), _fmt(reward)])
        # odom
        ox, oy = self.odom_snap.get()
        gx5_hdg = self.odom_snap.get_heading()
        g1lat, g1lon = self.gnss1_snap.get()
        g2lat, g2lon = self.gnss2_snap.get()
        da_hdg = NAN
        if not (math.isnan(g1lat) or math.isnan(g2lat)):
            da_hdg = dual_antenna_heading_deg(g1lat, g1lon, g2lat, g2lon)
        row.extend([_fmt(ox, 6), _fmt(oy, 6), _fmt(gx5_hdg), _fmt(da_hdg)])
        bx, by = self.body_odom_snap.get()
        bvx, bvy, _, _, _, _ = self.body_odom_snap.get_velocity()
        row.extend([_fmt(bx, 6), _fmt(by, 6), _fmt(bvx), _fmt(bvy)])
        zx, zy = self.zed_odom_snap.get()
        zvx, zvy, _, _, _, _ = self.zed_odom_snap.get_velocity()
        row.extend([_fmt(zx, 6), _fmt(zy, 6), _fmt(zvx), _fmt(zvy)])
        g1ce, g1cn = self.gnss1_snap.get_cov()
        g1st = self.gnss1_snap.get_status()
        row.extend([_fmt(g1lat, 8), _fmt(g1lon, 8),
                     _fmt(g1ce, 6), _fmt(g1cn, 6), str(g1st), ""])
        g2ce, g2cn = self.gnss2_snap.get_cov()
        g2st = self.gnss2_snap.get_status()
        row.extend([_fmt(g2lat, 8), _fmt(g2lon, 8),
                     _fmt(g2ce, 6), _fmt(g2cn, 6), str(g2st), ""])
        row.append(detail)
        self._event_csv.write_row(row)

    def _write_stats(self, reason, ep_reward, d_mean, d_max):
        with open(self._stats_path, "a") as f:
            f.write(f"{self._total_episodes},{self._total_steps},"
                    f"{self._episode_step},{ep_reward:.4f},{d_mean:.4f},"
                    f"{d_max:.4f},{self._last_critic_loss:.4f},"
                    f"{self._last_actor_loss:.4f},{self.agent.alpha.item():.4f},"
                    f"{len(self.buffer)},{self._offset_x:.4f},"
                    f"{self._offset_y:.4f},{self._payload_mass:.1f},{reason}\n")

    # ═══════════════════════════════════════════
    # Rosbag
    # ═══════════════════════════════════════════

    def _start_rosbag(self):
        _date = self._ts.split("_")[0]
        _base = os.path.expanduser(
            f"{self._p('results_dir')}/{_date}/rosbag")
        os.makedirs(_base, exist_ok=True)
        bag_dir = f"{_base}/sac_bag_{self._ts}"
        topics = [
            "/mcu/state/imu", "/gx5/nav/odom", "/gx5/gnss1/fix", "/gx5/gnss2/fix",
            "/odom", "/zed/zed_node/odom", "/mcu/state/jointURDF",
            "/mcu/command/manual_twist", "/payload_rl/d_lateral",
        ]
        cmd = ["ros2", "bag", "record", "-o", bag_dir] + topics
        try:
            self._bag_proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                preexec_fn=os.setsid)
        except Exception as e:
            self.get_logger().warn(f"rosbag failed: {e}")

    def _stop_rosbag(self):
        if self._bag_proc:
            try:
                os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGINT)
                self._bag_proc.wait(timeout=5.0)
            except Exception:
                try: self._bag_proc.kill()
                except Exception: pass
            self._bag_proc = None

    # ═══════════════════════════════════════════
    # User Commands
    # ═══════════════════════════════════════════

    def on_toggle_auto(self):
        self._auto_continue = not self._auto_continue
        print(f"  auto_continue: {'ON' if self._auto_continue else 'OFF'}")

    def on_stop(self):
        """[s] 키: 현재 진행 중 즉시 중단 → IDLE. 노드 유지 ([q] 는 저장+종료)."""
        # Stationary 모드 분기
        if self._mode == "stationary" and self._stationary is not None:
            self._stationary.abort()
            return

        if self._fsm == ST_EPISODE:
            self._finish_episode("user_stop")
        elif self._fsm == ST_ROTATING:
            self._stop_twist()
            self._last_end_reason = "user_stop"
            self._fsm = ST_IDLE
        elif self._fsm in (ST_EP_INIT, ST_EP_READY):
            # 기준선 수집 / 대기 중 중단
            self.marker_tracker.stop_collecting()
            self._stop_twist()
            self._last_end_reason = "user_stop"
            self._fsm = ST_IDLE
            print(f"\n>>> Episode #{self._total_episodes} CANCELLED (기준선 전 중단)")
        self._print_menu()

    def on_forward_key(self):
        """[f] 키/Enter:
        - walking 모드: IDLE → 에피소드 시작, EP_READY → 전진 시작
        - stationary 모드: IDLE → 세션, WAIT_RETURN → 다음 trial, EMERGENCY → 해제
        """
        # Stationary 모드 분기
        if self._mode == "stationary" and self._stationary is not None:
            from payload_rl.stationary_fsm import (
                SS_IDLE, SS_WAIT_RETURN, SS_DONE, SS_EMERGENCY)
            s = self._stationary.state
            if s in (SS_IDLE, SS_DONE):
                self._stationary.start_session(int(self._p("ss_n_trials")))
            elif s == SS_WAIT_RETURN:
                self._stationary.on_service_call()
            elif s == SS_EMERGENCY:
                self._stationary.clear_emergency()
            else:
                self.get_logger().info(f"[f] stationary state={s} — 무시")
            return

        if self._fsm in (ST_IDLE, ST_EMERGENCY):
            self.start_episode()
        elif self._fsm == ST_EP_READY:
            self._begin_forward()
        elif self._fsm == ST_EP_INIT:
            self.get_logger().info("EP_INIT 중 — 기준선 수집이 끝난 뒤 다시 눌러 전진")
        else:
            self.get_logger().warn(f"[f] ignored in state {self._fsm}")

    def shutdown(self):
        """안전 종료: 저장 후 정리."""
        if self._fsm == ST_EPISODE:
            self._finish_episode("quit")
        self._stop_twist()
        self.pub_action.publish(UInt32(data=1))  # stand
        self._walking_active = False

        self._save_checkpoint()
        self._stop_rosbag()
        self._event_csv.close()

        self.get_logger().info(
            f"Shutdown. ep={self._total_episodes} steps={self._total_steps} "
            f"buf={len(self.buffer)}")

    # ═══════════════════════════════════════════
    # Terminal Output
    # ═══════════════════════════════════════════

    def _publish_marker_state(self):
        """마커 라이브 상태 JSON 발행 (~2Hz) — 별도 터미널 모니터링용.

        rich_display 와 무관하게 항상 발행. 구독:
          ros2 run payload_rl marker_monitor --ros-args \\
              -p state_topic:=/payload_rl/marker_state
        스키마는 marker_accuracy_eval 의 /marker_accuracy/state 와 호환
        (marker_monitor.render 가 그대로 렌더링).
        """
        now = time.time()
        if now - getattr(self, "_last_marker_state_pub_t", 0.0) < 0.5:
            return
        self._last_marker_state_pub_t = now

        status = self.marker_tracker.get_live_status()
        pos = status["pos_marker"]
        if self._stationary is not None:
            ui_state = self._stationary._state
            total = int(getattr(self._stationary, "_session_trials", 0) or 0)
            trial = int(self._stationary._trial_idx)
            ui_label = f"trial {trial}/{total}"
        else:
            ui_state = self._fsm
            ui_label = f"ep {self._total_episodes}"
        state = {
            "ui_state": ui_state,
            "ui_label": ui_label,
            "detected": bool(status["detected"]),
            "age": status["age_sec"],
            "last_y": pos[0],          # 마커 frame lateral (배치 시 |y|<0.3 권장)
            "last_z": -pos[2],         # 마커 정면 거리 (+가 마커 앞)
            "last_yaw": status["yaw_marker_deg"],  # 정면 0°, |yaw|<3° 권장
        }
        # 배치/복귀 대기 중에만 목표 위치 안내 (stationary: 정면 4m)
        if self._stationary is not None and ui_state in (
                "SS_IDLE", "SS_WAIT_RETURN", "SS_DONE"):
            state.update(
                target_d=float(self._p("ss_placement_target_dist_m")),
                target_y=0.0,
                target_idx=trial,
                target_total=total,
                done_count=int(self._total_episodes),
                remaining=max(total - trial, 0),
            )
        try:
            self.pub_marker_state.publish(String(data=json.dumps(state)))
        except Exception:
            pass

    def _update_live_ui(self):
        """실시간 마커 상태 + 에피소드 상태 터미널 출력 (전 상태 공통).
        IDLE 에서는 전체 패널, 그 외 상태에서는 짧은 1-line 갱신 (step 로그 방해 금지).
        """
        if not bool(self._p("rich_display")) or not _HAS_RICH:
            return
        hz = float(self._p("live_marker_log_hz"))
        if hz <= 0:
            return
        now = time.time()
        if not hasattr(self, "_last_live_ui_t"):
            self._last_live_ui_t = 0.0
            self._rich_console = _RichConsole()
        if now - self._last_live_ui_t < 1.0 / hz:
            return
        self._last_live_ui_t = now

        try:
            if self._fsm == ST_IDLE:
                self._render_idle_panel()
            elif self._fsm == ST_EP_INIT:
                self._render_ep_init_line()
            elif self._fsm == ST_EP_READY:
                self._render_ep_ready_line()
            # ST_EPISODE 은 step 로그가 이미 있으므로 별도 표기 생략
        except Exception:
            pass

    def _render_idle_panel(self):
        """IDLE 상태 실시간 패널 — 전체 화면 덮어쓰기."""
        status = self.marker_tracker.get_live_status()
        detected = status["detected"]

        # Table 구성
        tbl = _RichTable.grid(padding=(0, 1))
        tbl.add_column(style="cyan", no_wrap=True, width=22)
        tbl.add_column()

        # 요약 헤더
        warmup_done = min(self._total_steps, int(self._p("warmup_steps")))
        warmup_total = int(self._p("warmup_steps"))
        warmup_s = f"{warmup_done}/{warmup_total}" if warmup_total > 0 else "OFF"

        tbl.add_row("경과 에피소드", f"[bold]{self._total_episodes}[/]")
        tbl.add_row("총 step",       f"[bold]{self._total_steps}[/]  (warmup {warmup_s})")
        tbl.add_row("Buffer",       f"{len(self.buffer)} transitions")
        tbl.add_row("마지막 종료",    f"[yellow]{self._last_end_reason}[/]")
        tbl.add_row("offset (x,y)",  f"({self._offset_x:+.3f}, {self._offset_y:+.3f}) m")
        tbl.add_row("payload_mass",  f"{self._payload_mass:.2f} kg")
        tbl.add_section()

        # 마커 상태
        if detected:
            dist = status["distance_m"]
            pos = status["pos_marker"]
            yaw = status["yaw_marker_deg"]
            # 권장 범위 체크
            dist_ok = 5.5 < dist < 8.0
            lat_ok = abs(pos[0]) < 0.3
            yaw_ok = abs(yaw) < 3.0 if not math.isnan(yaw) else False
            d_mark = "[green]✓[/]" if dist_ok else "[yellow]⚠[/]"
            l_mark = "[green]✓[/]" if lat_ok else "[yellow]⚠[/]"
            y_mark = "[green]✓[/]" if yaw_ok else "[yellow]⚠[/]"
            tbl.add_row("마커 검출", "[green]● 정상[/]")
            tbl.add_row("거리",       f"{dist:.2f} m  {d_mark}  (권장 6–8m)")
            tbl.add_row("lateral (x)", f"{pos[0]:+.3f} m  {l_mark}  (권장 |x|<0.3m)")
            # forward: 로봇이 마커 앞에 있을 때 pos[2] 가 음수(-) 로 나오는 raw 값 → 표시는 양수
            tbl.add_row("forward",     f"{-pos[2]:+.2f} m  (마커 정면 거리)")
            yaw_s = f"{yaw:+.1f}°" if not math.isnan(yaw) else "na"
            tbl.add_row("yaw (marker)", f"{yaw_s}  {y_mark}  (권장 |yaw|<3°)")
            # 종합
            all_ok = dist_ok and lat_ok and yaw_ok
            tbl.add_section()
            if all_ok:
                tbl.add_row("상태", "[bold green]▶ 시작 준비 완료[/]")
            else:
                hints = []
                if not dist_ok:
                    hints.append("거리 조정" if dist > 8 else "앞으로 더")
                if not lat_ok:
                    hints.append("중앙 정렬")
                if not yaw_ok:
                    hints.append("정면 정렬")
                tbl.add_row("배치 가이드", "[yellow]" + " / ".join(hints) + "[/]")
        else:
            age = status["age_sec"]
            age_s = f"{age:.1f}s" if age < 1e6 else "never"
            tbl.add_row("마커 검출",
                        f"[red]● 미탐지[/] (마지막 감지: {age_s})")
            tbl.add_row("", "[dim]로봇을 마커 쪽으로 돌려 카메라 시야에 두세요[/]")

        tbl.add_section()
        tbl.add_row("시작 방법",
                    "[bold]ros2 service call /payload_rl/start_episode std_srvs/srv/Trigger[/]")
        tbl.add_row("",  "또는 터미널 [bold]f/Enter[/] 키")

        panel = _RichPanel(
            tbl, title="[bold]PAYLOAD_RL — IDLE[/] (다음 에피소드 대기)",
            border_style="cyan")

        # ANSI clear screen + cursor home + render
        sys.stdout.write("\033[2J\033[H")
        self._rich_console.print(panel)
        sys.stdout.flush()

    def _render_ep_ready_line(self):
        """EP_READY 상태 풀 패널 — IDLE 과 동일 레이아웃 + 전진 안내."""
        status = self.marker_tracker.get_live_status()
        tbl = _RichTable.grid(padding=(0, 1))
        tbl.add_column(style="cyan", no_wrap=True, width=22)
        tbl.add_column()

        warmup_done = min(self._total_steps, int(self._p("warmup_steps")))
        warmup_total = int(self._p("warmup_steps"))
        warmup_s = f"{warmup_done}/{warmup_total}" if warmup_total > 0 else "OFF"

        tbl.add_row("경과 에피소드", f"[bold]{self._total_episodes}[/]")
        tbl.add_row("총 step",       f"[bold]{self._total_steps}[/]  (warmup {warmup_s})")
        tbl.add_row("Buffer",       f"{len(self.buffer)} transitions")
        tbl.add_row("offset (x,y)",  f"({self._offset_x:+.3f}, {self._offset_y:+.3f}) m")
        tbl.add_row("payload_mass",  f"{self._payload_mass:.2f} kg")
        tbl.add_section()

        tbl.add_row("기준선", "[bold green]● 확정[/]")
        p0, _ = self.marker_tracker.get_reference()
        if p0 is not None:
            tbl.add_row("p0 (marker)",
                        f"({p0[0]:+.3f}, {p0[1]:+.3f}, {p0[2]:+.3f}) m")

        if status["detected"]:
            dist = status["distance_m"]
            pos = status["pos_marker"]
            tbl.add_row("마커", "[green]● 실시간 검출[/]")
            tbl.add_row("거리",      f"{dist:.2f} m")
            tbl.add_row("lateral",   f"{pos[0]:+.3f} m")
        else:
            age = status["age_sec"]
            age_s = f"{age:.1f}s" if age < 1e6 else "never"
            tbl.add_row("마커", f"[red]● 미탐지[/] ({age_s})")

        tbl.add_section()
        tbl.add_row("[bold yellow]전진 시작[/]",
                    "[bold]ros2 service call /payload_rl/start_episode[/] "
                    "또는 [bold]f/Enter[/]")

        panel = _RichPanel(
            tbl, title=f"[bold]PAYLOAD_RL — EP_READY[/]  ep#{self._total_episodes} 전진 대기",
            border_style="yellow")

        sys.stdout.write("\033[2J\033[H")
        self._rich_console.print(panel)
        sys.stdout.flush()

    def _render_ep_init_line(self):
        """EP_INIT 상태 한 줄 업데이트."""
        if not hasattr(self, "_ep_init_started_at"):
            return
        duration = float(self._p("marker_init_standstill_sec"))
        elapsed = time.time() - self._ep_init_started_at
        remaining = max(0.0, duration - elapsed)
        n_collected = self.marker_tracker.get_reference_init_frames()
        min_f = int(self._p("marker_init_min_frames"))
        status = self.marker_tracker.get_live_status()
        det = "[green]OK[/]" if status["detected"] else "[red]LOST[/]"
        txt = (f"  [cyan]EP_INIT[/] ep#{self._total_episodes}  "
               f"standstill {elapsed:.1f}/{duration:.1f}s  "
               f"frames {n_collected}/{min_f}  marker {det}"
               f"  남은 {remaining:.1f}s")
        # 같은 줄 덮어쓰기
        sys.stdout.write("\r\033[K")
        self._rich_console.print(txt, end="")
        sys.stdout.flush()

    def _print_params(self):
        W = 60
        print(f"\n{'=' * W}")
        print(f"  SAC Calibrator — Configuration")
        print(f"{'=' * W}")
        params = [
            ("MDP",         ""),
            ("  obs_dim",             f"{OBS_DIM}"),
            ("  history_k",           f"{self._history_k}"),
            ("  state_dim (policy)",  f"{self.mdp.state_dim}  ({self._history_k} x {OBS_DIM+ACTION_DIM})"),
            ("  step_interval",       f"{self.mdp.step_interval_sec}s"),
            ("  max_steps",           f"{self.mdp.max_steps}  ({self.mdp.max_steps * self.mdp.step_interval_sec:.0f}s/ep)"),
            ("  reward",              f"-{self.mdp.alpha}*d_lat^2 - {self.mdp.beta}*|a|"),
            ("  lateral_source",      f"{self.mdp.lateral_source}"),
            ("SAC",         ""),
            ("  hidden_dim",          f"{self._p('hidden_dim')}"),
            ("  lr",                  f"{self._p('lr')}"),
            ("  gamma / tau",         f"{self.mdp.gamma} / {self._p('tau')}"),
            ("  batch_size",          f"{self._p('batch_size')}"),
            ("  warmup_steps",        f"{self._p('warmup_steps')}"),
            ("  warmup_episodes",     f"{self._p('warmup_episodes')}  (0=step기반)"),
            ("  updates_per_step",    f"{self._p('updates_per_step')}"),
            ("Training",    ""),
            ("  resume",              f"{self._p('resume')}"),
            ("  eval_mode",           f"{self._p('eval_mode')}"),
            ("  auto_continue",       f"{self._auto_continue}"),
            ("  reset_offset/ep",     f"{self._p('reset_offset_each_episode')}"),
            ("  randomize_init",      f"{self._p('randomize_init_offset')}"),
            ("Marker",      ""),
            ("  enabled",             f"{self._marker_use}"),
            ("  topic",               f"{self._p('marker_topic')}"),
            ("  size",                f"{self._p('marker_size')} m"),
            ("  detect_hz",           f"{self._p('marker_detect_hz')} Hz"),
            ("  init_standstill",     f"{self._p('marker_init_standstill_sec')} s"),
            ("  success_distance",    f"{self._p('marker_success_distance_m')} m"),
            ("Safety",      ""),
            ("  max_roll/pitch",      f"{self._p('max_roll_deg')}/{self._p('max_pitch_deg')} deg"),
            ("  obstacle_dist",       f"{self._p('min_obstacle_dist_m')}m (clear: {self._p('obstacle_clear_dist_m')}m)"),
            ("  depth_roi",           f"{float(self._p('depth_roi_width'))*100:.0f}% x {float(self._p('depth_roi_height'))*100:.0f}%"),
            ("State",       ""),
            ("  episodes",            f"{self._total_episodes}"),
            ("  buffer",              f"{len(self.buffer)}"),
            ("  device",              f"{self.agent.device}"),
        ]
        for name, val in params:
            if val == "":
                print(f"  [{name}]")
            else:
                print(f"    {name:.<30s} {val}")
        print(f"{'=' * W}")

    def _print_menu(self):
        auto_s = "ON" if self._auto_continue else "OFF"
        state_s = self._fsm
        if self._fsm == ST_EMERGENCY:
            state_s = "EMERGENCY (manual restart 필요)"
        print(f"\n{'─' * 50}")
        print(f"  [{state_s}]  ep={self._total_episodes}  buf={len(self.buffer)}  "
              f"auto={auto_s}")
        print(f"  offset=({self._offset_x:+.3f}, {self._offset_y:+.3f}) "
              f"mass={self._payload_mass:.1f}kg")
        print(f"{'─' * 50}")
        print(f"  [f/Enter] 에피소드 시작   [p] auto 토글")
        print(f"  [s] 정지                  [q] 저장+종료")
        print(f"{'─' * 50}")

    def _print_episode_summary(self, elapsed, reason, ep_reward, d_mean, d_max):
        print(f"\n{'━' * 50}")
        print(f"  Episode #{self._total_episodes}  ({reason}, "
              f"{self._episode_step} steps, {elapsed:.1f}s)")
        print(f"{'━' * 50}")
        print(f"  reward total : {ep_reward:+.3f}")
        print(f"  d_lateral    : mean={d_mean:.4f}  max={d_max:.4f} m")
        print(f"  offset final : ({self._offset_x:+.4f}, {self._offset_y:+.4f})")
        print(f"  SAC          : critic={self._last_critic_loss:.4f}  "
              f"actor={self._last_actor_loss:.4f}  "
              f"alpha={self.agent.alpha.item():.4f}")
        print(f"  buffer       : {len(self.buffer)} transitions")
        print(f"{'━' * 50}")


# ═══════════════════════════════════════════════
# Key Listener
# ═══════════════════════════════════════════════

def _key_listener(node: SACCalibratorNode, stop_event: threading.Event):
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while not stop_event.is_set():
            ch = sys.stdin.read(1)
            if ch in ("f", "F", "\n", "\r"):
                node.on_forward_key()
            elif ch in ("p", "P"):
                node.on_toggle_auto()
            elif ch in ("s", "S"):
                node.on_stop()
            elif ch in ("q", "Q"):
                node.shutdown()
                stop_event.set()
                break
    except Exception:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main(args=None):
    rclpy.init(args=args)
    node = SACCalibratorNode()

    # MultiThreadedExecutor — IMU/marker/set_param 이 timer 콜백과 병렬 실행 가능
    # (ReentrantCallbackGroup 에 붙은 콜백만 실제로 병렬. default group 은 serial)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)

    stop = threading.Event()
    key_t = threading.Thread(target=_key_listener, args=(node, stop), daemon=True)
    key_t.start()

    try:
        while rclpy.ok() and not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\n  Ctrl+C — saving checkpoint...")
        node.shutdown()
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sys.stdout.write("\033[?25h")
        print("\nSAC Calibrator ended.")


if __name__ == "__main__":
    main()
