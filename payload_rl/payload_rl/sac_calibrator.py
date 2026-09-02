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
import shutil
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
from std_msgs.msg import UInt32, Float32, Float64MultiArray, String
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
from payload_rl.agent import SACAgent, BCPolicyWrapper, checkpoint_arch
from payload_rl.collection_integrity import (
    ActionSchedule, CensorLedger, OUTCOME_RETAINED, check_commanded_action,
    validate_seed,
)
from payload_rl.process_lifecycle import (
    install_graceful_shutdown_handlers, restore_signal_handlers,
)
from payload_rl.session_contract import build_session_contract
from payload_rl.lidar_wall_guard import snapshot_from_state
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


# ── 탐색 상자 상한 (2026-08-21, 단위 오입력 fail-closed) ────────────────────
# 과거 최대 사용값이 0.15 m 였다. 그보다 큰 값은 단위 착오로 본다 (0.06 → 0.6).
SS_DELTA_XY_MAX = 0.15      # m
SS_DELTA_MASS_MAX = 5.0     # kg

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
            dx, dy, dm = self._resolve_delta_ranges()
            self.mdp = make_stationary_mdp(
                delta_xy_range=float(self._p("ss_delta_xy_range")),
                delta_x_range=dx, delta_y_range=dy,
                delta_mass_range=dm,
                alpha=float(self._p("reward_alpha")),
                beta=float(self._p("reward_beta")),
                soft_d_lateral_m=float(self._p("soft_d_lateral_m")),
                boundary_coeff=float(self._p("reward_boundary")),
            )
            self._history_k = 1
            state_dim = STATIONARY_STATE_DIM
            self.get_logger().info(
                f"[MODE] stationary (bandit): state_dim={state_dim}, "
                f"Δx=±{dx}m, Δy=±{dy}m, Δmass=±{dm}kg, "
                f"D={self._p('ss_forward_distance_m')}m, "
                f"N_trials={self._p('ss_n_trials')}")
            if dx != dy:
                self.get_logger().info(
                    f"[MODE] 축별 비대칭 탐색 상자: x ±{dx} / y ±{dy} "
                    f"(ss_delta_x_range / ss_delta_y_range)")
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
        # action range를 MDP에서 그대로 받아 actor tanh 출력 scale 을 맞춘다.
        # 안 넘기면 default ±0.03/±0.5 가 쓰여 mdp range (stationary ±0.15/±2.0)
        # 와 어긋나고 critic/actor action space 가 mismatch 난다.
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
        # transition idx 별 val 멤버십 (seed=42, ~20%). buffer capacity 만큼
        # 한 번 정해두면 buffer 가 늘어나도 멤버십이 안 바뀐다. val_critic_mse 평가와
        # _do_sac_updates 의 train batch sampling 이 같은 mask 를 써 data leakage 를 막는다.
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
        # IMU 는 fall 감지용이라 다른 콜백이 블로킹돼도 독립적으로 돌아야 한다
        # → ReentrantCallbackGroup (다른 thread 에서 동시 실행).
        # set_param service client 도 async future 를 다른 thread 에서 완료시켜야 하므로
        # ReentrantCallbackGroup. 그 외 (timer·service server·느린 subscription) 는
        # MutuallyExclusive (default) 로 FSM race 를 막는다.
        self._sensor_cb_group = ReentrantCallbackGroup()
        self._svc_cb_group = ReentrantCallbackGroup()
        self._default_cb_group = MutuallyExclusiveCallbackGroup()
        # marker image 는 전용 MutuallyExclusive 그룹이다 — Reentrant 면 안 된다.
        # pupil_apriltags 의 Detector 는 thread-safe 가 아니라서 여러 thread 가 하나뿐인
        # C detector 에 동시 진입하면 힙이 깨지고 프로세스가 SIGSEGV 로 죽는다.
        # (2026-08-04 재현: 3개 thread 가 동시에 bindings.py:477 detect 안에 있었다.
        #  06-12 trial 43 SIGABRT 도 같은 원인으로 보인다. nthreads=1 은 AprilTag *내부*
        #  스레드만 막을 뿐 콜백 병렬성은 그대로다.)
        # IMU 와는 별도 그룹이라 마커 검출이 느려도 fall 감지는 계속 돈다.
        self._marker_cb_group = MutuallyExclusiveCallbackGroup()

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
        # subprocess 기반 _set_param 이 timer 를 블로킹해 marker detection 갱신이 늦어진다.
        # 그래서 stationary 모드는 age 허용치를 크게 둔다 (set_param 3회 후에도 유효)
        _marker_age = 8.0 if self._mode == "stationary" else 1.0
        self.marker_tracker = MarkerReferenceLineTracker(
            detection_max_age_sec=_marker_age)
        self._marker_detector = None
        self._marker_camera_params = None
        self._marker_last_detect_t = 0.0
        self._marker_consec_lost = 0
        # detector 동시 진입 방지 (SIGSEGV). 자세한 근거는 _marker_img_cb 주석.
        self._marker_detect_lock = threading.Lock()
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
                nthreads = int(self._p("marker_nthreads"))
                self._marker_detector = _AprilTagDetector(
                    families=str(self._p("marker_family")),
                    nthreads=nthreads, quad_decimate=qdecimate, quad_sigma=qsigma,
                    decode_sharpening=sharp, refine_edges=True)
                self.get_logger().info(
                    f"AprilTag detector initialized (family={self._p('marker_family')}, "
                    f"profile={profile}, quad_sigma={qsigma}, "
                    f"decode_sharpening={sharp}, quad_decimate={qdecimate}, "
                    f"nthreads={nthreads})")

        # ── 프레임 단위 raw 로깅 CSV 경로 ──
        self._marker_frames_csv = f"{self._log_dir}/marker_frames_{_ts}.csv"

        # ── Obstacle detection ──
        self._min_depth = float("inf")
        self._min_depth_narrow = float("inf")
        self._depth_lock = threading.Lock()

        # ═══════════════════════════════════════
        # Subscriptions
        # ═══════════════════════════════════════
        # IMU 는 fall 감지·safety 용 → ReentrantCallbackGroup 으로 블로킹 회피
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

        # Marker image 구독 (marker mode 일 때만).
        # 전용 MutuallyExclusive 그룹 — detector 가 thread-safe 가 아니다 (위 주석 참조).
        # QoS depth=1 + BEST_EFFORT 라 검출이 밀리면 오래된 프레임은 미들웨어가 버린다.
        if self._marker_use:
            marker_topic = str(self._p("marker_topic"))
            img_qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST, depth=1)
            self.create_subscription(
                Image, marker_topic, self._marker_img_cb, img_qos,
                callback_group=self._marker_cb_group)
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

        # ── 라이다 방 좌표 (tools/lidar_room_node.py) ──
        # 일반 모드에서는 병행 계측이고, ss_forward_distance_source=lidar_wall 에서는
        # 출발·정지·안전중단의 권위 센서다. Stationary FSM에는 standstill/정착을 위한
        # blocking sleep이 있으므로 default callback group에 두면 그동안 수신이 멎어
        # 출발 순간 lidar_stale이 된다. IMU와 같은 reentrant sensor group에 둔다.
        self._lidar_last = None      # (수신 시각, [t, valid, x, y, yaw, d_lat, ...])
        self.create_subscription(
            Float64MultiArray, "/lidar_room/state", self._cb_lidar_state, 10,
            callback_group=self._sensor_cb_group)

        # ── 실측 하중(저울) 입력 — 운영자가 매 trial 전 새 터미널에서 넣는다 ──
        # (`ros2 run payload_rl set_true_mass <kg>`). **로그/평가 전용이고 obs 에는
        # 넣지 않는다** — 배포 시 저울이 없다는 가정과 일관성을 지키기 위해서다.
        # 그래야 "실제 하중을 몰라도 되는 제어기" 라는 주장이 유지된다.
        self._true_mass_kg = float("nan")
        self._melon_load_ids = ()
        self._melon_load_id = ""
        self._melon_load_recv_monotonic = 0.0
        self.create_subscription(
            Float32, "/payload_rl/true_mass_kg", self._true_mass_cb, 10)
        self.create_subscription(
            String, "/payload_rl/melon_load", self._melon_load_cb, 10)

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
        # stationary 전용: 현재 trial 만 버리기 / 스케줄을 처음부터 새로 시작
        self.srv_discard = self.create_service(
            Trigger, "/payload_rl/discard_trial", self._discard_trial_service_cb)
        self.srv_new_session = self.create_service(
            Trigger, "/payload_rl/new_session", self._new_session_service_cb)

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

        # ── Trial UID ──
        # 프로세스 내에서 절대 리셋되지 않는 trial 번호. stats / marker_frames /
        # step_transitions 세 로그를 조인하는 키다. stationary 의 _trial_idx 는
        # 세션 재시작 시 0 으로 돌아가므로(3-way C 세션에서 ep_id 가 [1,2,3,4,8,2,5,6] 로
        # 겹친 원인) 조인 키로 쓸 수 없다.
        self._trial_uid = 0

        # ── R120 행동 표·검열 원장 (배선 2026-08-25, 사전등록 §7 T10~T12) ──
        self._action_schedule = None      # 미리 생성한 불변 행동 표 (전량 무작위 세션에서만)
        self._action_draw_index = 0       # 표 소비 위치. **폐기도 소비한다**
        self._censor_ledger = None        # 시행별 검열 원장 (durable JSONL)
        self._attempt_open = False        # 행동을 뽑은 순간 True. 기록되면 False
        self._collection_fatal = ""       # 원장 기록 실패 = 정합성 실패 (fail-closed)

        # ── Stats CSV ──
        # 새 컬럼은 뒤에 붙인다 (기존 분석 스크립트가 DictReader 로 읽어도 안 깨지게)
        self._stats_path = f"{self._stats_dir}/training_stats_{_ts}.csv"
        with open(self._stats_path, "w") as f:
            f.write("episode,total_steps,ep_steps,ep_reward,d_lat_mean,"
                    "d_lat_max,critic_loss,actor_loss,alpha,buffer_size,"
                    "offset_x,offset_y,mass,reason,"
                    "trial_uid,condition,block_idx,warmup,roll_deg,pitch_deg,"
                    "ref_refreshed,ref_n_frames,"
                    # d_lat_max 는 정지 모드에서 RMS 다(과거 호환). 새 이름을 쓸 것:
                    #   d_lat_rms = 같은 값, d_lat_max_abs = 진짜 최댓값
                    "d_lat_rms,d_lat_max_abs,d_lat_bias,d_lat_resid_sd,"
                    "drift_cm_per_m,d_lat_end,span_m,"
                    # 지표 출처와 절단 여부. 출처가 없으면 정상 4m 측정과 조기종료
                    # 측정을 사후에 구별할 수 없다 (2026-08-31).
                    "fwd_metrics_source,fwd_truncated,"
                    # 라이다 병행 계측 (trial 종료 시점의 마지막 표본. 시계열은
                    # lidar_room CSV 를 t_ros 로 조인) — 노드 미기동이면 NaN
                    "lidar_t,lidar_valid,lidar_x,lidar_y,lidar_yaw,"
                    "lidar_dlat,lidar_age,"
                    # 저울 실측 하중 (운영자 입력, 미입력이면 nan)
                    "true_mass_kg,melon_sequence,melon_pass,melon_load_segment,"
                    "melon_load_id,melon_ids,melon_ack_mass_kg,"
                    # LiDAR 제어 명령 위치와 정착 후 최종 측정은 분리한다.
                    "lidar_stop_command_x,lidar_final_x,lidar_final_dlat,"
                    "lidar_heading_error_deg,lidar_start_x,lidar_start_dlat,"
                    "lidar_start_yaw_deg,lidar_forward_start_t,lidar_final_t,"
                    # 탐색 C 단일 이벤트 권위와의 identity 결속 (F5, 2026-09-02).
                    # run_id = 실험 단위 안정 식별자, segment_id = 기록한 프로세스,
                    # cell_id = 동결 스케줄 위치(sched_pos). legacy 세션은 빈값/-1.
                    "run_id,segment_id,cell_id\n")

        # ── Rosbag ──
        self._bag_proc = None
        if self._p("enable_rosbag"):
            self._start_rosbag()

        # ── Stationary session (mode=stationary 일 때만 attach) ──
        self._stationary: Optional["StationarySession"] = None
        if self._mode == "stationary":
            from payload_rl.stationary_fsm import StationarySession
            # 표집 provenance 를 **load_session_state 보다 먼저** 세운다. 순서가 뒤바뀌면
            # 저장된 표 provenance 가 빈 dict 와 비교돼 draw 위치가 항상 거부된다
            # (Codex `20260825_172600` 결함 4).
            prov_err = self.ensure_collection_provenance()
            if prov_err:
                self.get_logger().warn(f"수집 provenance 준비 보류 — {prov_err}")
            self._stationary = StationarySession(self)
            # 끝나지 않은 세션이 있으면 스케줄 위치를 복원한다 (노드가 죽었다 살아난 경우).
            # 복원해도 자동 진행은 하지 않는다 — [f] 를 누르면 재개된다.
            self._stationary.load_session_state()
            self.get_logger().info(
                "[MODE] Stationary session attached. "
                "/payload_rl/start_session 서비스 호출로 세션 시작.")

        # ── Main tick ──
        self.create_timer(0.1, self._tick)

        # ── 마커 검출 정지 감시 ──
        # 2026-08-14: LiDAR 제동 경로로 trial 을 마친 뒤 마커 콜백만 조용히 멎는다.
        # 노드는 멀쩡해 보이므로(파라미터 응답·FSM 정상) 조작자는 모니터의 "미검출"
        # 만 보고 원인을 알 수 없다. 여기서 잡아 **스스로 스택을 남긴다.**
        self._marker_stall_dumped = False
        if self._marker_use:
            self.create_timer(2.0, self._marker_stall_watchdog)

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
        # 로드할 checkpoint 의 sha256 pin (64-hex). 비어 있지 않으면 `_load_checkpoint` 가
        # 파일 sha 를 계산해 대조하고, 불일치는 eval 에서 치명이다. 동결 탐색 C 는 이 pin
        # 을 필수로 요구한다(초기 가중치 agent 로 A1 을 돌리는 경로 차단, Codex F1).
        D("eval_ckpt_sha256", "")
        # ── Stationary bandit 모드 (정지 보정, horizon=1) ──
        # "walking" (기본, 기존 보행 중 K-step SAC) | "stationary" (정지 one-shot SAC)
        D("mode", "walking")
        D("ss_n_trials", 20)                     # 세션당 trial 수
        D("ss_standstill_duration_sec", 4.0)     # 정지 obs 평균 + 마커 기준선 수집 시간
        D("ss_standstill_sample_hz", 4.0)        # standstill 중 obs 샘플링 주파수
        D("ss_post_action_settle_sec", 0.5)      # action 적용 후 전진 시작 전 대기 (param propagation)
        # 참외 수집처럼 정확히 valid transition N개가 필요한 경우에만 true.
        # failure는 stats에 남지만 replay/step buffer에는 쓰지 않는다.
        D("ss_buffer_success_only", False)
        # ── R120 표집 provenance (사전등록 §7 T12, 2026-08-25) ──────────────────
        # 기본값 -1 = 미지정. 전량 무작위 세션에서 미지정이면 세션을 거부한다.
        D("ss_action_seed", -1)
        D("ss_action_schedule_len", 180)     # = 최대 시도 횟수 (120 valid + 폐기 여유 60)
        D("ss_censor_ledger_path", "")
        # trial 시작 offset 적용 후 standstill 시작 전 대기. 보정값이 바뀌면 로봇 자세가 다시
        #   균형을 잡는 데 시간이 걸리는데, 그 전에 측정하면 이전 설정의 자세를 재게 된다
        #   (3-way 평가에서 각 세션 첫 trial 이 이 문제로 오염됐다).
        #   0 = 기존 동작. tools/measure_settle.py 로 실측한 값을 넣는다.
        D("ss_pre_standstill_settle_sec", 0.0)
        # ── RCB 평가: trial 마다 조건 전환 ──
        # 조건을 세션 단위가 아니라 trial 단위로 바꿔 시간 효과와 조건 효과를 분리한다.
        # ss_eval_schedule 이 비어 있고 ss_eval_condition 도 비어 있으면 조건 모드 off (기존 동작).
        D("ss_eval_schedule", "")                # "B,A,C,..." — 측정 성공한 trial 마다 한 칸 소비
        D("ss_eval_condition", "")               # "A"|"B"|"C" — schedule 이 비었을 때 쓰는 고정 조건
        D("ss_eval_offsets_a", [0.0, 0.0, 8.0])  # 조건 A [offset_x, offset_y, mass]
        # offset_y sweep 수준 목록. 스케줄에 "Y0,Y1,..." 라벨을 쓰면 이 인덱스를 참조한다.
        # 비어 있으면 sweep off (기존 A/B/C 동작 그대로). x·mass 는 조건 A 값을 쓴다.
        # 조건 B 용 GP 자료를 사전 고정 설계로 모으기 위한 것 — 정책을 호출하지 않는다.
        D("ss_eval_sweep_y", [])
        D("ss_eval_offsets_b", [0.0, -0.03, 9.0])   # 조건 B
        # 참외 A/P/O/C 평가. JSON은 오프라인에서 GP를 fit한 고정 산출물이며,
        # true mass는 O 분기에서만 읽고 SAC 관측에는 포함하지 않는다.
        D("ss_melon_model_path", "")
        D("ss_melon_baseline_kg", 9.0)
        D("ss_melon_schedule_path", "")
        D("ss_melon_mass_tolerance_kg", 0.001)
        D("ss_melon_heartbeat_max_age_sec", 2.0)
        # 조건 C 는 init_offset_x/y + payload_mass 에서 출발해 정책이 delta 를 얹는다.
        # 세션 앞 N trial = warm-up. 스케줄을 소비하지 않고 A→B→C 를 순환하며, warmup=1 로
        #   표시해 분석에서 제외한다. 목적 두 가지 — ⓐ 세션 초기 과도 상태를 데이터에서 빼고
        #   (06-12 C 세션에서 순서 추세 0.87cm/trial 관측) ⓑ 조건 전환·정착 대기·정책 호출·
        #   신규 CSV 컬럼이 실기에서 의도대로 도는지 버릴 trial 로 점검한다.
        D("ss_warmup_trials", 0)
        D("ss_forward_lin_x", 0.3)               # 전진 속도 (m/s)
        D("ss_forward_distance_m", 3.0)          # 전진 거리 백업 캡 (m). 5.0→4.0→3.0 으로 낮춤 (4m 출발 1.5m 도착 = 2.5m). 정상 정지는 ss_min_marker_dist_m=1.5 가 주도하고, odom 캡은 마커 lost 때만 발동
        D("ss_forward_distance_source", "marker") # marker | lidar_wall
        D("ss_lidar_expected_start_m", 4.0)
        D("ss_lidar_stop_distance_m", 1.5)
        # 공식 LiDAR 주행은 마커와 동일한 단일 속도/단일 임계/0.5초 endpoint 계약을 쓴다.
        # brake_v3는 2026-08-14 이전 세션을 재생·진단하기 위한 legacy profile이다.
        D("ss_lidar_control_profile", "marker_matched_v1")
        D("ss_lidar_start_tolerance_m", 0.5)
        D("ss_lidar_max_age_sec", 0.5)
        D("ss_lidar_invalid_grace_sec", 1.0)
        D("ss_lidar_stop_confirm_frames", 1)
        D("ss_lidar_max_step_m", 0.5)
        D("ss_lidar_dlat_limit_m", 0.5)
        D("ss_lidar_dlat_confirm_frames", 3)
        D("ss_lidar_backup_margin_m", 0.3)
        D("ss_lidar_max_wall_rms_m", 0.05)
        D("ss_lidar_slow_distance_m", 2.5)
        D("ss_lidar_slow_lin_x", 0.1)
        D("ss_lidar_stop_lead_m", 0.0)
        D("ss_lidar_wall_rms_confirm_frames", 3)
        D("ss_lidar_frozen_confirm_frames", 5)
        # old-protocol 41회에서 공식 효과값과 분리해 얻은 진단 초기값. Site-B 4m
        # bridge에서 새 marker_matched_v1 자료로 반드시 재확인한다.
        D("ss_lidar_mount_yaw_deg", 23.4)
        D("ss_lidar_final_min_distance_m", 1.0)
        D("ss_lidar_final_max_distance_m", 2.0)
        D("ss_lidar_settle_min_sec", 3.0)
        D("ss_lidar_settle_window_sec", 1.0)
        D("ss_lidar_settle_max_span_m", 0.06)
        D("ss_lidar_settle_timeout_sec", 7.0)
        D("ss_max_forward_sec", 30.0)            # 전진 안전 타임아웃 (마커 미검출·장애물 대응)
        D("ss_post_forward_settle_sec", 0.5)     # 전진 종료 후 d_lat 측정 안정화 대기
        D("ss_min_frames_forward", 20)           # 전진 중 최소 검출 프레임 (미달 시 trial 폐기)
        # high-payload 주의: config 에서 0.08 / 1.0 으로 override 한다.
        #    여기 declared default 는 일반 payload 기준. 실운용은 yaml 값 사용.
        D("ss_delta_xy_range", 0.15)             # (구) 양축 공통 Δoffset half-range
        # 2026-08-21: 축을 분리했다. -1 이면 위 구 파라미터를 그 축에 쓴다(기존 launcher 호환).
        # y 만 넓히려는 설계 때문이다 — 08-10 실측에서 d_lateral_limit 4건이 전부
        # y>=+0.0508 이고 음수쪽 실패는 0건이라 축·방향별 위험이 다르다.
        D("ss_delta_x_range", -1.0)              # Δx half-range (m). -1 = ss_delta_xy_range
        D("ss_delta_y_range", -1.0)              # Δy half-range (m). -1 = ss_delta_xy_range
        D("ss_delta_mass_range", 2.0)            # Δmass one-shot 범위 (일반 payload 기준)
        # 같은 schedule cell 이 몇 번 연속 검열되면 블록을 중단할지 (탐색 C v3 §7).
        # 기본 2 = "한 번만 재시도". 다른 프로토콜은 이 값을 크게 두면 기존 동작이다.
        D("ss_cell_censor_limit", 2)
        # 탐색 C 단일 이벤트 권위의 계약 manifest pin (64-hex). 동결 스케줄에서 필수 —
        # 비었거나 hex64 가 아니면 event 재생이 세션 시작을 거부한다.
        D("ss_contract_manifest_sha256", "")
        # 동결 프로토콜 pin (expc_c_v3 | expc_a0_v1). 런처가 pin 한다. 스케줄이 동결 프로토콜에
        # 매핑되는데 pin 이 비었거나 다르면 FSM 이 세션 시작을 거부한다 (Codex `20260902_230148` F1/F2).
        D("ss_expc_protocol", "")
        D("ss_checkpoint_every_trials", 5)       # N trials 마다 checkpoint
        D("ss_min_marker_dist_m", 1.5)           # 마커 근접 시 전진 중지 (= 정지 지점). 2.0→1.5 로 낮춤 (4m 출발 1.5m 도착)
        D("ss_placement_target_dist_m", 4.0)     # 배치 목표 거리 (모니터 안내 표시용 — 동작에는 영향 없음)
        D("ss_fall_reward", -50.0)               # fall 시 buffer push 할 penalty reward
        D("ss_marker_forward_max_age", 0.5)      # 전진 중 마커 검출 허용 지연 (초)
        D("ss_marker_grace_frames", 10)
        D("ss_dlat_limit_consec_frames", 3)      # d_lat 한계 연속 초과 폴 수 (outlier 가드, 10Hz×3=0.3s)          # 전진 중 연속 미검출 허용 poll 수 (10Hz × 10 = 1s)
        # marker_lost 분류: 마지막 유효 검출이 |d_lat|>drift_dlat AND dist>=near_dist
        # 일 때만 진짜 drift 로 보고 페널티 유지. 나머지(근거리 검출한계·일시 노이즈)는 buffer 에서 뺀다.
        D("ss_marker_lost_drift_dlat", 0.25)     # drift 판정 횡편차 임계 (= soft_d_lateral_m)
        D("ss_marker_lost_near_dist", 2.0)       # 이 거리 미만에서 끊기면 근거리 검출한계로 간주(제외)
        D("ss_reset_offset_each_trial", True)    # true=one-shot bandit (기본), false=contextual
        # walk 모드 진입 후 기준선을 잡기 전 대기. stand→walk 전이가 가라앉기를 기다린다.
        #   walk 모드는 제자리에서도 계속 흔들리므로 "조용해지는" 시점은 없다 — 기다리는 대상은
        #   전이 과도분이고, 남는 sway 는 프레임을 충분히 모아 평균으로 지운다.
        #   1.0 은 임시값(_ensure_walk_mode 의 stand/walk 사이 0.5s 대기와 같은 규모).
        #   실측 근거는 아직 없다 — 프로토콜 §7.1.1 의 두 번째 측정 항목.
        D("ss_walk_settle_sec", 1.0)
        # 기준선 확정 (walk 진입·정착 후 한 번. 0 이하는 허용되지 않는다 — 정지 구간 기준선을
        #   폐지했으므로 이 단계가 유일한 기준선이다).
        #   의미 변경: 고정 sleep → **최대 대기(timeout)**. min_frames 가 모이면 즉시 끝낸다.
        #   1.0s 고정이던 시절엔 마커 검출률 22~35% 로 3프레임을 못 채워 재고정이 65% 실패했고,
        #   실패 시 standstill 시점 기준선이 조용히 유지돼 trial 마다 기준선이 달랐다
        #   (실측 차이 1.5~4.8cm — 비교하려는 조건 차이보다 크다).
        D("ss_ref_refresh_sec", 4.0)
        # 이만큼 검출되면 즉시 finalize. 검출률 22~35% + 폴링 ~20Hz → 4s 창 기대 검출 5~8개
        D("ss_ref_refresh_min_frames", 5)
        # timeout 까지 min_frames 미달이면 trial 폐기.
        #   false 로 두면 표본이 부족해도 그 프레임으로 기준선을 잡는다(폐기가 과할 때의 안전판).
        #   3프레임조차 못 모으면 어느 쪽이든 폐기다 — 대체할 기준선이 없다.
        D("ss_ref_discard_on_low", True)
        # MDP
        D("history_k", 3)
        D("step_interval_sec", 2.0)
        D("max_steps", 20)
        D("reward_alpha", 14.0)          # 10.0→14.0 (이동거리 2.5m 라 d²항이 ~0.69배로 줄어드는 걸 보상)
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
        # 그래디언트 갱신을 시작할 최소 버퍼 크기. **문턱이 두 개라는 걸 드러내려고 만든
        # 파라미터다.**
        #   warmup_steps   = 언제부터 정책이 *행동*하나 (그 전엔 랜덤 액션)
        #   learning_starts = 언제부터 *학습*하나
        # 예전에는 후자가 이름이 없었고 batch_size 의 그림자였다 — _do_sac_updates 가
        # `n < batch_size` 면 그냥 return 했기 때문이다. 그래서 batch_size 를 안정성이나
        # 메모리 때문에 올리면 학습 시작 시점이 조용히 같이 밀렸다. batch_size 를
        # warmup_steps 보다 크게 잡으면 **학습된 적 없는 정책이 행동을 시작한다.**
        # 0 = batch_size 를 그대로 쓴다(기존 동작). 실효값은 max(batch_size, learning_starts).
        D("learning_starts", 0)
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
        # AprilTag 검출 스레드 수. **1 이 기본인 것은 튜닝이 아니라 버그 회피다.**
        #   pupil_apriltags 1.0.4.post11 은 estimate_tag_pose=True 와 nthreads>1 이
        #   동시에 걸리면 heap 을 깨뜨린다(2026-08-03 재현: nthreads=4 는 150회 안에
        #   3/3 segfault, 1/2/3 은 무사). 06-12 trial 43 의 "glibc buffer overflow
        #   abort" 와 08-03 세션의 "double free or corruption" 이 같은 원인이다.
        #   깨진 heap 은 allocator 를 다음에 건드리는 아무 데서나 터지므로 크래시
        #   지점이 detect() 였다 __del__() 였다 한다.
        #   **검출 결과는 스레드 수와 무관하게 비트 단위로 동일**(코너·pose_R/t·
        #   decision_margin 차이 0)하므로 06-12 와의 비교는 끊기지 않는다.
        #   속도 실측(1920x1080, quad_decimate=1.0): 1→5.7 / 2→10.2 / 3→14.4 / 4→17.1 fps.
        #   marker_detect_hz 10 은 상한이지 요구치가 아니다 — 실제 요구는 게이트이고
        #   (기준선 4.0s 에 5프레임 = 1.25/s, 전진 20s 에 20프레임 = 1/s) 5.7fps 로도
        #   4.5배 여유다. 06-12 의 실효 검출률 2.1/s 보다도 높다.
        D("marker_nthreads", 1)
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
        D("marker_quad_sigma_night", 0.8)        # 야간 검증값
        D("marker_decode_sharpening_night", 0.5) # 야간 검증값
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

    def _melon_load_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
            self._melon_load_ids = tuple(str(x) for x in data["melon_ids"])
            self._melon_load_id = str(data.get("load_id", ""))
            self._true_mass_kg = float(data["true_mass_kg"])
            self._melon_load_recv_monotonic = time.monotonic()
        except Exception as exc:
            self.get_logger().warn(f"[melon_load] invalid JSON: {exc}")

    @staticmethod
    def _raw_image_to_gray(msg: Image):
        """raw sensor_msgs/Image → grayscale ndarray (AprilTag 검출용).

        JPEG 디코드 없이 raw 버퍼를 직접 grayscale 로 변환한다 (compressed 와 달리
        edge ringing 이 없어 원거리 코너 정밀도가 낫다). ZED image_rect_color 는
        보통 bgra8. step(행 stride) 패딩까지 고려해 reshape 한다.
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

    def _marker_stall_watchdog(self):
        """마커 검출이 멎으면 한 번만 전체 스레드 스택을 남긴다.

        `marker_tracker._last_detection_time` 을 **락 없이** 읽는다 — 잠긴 락이
        바로 그 락일 수 있고, 그러면 감시자까지 같이 멈춰 아무것도 못 남긴다.
        float 한 개 읽기는 CPython 에서 원자적이라 락이 필요 없다.
        """
        last = float(getattr(self.marker_tracker, "_last_detection_time", 0.0))
        if last <= 0.0:
            return                      # 아직 한 번도 검출 못 함 — 기동 직후다
        age = time.time() - last
        if age < 20.0:
            self._marker_stall_dumped = False
            return
        if self._marker_stall_dumped:
            return
        self._marker_stall_dumped = True
        locked = self._marker_detect_lock.locked()
        self.get_logger().error(
            f"마커 검출이 {age:.0f}초째 멎었다 (detect_lock held={locked}). "
            "전체 스레드 스택을 stderr 로 남긴다 — 이 출력을 그대로 보고할 것. "
            "추가로 `kill -USR1 <pid>` 로 언제든 다시 뽑을 수 있다.")
        try:
            import faulthandler
            faulthandler.dump_traceback(all_threads=True)
        except Exception as e:
            self.get_logger().error(f"스택 덤프 실패: {e}")

    def _marker_img_cb(self, msg: Image):
        """ZED rectified raw image → AprilTag 검출 → marker_tracker 갱신.

        detector 직렬화는 구독의 MutuallyExclusiveCallbackGroup 이 보장한다. 이 lock 은
        그 불변식이 깨져도(그룹 설정 변경·다른 경로에서 호출) 프로세스가 죽지 않게 하는
        2차 방어다 — detector 동시 진입은 예외가 아니라 SIGSEGV 라 복구가 안 된다.
        이미 검출 중이면 이 프레임은 버린다. 어차피 marker_detect_hz 로 솎아내는
        데이터라, 기다렸다 처리하면 오래된 프레임만 쌓인다.
        """
        if self._marker_detector is None:
            return
        if not self._marker_detect_lock.acquire(blocking=False):
            return
        try:
            self._marker_img_cb_locked(msg)
        finally:
            self._marker_detect_lock.release()

    def _marker_img_cb_locked(self, msg: Image):
        """_marker_img_cb 의 본문. 반드시 _marker_detect_lock 을 쥔 채 호출한다."""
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

    def _discard_trial_service_cb(self, request, response):
        """현재 trial 만 버린다 (stationary). 스케줄·세션은 유지."""
        if self._mode != "stationary" or self._stationary is None:
            response.success = False
            response.message = "stationary 모드에서만 쓸 수 있다"
            return response
        try:
            msg = self._stationary.discard_current_trial()
            response.success = True
            response.message = msg
        except Exception as e:
            response.success = False
            response.message = f"discard 실패: {e}"
        return response

    def _new_session_service_cb(self, request, response):
        """스케줄을 처음부터 다시 시작한다 (stationary). 진행 위치를 버린다."""
        if self._mode != "stationary" or self._stationary is None:
            response.success = False
            response.message = "stationary 모드에서만 쓸 수 있다"
            return response
        try:
            n = int(self._p("ss_n_trials"))
            self._stationary.start_session(n, force_new=True)
            response.success = True
            response.message = f"새 세션 시작 ({n} trials) — 스케줄 1번부터"
        except Exception as e:
            response.success = False
            response.message = f"new_session 실패: {e}"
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
        다른 thread 에서 처리되고, 현재 콜백은 sleep 으로 양보만 하면 된다.
        fail-open 처리: None/timeout/reject/exception 을 모두 False 로 반환해
        호출자(stationary trial)가 폐기 판단을 할 수 있게 한다.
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
            # one-shot bandit: resume 직후에도 checkpoint 의 실험 offset 을 그대로
            # 들고 있지 않는다. 배치/복귀 구간은 항상 중립 (복귀 중 전도 사례 있었음)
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

        예전엔 M1 의 `_walking_active` 가드를 뒀는데, stationary 워크플로우에서
        사용자가 컨트롤러로 수동 후진하면 V60 가 walk 모드를 벗어나도 플래그는
        True 로 남아 다음 trial 의 walk 재진입이 skip 되는 버그가 있어 제거했다.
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
        # eval_mode 는 warmup 가드를 우회한다. eval 때는 meta.json 을 안 읽어
        # _total_steps=0 으로 남는데, 그러면 모든 trial 이 random_action 으로
        # 빠지는 버그가 있었다 (예전 평가가 전부 random 으로 돌아간 원인)
        if self._p("eval_mode"):
            return self.agent.select_action(state, deterministic=True)
        warmup_steps = int(self._p("warmup_steps"))
        warmup_eps = int(self._p("warmup_episodes"))
        if warmup_steps > 0:
            in_warmup = self._total_steps < warmup_steps
        else:
            in_warmup = self._total_episodes <= warmup_eps
        if in_warmup:
            # 표가 있으면 **미리 생성한 불변 표**에서 뽑는다 — seed 만으로는 재시작 시
            # draw 0 으로 되돌아가고, 폐기가 draw 를 소비해 trial↔draw 가 1:1 이 아니다
            # (사전등록 §7 T12). 표가 없는 세션(평가 등)은 기존 경로를 쓴다.
            if self._action_schedule is not None:
                return self._action_schedule.draw(self._action_draw_index
                                                  ).astype(np.float32)
            return self.mdp.random_action()
        return self.agent.select_action(state, deterministic=self._p("eval_mode"))

    # ──────────────────────────────────────────────────────────────────
    # R120 표집 provenance · 검열 원장 (사전등록 §7 T10~T12)
    # ──────────────────────────────────────────────────────────────────
    def _all_random_session(self) -> bool:
        """이 세션이 **전량 무작위**인가 (warmup >= 계획 시행수)."""
        try:
            return int(self._p("warmup_steps")) >= int(self._p("ss_n_trials")) > 0
        except Exception:
            return False

    def ensure_collection_provenance(self) -> str:
        """행동 표와 검열 원장을 준비한다. 실패 사유를 문자열로 돌려준다(빈 문자열 = OK).

        전량 무작위 세션에서 `ss_action_seed` 가 미지정(-1)이면 **거부**한다 — 기본값을 주면
        "seed 없음" 세션이 조용히 통과해 propensity provenance 가 거짓이 된다.
        표를 미리 만드는 이유는 재시작 등가성이다(seed 만 저장하면 draw 0 으로 되돌아간다).
        """
        # **불변식: 표가 있으면 원장도 있어야 한다.** 이전 판은 표만 publish 된 상태에서 이 줄이
        # 조기 성공을 돌려줘, 원장 open 이 실패한 뒤 [f] 를 다시 누르면 **원장 없이 R120 이
        # 시작**됐다 (Codex `20260825_185420` F6). 둘 다 준비됐을 때만 성공이다.
        if self._action_schedule is not None and self._censor_ledger is not None:
            return ""
        if self._action_schedule is not None and self._censor_ledger is None:
            # 표는 있는데 원장이 없다 → **반드시 재시도**하고 실패하면 거부한다.
            err = self._open_censor_ledger()
            if err:
                return err
            return ""
        # ⚠ `int(...)` 로 감싸면 True/1.5/'7' 이 통과한다 (Codex `20260825_172600` 결함 6).
        #   raw 값을 그대로 검사한다. -1 은 "미지정" 센티널이므로 형 검사 뒤에 본다.
        raw = self._p("ss_action_seed")
        if isinstance(raw, bool) or not isinstance(raw, (int, np.integer)):
            return (f"ss_action_seed 형식 오류: {raw!r} (형 {type(raw).__name__}) — "
                    "정수만 허용한다")
        if int(raw) < 0:
            if self._all_random_session():
                return ("ss_action_seed 가 지정되지 않았다 (-1). 전량 무작위 세션은 표집을 "
                        "재현할 수 없으면 시작하지 않는다 — 사용자 승인 정수를 주고 다시 호출할 것")
            return ""            # 정책/평가 세션은 표가 필요 없다
        try:
            seed = validate_seed(raw)          # 강제변환 전에 검증
        except ValueError as e:
            return f"ss_action_seed 검증 실패: {e}"
        try:
            schedule = ActionSchedule(          # 지역 변수 — 원장까지 성공한 뒤 publish 한다
                seed=seed,
                x_half=float(self._p("ss_delta_x_range")),
                y_half=float(self._p("ss_delta_y_range")),
                mass_half=float(self._p("ss_delta_mass_range")),
                n_draws=int(self._p("ss_action_schedule_len")))
        except Exception as e:
            return f"행동 표를 만들 수 없다: {e}"
        # 원장은 **R120 계약(표) 세션에만** 만든다. 표가 없는 정책·평가 세션에서도 원장을 만들면
        # 재기동 시 draw 복원 분기를 타지 못해 다음 trial 이 실패한다 (F5).
        err = self._open_censor_ledger()
        if err:
            return err                          # 표를 publish 하지 않는다 (F6 불변식)
        self._action_schedule = schedule

        prov = self._action_schedule.provenance()
        self.get_logger().info(
            f"[R120] 행동 표 준비 — seed {prov['seed']} · n_draws {prov['n_draws']} · "
            f"sha256 {prov['actions_sha256'][:12]}… · draw_index {self._action_draw_index}")
        return ""

    def action_schedule_provenance(self) -> dict:
        return {} if self._action_schedule is None else self._action_schedule.provenance()

    def _open_censor_ledger(self) -> str:
        """검열 원장을 연다(이어받기 포함). 실패 사유 문자열, 성공은 빈 문자열."""
        if self._censor_ledger is not None:
            return ""
        path = str(self._p("ss_censor_ledger_path")).strip()
        if not path:
            path = os.path.join(os.path.expanduser(str(self._p("results_dir"))),
                                "censor_ledger.jsonl")
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            led = CensorLedger.resume_from(path)
        except Exception as e:
            return f"검열 원장을 열 수 없다: {e}"
        self._censor_ledger = led
        if led.resumed_rows:
            self.get_logger().warn(
                f"검열 원장 이어받기: {led.resumed_rows}행 ({path})")
        return ""

    def begin_attempt(self, *, draw_index: int, trial_idx: int, condition=None,
                      requested=None) -> bool:
        """행동을 **적용하기 전에** pending 을 durable 하게 남긴다 (F1).

        이것이 없으면 "적용 후 · 기록 전" 크래시에서 그 draw 가 시도됐다는 사실이 사라지고
        재기동이 같은 draw 를 다시 쓴다 — T11 계약("행동을 뽑은 순간부터 모든 시도를 남긴다")이
        프로세스 사망에서 깨진다. 실패하면 fail-closed 로 표시하고 False 를 돌린다.
        """
        if self._censor_ledger is None:
            # R120 계약이면(표가 있든, 설정상 전량 무작위든) 원장 없이 행동을 적용할 수 없다 (F6).
            if self._action_schedule is not None or self._all_random_session():
                self._collection_fatal = (
                    "R120 계약인데 검열 원장이 없다 — 기록 없이 행동을 적용할 수 없다")
                self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
                return False
            return True                          # 레거시(정책·평가 세션)만 no-op
        try:
            self._censor_ledger.record_pending(
                int(draw_index), int(trial_idx), condition,
                [float(v) for v in (requested if requested is not None
                                    else self._prev_action)],
                trial_uid=int(self._trial_uid))
            return True
        except Exception as e:
            self._collection_fatal = f"pending 기록 실패: {e}"
            self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
            self._log_event("SS_LEDGER_FAIL", f"pending:{str(e)[:60]}")
            return False

    def record_attempt(self, outcome: str, *, trial_idx: int, condition=None,
                       commanded=None, apply_ok=None, note: str = "") -> None:
        """이 trial 의 시도를 원장에 남기고 **draw 를 소비한다**.

        보존이든 폐기든 한 번씩만 불려야 한다. 원장이 draw_index 중복·역순을 거부하므로
        두 번 부르면 예외가 난다 — 조용히 어긋나는 것보다 낫다.
        """
        # 행동을 뽑지 않은 trial(=decide 이전 중단)은 표를 소비하지 않았으므로 기록하지 않는다.
        if not self._attempt_open:
            return
        if self._censor_ledger is None and self._action_schedule is not None:
            self._collection_fatal = (
                "R120 계약인데 검열 원장이 없다 — 보존/폐기를 기록할 수 없다")
            self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
            return
        if self._censor_ledger is None:
            self._attempt_open = False
            return
        draw_index = int(self._action_draw_index)
        pending = self._censor_ledger.pending.get(draw_index)
        if self._action_schedule is not None and pending is None:
            self._collection_fatal = (
                f"원장 기록 실패({outcome}): draw {draw_index} pending 이 없다 — "
                "적용 전 기록 계약이 깨졌다")
            self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
            self._log_event("SS_LEDGER_FAIL", f"{outcome}:missing_pending:{draw_index}")
            return
        # stationary 행동은 StationarySession._prev_action 에 있고 node._prev_action 은
        # walking 경로 필드다. 적용 전에 durable 하게 저장한 pending requested 를 원본으로
        # 써야 두 객체의 필드 분리 때문에 final 이 조용히 누락되지 않는다.
        if pending is not None:
            requested = [float(v) for v in pending.requested]
        elif self._prev_action is not None:       # 표 없는 레거시 경로 호환
            requested = [float(v) for v in self._prev_action]
        else:
            self._collection_fatal = (
                f"원장 기록 실패({outcome}): requested 행동을 복원할 수 없다")
            self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
            self._log_event("SS_LEDGER_FAIL", f"{outcome}:missing_requested")
            return
        try:
            self._censor_ledger.record(
                draw_index=draw_index, trial_idx=int(trial_idx),
                condition=condition,
                requested=requested,
                outcome=outcome,
                commanded=None if commanded is None else [float(v) for v in commanded],
                apply_ok=apply_ok, note=note, trial_uid=int(self._trial_uid))
        except Exception as e:
            # **fail-closed** — 이전 판은 로그만 남기고 draw 를 소비하며 계속 갔다. 그러면
            # 보존 transition 이 원장 없이 buffer 에 남는다(디스크 풀·계약 위반·중복 index).
            # 이제 치명 실패로 표시하고 FSM 이 다음 trial 진입을 막는다. draw 를 올리지 않고
            # attempt 도 열어 둔다 — 세션이 여기서 멈추므로 회계가 어긋나지 않는다.
            self._collection_fatal = f"원장 기록 실패({outcome}): {e}"
            self.get_logger().error(f"[정합성 실패] {self._collection_fatal}")
            self._log_event("SS_LEDGER_FAIL", f"{outcome}:{str(e)[:60]}")
            return
        self._action_draw_index += 1
        self._attempt_open = False

    def _apply_action(self, action: np.ndarray) -> bool:
        dx, dy, dm = self.mdp.clip_action(
            action[0], action[1], action[2],
            self._offset_x, self._offset_y, self._payload_mass)
        self._offset_x += dx
        self._offset_y += dy
        self._payload_mass += dm
        return self._apply_offset(self._offset_x, self._offset_y, self._payload_mass)

    def _resolve_delta_ranges(self):
        """축별 Δ half-range 를 확정한다. (dx, dy, dmass)

        `ss_delta_x_range`/`ss_delta_y_range` 가 양수면 그 값을, **음수**(-1 기본)면 구
        `ss_delta_xy_range` 를 그 축에 쓴다 — 기존 launcher 와 과거 세션 재현을 깨지 않는다.
        `0` 은 sentinel 이 아니라 잘못된 값이므로 거부한다.

        **단위 fail-closed** (2026-08-21): 0.6 을 0.06 으로 잘못 적는 사고가 실제로 있었다
        (사용자 발화 "y만 +-0.6"). 0.6 m 는 현행 0.04 m 의 15배이고 보행 폭을 넘는다.
        그래서 상한 SS_DELTA_XY_MAX 를 넘거나 0 이하면 **기동을 거부**한다.
        """
        legacy = float(self._p("ss_delta_xy_range"))
        vals = {}
        for axis, key in (("x", "ss_delta_x_range"), ("y", "ss_delta_y_range")):
            v = float(self._p(key))
            # sentinel 은 **음수**(기본 -1)만이다. 0 은 폴백이 아니라 잘못된 값이므로
            # 아래 범위 검사로 내려보내 거부한다 (2026-08-21 Codex 교차검증 지적).
            vals[axis] = legacy if v < 0.0 else v
        dm = float(self._p("ss_delta_mass_range"))
        for axis, v in vals.items():
            if not (0.0 < v <= SS_DELTA_XY_MAX):
                raise ValueError(
                    f"Δ{axis} half-range {v} m 가 허용 범위 (0, {SS_DELTA_XY_MAX}] 밖이다. "
                    f"단위를 확인할 것 — 0.06 m 를 0.6 으로 적은 것이 아닌가? "
                    f"(현행 Site-A 계약은 x ±0.04 / y ±0.06 m)")
        if not (0.0 < dm <= SS_DELTA_MASS_MAX):
            raise ValueError(
                f"Δmass half-range {dm} kg 가 허용 범위 (0, {SS_DELTA_MASS_MAX}] 밖이다.")
        return vals["x"], vals["y"], dm

    def _learning_starts(self) -> int:
        """그래디언트 갱신이 시작되는 버퍼 크기.

        batch_size 미만이면 배치를 못 만드므로 그게 하한이다. learning_starts 로
        더 늦출 수는 있어도 앞당길 수는 없다.
        """
        return max(int(self._p("batch_size")), int(self._p("learning_starts")))

    def _warn_if_policy_acts_untrained(self) -> None:
        """정책이 학습 전에 행동하게 되는 설정이면 기동 시 경고한다.

        문턱 두 개(행동/학습)가 독립이라 순서가 뒤집힐 수 있는데, 뒤집혀도 아무 데서도
        티가 안 났다. batch_size 를 올린 사람은 배치 크기만 바꿨다고 생각한다.
        """
        ls = self._learning_starts()
        warm = int(self._p("warmup_steps"))
        if ls > warm:
            self.get_logger().warn(
                f"학습 시작({ls} 표본) 이 랜덤 탐색 종료({warm} step) 보다 늦다 — "
                f"trial {warm + 1}~{ls} 은 **학습된 적 없는 정책**이 행동한다. "
                f"batch_size({self._p('batch_size')}) 또는 "
                f"learning_starts({self._p('learning_starts')}) 를 "
                f"warmup_steps 이하로 두거나, warmup_steps 를 늘릴 것.")

    def _do_sac_updates(self):
        batch_size = int(self._p("batch_size"))
        n_updates = int(self._p("updates_per_step"))
        n = len(self.buffer)
        if n < self._learning_starts():
            return
        # val transition 을 train 에서 제외 — _evaluate_val_critic_mse 와
        # 동일한 mask 사용 (data leakage 방지).
        train_idx = np.where(~self._val_split_mask[:n])[0]
        # train 표본이 batch_size 를 못 채우는 동안만 전체(=val 포함)에서 sample 한다.
        # val 이 20% 라 그 구간은 buffer 가 batch_size/0.8 에 닿을 때까지다 —
        # batch_size 16 이면 buffer 16~18 의 3 episode, updates_per_step 30 이면
        # 90 updates 다. (예전 주석은 "warmup 직후 1~2 update 한정" 이라고 했는데
        # 둘 다 틀렸다: warmup 직후가 아니라 학습 시작 직후이고, 개수도 훨씬 많다.)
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
        # 평가 세션은 아무것도 저장하지 않는다.
        # eval_mode 는 학습을 안 하고(_do_sac_updates skip) buffer/meta 도 안 읽으므로,
        # 여기서 저장하면 빈 버퍼(=수집분 소멸)와 episodes=0 짜리 meta.json 을 쓰는
        # 순수 파괴 동작이 된다. 06-12 저녁 평가 세션이 그렇게 buffer/replay_buffer.npz
        # 를 1,154 B 로, checkpoints/ 를 ep_0000.pt + latest.pt 로 갈아치웠다.
        # 평가 쪽 산출물은 _save_eval_meta() 와 세션 state 파일이 따로 남긴다.
        if self._p("eval_mode"):
            return

        ckpt_path = f"{self._ckpt_dir}/latest.pt"
        self.agent.save(ckpt_path)
        self.buffer.save(self._buffer_path)

        # ── 계약 provenance (2026-08-24) ──────────────────────────────
        # 조립은 `payload_rl.session_contract` 의 **순수 함수**가 한다 — ROS 의존이 없어야
        # 계약 값을 실제로 검사하는 테스트를 쓸 수 있다(정적 문자열 검색으로는 2026-08-24
        # 커밋 사고 같은 실제 깨짐을 못 잡는다).
        try:
            _ranges = self._resolve_delta_ranges()
        except Exception:                     # 계약 위반이면 여기서 죽이지 않는다
            _ranges = None
        contract = build_session_contract(
            self._p, _ranges, getattr(self.agent, "entropy_coords", None))
        meta = {
            "total_episodes": self._total_episodes,
            "total_steps": self._total_steps,
            "offset_x": self._offset_x,
            "offset_y": self._offset_y,
            "payload_mass": self._payload_mass,
            "timestamp": datetime.now().isoformat(),
            "contract": contract,
        }
        import json
        with open(f"{self._ckpt_dir}/meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        # 에피소드 번호 별 백업 (매 save_interval)
        ep_path = f"{self._ckpt_dir}/ep_{self._total_episodes:04d}.pt"
        self.agent.save(ep_path)

        # ── best.pt 자동 갱신 (val critic MSE 기준) ──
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

        주의: 이전 구현은 rng.permutation(n) 을 썼는데, n 이 매번 늘어나면
        같은 seed 라도 permutation 결과가 바뀐다. 그러면 val 멤버십이 흔들리고
        val MSE 가 noisy 해져 best.pt 선정이 불안정해진다. 그래서 transition idx
        별로 한 번 정한 val/train 멤버십이 buffer 가 커져도 안 바뀌게 고쳤다.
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
                "eval_ckpt_sha256": getattr(self, "_eval_loaded_ckpt_sha256", ""),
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
            self._fail_or_warn(
                is_eval, f"체크포인트가 없다: {ckpt_path}",
                "평가는 학습된 정책이 있어야 성립한다. EVAL_CKPT 로 경로를 주거나 "
                "먼저 오프라인 학습을 돌릴 것.")
            return False
        # ── sha pin (Codex `20260902_141059` F1) — 로드 **전에** 파일 정체를 대조한다 ──
        import hashlib
        h = hashlib.sha256()
        with open(ckpt_path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        file_sha = h.hexdigest()
        pin = str(self._p("eval_ckpt_sha256") or "").strip()
        if pin:
            if len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
                self._fail_or_warn(is_eval, f"eval_ckpt_sha256 이 64자리 소문자 hex 가 아니다: "
                                   f"{pin[:16]!r}…", "런처 pin 을 확인할 것")
                return False
            if file_sha != pin:
                self._fail_or_warn(is_eval, f"checkpoint sha 불일치: 파일 {file_sha} ≠ pin {pin}",
                                   f"경로: {ckpt_path} — 다른 checkpoint 다. 로드하지 않는다")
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
                self._rebuild_agent_for_ckpt(ckpt_data, ckpt_path)
                arch = self.agent.load(ckpt_path)
                self._eval_kind = "sac"
                self.get_logger().info(f"SAC ckpt loaded: {ckpt_path}")
                # ── action scale: ckpt 값이 있으면 그것이 정답이다 ──
                # 학습 때 tanh 출력을 실제 단위로 되돌린 배율이라, 평가에서 다른 값을 쓰면
                # 정책이 낸 크기가 그대로 틀어진다.
                if self.agent.apply_ckpt_action_scale(arch):
                    self.get_logger().info(
                        "[AGENT] action scale ← ckpt: "
                        f"scale={np.round(arch['action_scale'], 5).tolist()} "
                        f"bias={np.round(arch['action_bias'], 5).tolist()}")
                else:
                    self.get_logger().warn(
                        "[AGENT] 이 ckpt 에는 action scale 이 없다 (구 형식) — "
                        "config 의 delta range 를 쓴다. 학습 때 쓴 배율은 버퍼 min/max "
                        "기반이라 다를 수 있고, 그만큼 정책 출력 크기가 어긋난다. "
                        "정확히 하려면 재학습할 것 (scripts/s3_offline.sh).")
            else:
                raise KeyError(f"Unknown ckpt format keys={list(ckpt_data.keys())}")

            # 어느 모드든 "무엇을 물었는지" 는 남긴다 (기동 배너·eval meta 가 함께 읽는다)
            self._eval_loaded_ckpt_path = os.path.abspath(ckpt_path)
            # 실제 로드한 파일의 sha — 동결 C 세션 시작 게이트가 pin 과 대조한다.
            self._eval_loaded_ckpt_sha256 = file_sha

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
                self._eval_meta_pending = True
            return True
        except Exception as e:
            self._fail_or_warn(is_eval, f"체크포인트 로드 실패: {e}",
                               f"경로: {ckpt_path}")
            return False

    def _fail_or_warn(self, is_eval: bool, msg: str, hint: str = "") -> None:
        """평가 모드에서는 치명, 학습 모드에서는 경고.

        예전에는 어느 쪽이든 "starting fresh" 로 넘어갔다. 학습이면 맞는 동작이지만
        (처음엔 ckpt 가 없는 게 정상) **평가에서는 학습된 적 없는 무작위 정책으로 조용히
        세션을 돌리게 된다.** 2026-08-11 에 이 경로로 06-12·08-07·08-11 세 평가가 전부
        무효가 됐고, 로그에만 남아 아무도 못 봤다. 그래서 평가는 여기서 죽인다.
        """
        if is_eval:
            raise RuntimeError(
                f"{msg}\n  {hint}\n"
                "  eval_mode 에서는 진행하지 않는다 — 무작위 정책으로 평가하면 "
                "결과가 조용히 무효가 된다 (worklog 2026-08-11 17:40).")
        self.get_logger().warn(f"{msg} — 학습 모드라 새로 시작한다. {hint}")

    def _rebuild_agent_for_ckpt(self, ckpt_data: dict, ckpt_path: str) -> None:
        """ckpt 구조가 config 로 지은 agent 와 다르면 **ckpt 구조로 다시 짓는다**.

        노드는 config `hidden_dim` 으로 망을 짓는데 오프라인 학습(`train.py --hidden`)은
        자기 기본값을 쓴다. 두 값이 어긋나면 load 가 size mismatch 로 죽는다 — 그걸
        호출부가 삼켜서 생긴 사고가 위 `_fail_or_warn` 주석의 그 건이다.
        ckpt 가 정답이므로 여기서 맞춘다 (config 값은 새로 학습할 때의 기본값일 뿐).
        """
        arch = checkpoint_arch(ckpt_data)

        # ── 탐색 상자 불일치 경고 (2026-08-21, Codex 교차검증으로 위치 정정) ──
        # **arch 가 같아도 검사해야 한다.** 아래 `if not diff: return` 이 조기 반환하므로
        # 여기가 아니면 구 ckpt([0.04,0.04,2.0])와 새 MDP([0.04,0.06,2.0]) 불일치를
        # 영원히 못 잡는다. 그리고 비교 대상은 **ckpt 의 scale** 이어야 한다 — 현재 agent 의
        # scale 은 MDP 에서 유도된 값이라 MDP 와 항상 같고, 비교해도 아무것도 못 잡는다.
        ck_scale = arch.get("action_scale")
        if ck_scale is not None:
            mdp_scale = np.array([
                (self.mdp.delta_x_range[1] - self.mdp.delta_x_range[0]) / 2.0,
                (self.mdp.delta_y_range[1] - self.mdp.delta_y_range[0]) / 2.0,
                (self.mdp.delta_mass_range[1] - self.mdp.delta_mass_range[0]) / 2.0,
            ], dtype=np.float64)
            ck = np.asarray(ck_scale, dtype=np.float64).reshape(-1)
            if ck.shape == mdp_scale.shape and not np.allclose(ck, mdp_scale, atol=1e-6):
                self.get_logger().warn(
                    f"[AGENT] ckpt action_scale {np.round(ck, 5).tolist()} 이 현재 MDP "
                    f"탐색 상자 {np.round(mdp_scale, 5).tolist()} 와 다르다 "
                    f"({os.path.basename(ckpt_path)}). 이 정책은 **다른 탐색 상자**에서 "
                    f"학습됐다 — 평가·재개에 쓰면 행동 스케일이 어긋난다.")

        cur = self.agent.arch() if hasattr(self.agent, "arch") else {}
        diff = {k: (cur.get(k), arch.get(k)) for k in ("hidden", "state_dim", "action_dim")
                if arch.get(k) is not None and cur.get(k) != arch.get(k)}
        if not diff:
            return
        if arch.get("state_dim") not in (None, self.mdp.state_dim):
            raise ValueError(
                f"ckpt 의 state_dim {arch['state_dim']} 이 현재 MDP {self.mdp.state_dim} 과 "
                f"다르다 ({os.path.basename(ckpt_path)}). observation 정의가 바뀐 ckpt 라 "
                "그대로 쓸 수 없다 — 같은 obs 로 재학습할 것.")
        self.get_logger().warn(
            "[AGENT] ckpt 구조가 config 와 다르다 — ckpt 기준으로 agent 를 다시 짓는다: "
            + ", ".join(f"{k} {a}→{b}" for k, (a, b) in diff.items()))
        lo = self.agent.action_scale.detach().cpu().numpy() * -1 \
            + self.agent.action_bias.detach().cpu().numpy()
        hi = self.agent.action_scale.detach().cpu().numpy() \
            + self.agent.action_bias.detach().cpu().numpy()
        lr = float(self._p("lr"))
        self.agent = SACAgent(
            state_dim=arch.get("state_dim", self.mdp.state_dim),
            action_dim=arch.get("action_dim", ACTION_DIM),
            hidden=int(arch["hidden"]),
            lr_actor=lr, lr_critic=lr, lr_alpha=lr,
            gamma=self.mdp.gamma,
            tau=float(self._p("tau")),
            init_alpha=float(self._p("init_alpha")),
            action_low=lo.astype(np.float32),
            action_high=hi.astype(np.float32),
        )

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

    def _reset_stationary_trajectory_viz(self):
        """Stationary trial별 Path를 분리해 rosbag/Foxglove 재생 시 겹치지 않게 한다."""
        self._ep_traj_msg = Path()
        self._ep_traj_msg.header.frame_id = "odom"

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

    def _write_stats(self, reason, ep_reward, d_mean, d_max, *,
                     trial_uid=-1, condition="", block_idx=-1, warmup=False,
                     roll_deg=float("nan"), pitch_deg=float("nan"),
                     ref_refreshed=False, ref_n_frames=-1,
                     d_lat_rms=float("nan"), d_lat_max_abs=float("nan"),
                     d_lat_bias=float("nan"), d_lat_resid_sd=float("nan"),
                     drift_cm_per_m=float("nan"), d_lat_end=float("nan"),
                     span_m=float("nan"),
                     fwd_metrics_source="", fwd_truncated=False,
                     lidar_stop_command_x=float("nan"),
                     lidar_final_x=float("nan"),
                     lidar_final_dlat=float("nan"),
                     lidar_heading_error_deg=float("nan"),
                     lidar_start_x=float("nan"),
                     lidar_start_dlat=float("nan"),
                     lidar_start_yaw_deg=float("nan"),
                     lidar_forward_start_t=float("nan"),
                     lidar_final_t=float("nan"),
                     run_id="", segment_id="", cell_id=-1):
        """trial 1행 append. 뒤쪽 컬럼은 stationary 평가용 (walking 모드는 기본값).

        - `ref_refreshed`/`ref_n_frames`: 기준선이 확정된 프레임 수와 성공 여부 (층화 분석용).
        - **`d_lat_max` 는 정지 모드에서 최댓값이 아니라 RMS 다** (과거 호환 때문에 값은 유지).
          정지 모드는 `d_max=d_lat_rms` 로 넘겨왔고 06-12 데이터도 그렇게 기록돼 있다.
          앞으로 쓸 이름은 `d_lat_rms`(같은 값, 정직한 이름)와 `d_lat_max_abs`(진짜 최댓값)다.
          walking 모드는 이 인자로 실제 max 를 넘기므로 그쪽 파일에서는 이름이 맞다.
        - `d_lat_bias`(부호 있는 평균) / `d_lat_resid_sd`(추세 제거 잔차 sd): 치우침과 흔들림 분리.
        - `drift_cm_per_m`: d_lateral 대 진행거리 회귀 기울기. 측정 구간 길이에 둔감하다.
        - `d_lat_end`: 마지막 0.25m 평균 (종점 편차). `span_m`: 지표를 낸 구간 길이.
        - `fwd_metrics_source`: 지표가 어느 경로에서 나왔는가 —
          `marker_normal`(정상 4m + settle) / `marker_abort`(조기종료, 절단) /
          `lidar`(라이다 궤적) / 빈 문자열(측정 전 폐기). **출처 없이 값만 적으면
          정상행과 절단행이 사후 구별 불가**다 (2026-08-31 결정).
        - `fwd_truncated`: 조기종료로 관측 구간이 잘렸는가 (0/1).
        - `run_id`/`segment_id`/`cell_id`: 탐색 C event journal 과의 identity 결속(F5).
          동결 세션만 채운다. 분석기가 event final 과 이 셋 + uid + cell + outcome 으로
          대조한다. legacy 는 빈값/-1 (이름 기반 소비자에 영향 없음, 뒤에 붙였다).
        """
        melon_fields = ["", "", "", "", "", ""]
        if self._stationary is not None:
            try:
                spec = self._stationary._melon_expected_spec()
                ack = getattr(self._stationary, "_melon_trial_ack", None)
                if spec is not None:
                    melon_fields = [str(spec.sequence), str(spec.pass_idx),
                                    str(spec.load_segment), spec.load_id,
                                    "+".join(spec.melon_ids),
                                    f"{ack[1]:.4f}" if ack is not None else "nan"]
            except Exception:
                pass
        with open(self._stats_path, "a") as f:
            f.write(f"{self._total_episodes},{self._total_steps},"
                    f"{self._episode_step},{ep_reward:.4f},{d_mean:.4f},"
                    f"{d_max:.4f},{self._last_critic_loss:.4f},"
                    f"{self._last_actor_loss:.4f},{self.agent.alpha.item():.4f},"
                    f"{len(self.buffer)},{self._offset_x:.4f},"
                    f"{self._offset_y:.4f},{self._payload_mass:.1f},{reason},"
                    f"{trial_uid},{condition},{block_idx},"
                    f"{int(bool(warmup))},{roll_deg:.4f},{pitch_deg:.4f},"
                    f"{int(bool(ref_refreshed))},{ref_n_frames},"
                    f"{d_lat_rms:.4f},{d_lat_max_abs:.4f},{d_lat_bias:.4f},"
                    f"{d_lat_resid_sd:.4f},{drift_cm_per_m:.4f},"
                    f"{d_lat_end:.4f},{span_m:.4f},"
                    f"{fwd_metrics_source},{int(bool(fwd_truncated))},"
                    f"{self._lidar_row()},"
                    f"{self._true_mass_kg:.4f},{','.join(melon_fields)},"
                    f"{lidar_stop_command_x:.4f},{lidar_final_x:.4f},"
                    f"{lidar_final_dlat:.4f},{lidar_heading_error_deg:.4f},"
                    f"{lidar_start_x:.4f},{lidar_start_dlat:.4f},"
                    f"{lidar_start_yaw_deg:.4f},{lidar_forward_start_t:.6f},"
                    f"{lidar_final_t:.6f},"
                    f"{run_id},{segment_id},{int(cell_id)}\n")

    def _true_mass_cb(self, msg: Float32):
        """운영자 입력 실측 하중 캐시 (로그/평가 전용, obs 미사용)."""
        self._true_mass_kg = float(msg.data)
        self.get_logger().info(
            f"[true_mass] 실측 하중 입력 = {self._true_mass_kg:.3f} kg (로그 전용)")

    def _cb_lidar_state(self, msg):
        self._lidar_last = (
            self.get_clock().now().nanoseconds * 1e-9, list(msg.data))

    def _lidar_snapshot(self):
        if self._lidar_last is None:
            return None
        recv_t, data = self._lidar_last
        return snapshot_from_state(data, recv_t)

    def _lidar_row(self) -> str:
        """stats CSV 에 붙일 라이다 컬럼 7개. `lidar_age` 가 크면(노드 죽음/지연)
        그 값은 trial 시점의 것이 아니므로 분석에서 걸러야 한다."""
        if self._lidar_last is None:
            return ",".join(["nan"] * 7)
        recv_t, d = self._lidar_last
        age = self.get_clock().now().nanoseconds * 1e-9 - recv_t
        v = list(d[:6]) + [float("nan")] * max(0, 6 - len(d))
        return (f"{v[0]:.4f},{v[1]:.0f},{v[2]:.5f},{v[3]:.5f},"
                f"{v[4]:.4f},{v[5]:.5f},{age:.2f}")

    # ═══════════════════════════════════════════
    # Rosbag
    # ═══════════════════════════════════════════

    def _start_rosbag(self):
        _date = self._ts.split("_")[0]
        _base = os.path.expanduser(
            f"{self._p('results_dir')}/{_date}/rosbag")
        os.makedirs(_base, exist_ok=True)
        bag_dir = f"{_base}/sac_bag_{self._ts}"
        free = shutil.disk_usage(_base).free
        if free < 10 * 1024 ** 3:
            raise RuntimeError(f"rosbag 여유 공간 부족: {free / 1024**3:.1f} GiB")
        topics = [
            "/mcu/state/imu", "/gx5/nav/odom", "/gx5/gnss1/fix", "/gx5/gnss2/fix",
            "/odom", "/zed/zed_node/odom", "/mcu/state/jointURDF",
            "/mcu/command/manual_twist", "/payload_rl/d_lateral",
            # Foxglove 사후 재생용 파생 시각화. 카메라 원본은 용량 때문에 제외한다.
            "/payload_rl/trajectory", "/payload_rl/episode_trajectory",
            "/payload_rl/episode_reference_line", "/payload_rl/d_lateral_vector",
            "/payload_rl/heading_line", "/payload_rl/marker_pose",
            "/payload_rl/marker_state", "/lidar_room/state",
            "/lidar_room/pose", "/lidar_room/pose_smooth", "/lidar_room/walls",
            "/tf", "/tf_static",
        ]
        cmd = ["ros2", "bag", "record", "-o", bag_dir] + topics
        try:
            self._bag_log_stream = open(f"{_base}/rosbag_{self._ts}.log", "a")
            self._bag_proc = subprocess.Popen(
                cmd, stdout=self._bag_log_stream, stderr=subprocess.STDOUT,
                preexec_fn=os.setsid)
            time.sleep(0.5)
            if self._bag_proc.poll() is not None:
                raise RuntimeError(f"ros2 bag record 즉시 종료 rc={self._bag_proc.returncode}")
            self.get_logger().info(f"rosbag recording: {bag_dir}")
        except Exception as e:
            if getattr(self, "_bag_log_stream", None):
                self._bag_log_stream.close(); self._bag_log_stream = None
            self._bag_proc = None
            self.get_logger().warn(f"rosbag failed: {e}")
            if bool(self._p("eval_mode")):
                raise

    def _rosbag_alive(self) -> bool:
        """Return whether recording is usable for an official evaluation trial."""
        if not bool(self._p("enable_rosbag")):
            return True
        return self._bag_proc is not None and self._bag_proc.poll() is None

    def _stop_rosbag(self):
        if self._bag_proc:
            try:
                os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGINT)
                # rosbag2 가 metadata 를 flush 한 뒤 stdin keyboard thread/futex 에 남는
                # 실측 사례가 있었다. 5초 안에 process 가 끝나지 않으면 TERM 으로 올린다.
                self._bag_proc.wait(timeout=5.0)
            except (Exception, KeyboardInterrupt):
                # 종료 중 Ctrl+C를 한 번 더 눌러도 cleanup 자체를 빠져나가면 안 된다.
                try:
                    os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGTERM)
                    self._bag_proc.wait(timeout=5.0)
                except (Exception, KeyboardInterrupt):
                    try:
                        os.killpg(os.getpgid(self._bag_proc.pid), signal.SIGKILL)
                    except Exception:
                        pass
                    try:
                        self._bag_proc.wait(timeout=2.0)
                    except (Exception, KeyboardInterrupt):
                        pass
            self._bag_proc = None
        if getattr(self, "_bag_log_stream", None):
            self._bag_log_stream.close(); self._bag_log_stream = None

    # ═══════════════════════════════════════════
    # User Commands
    # ═══════════════════════════════════════════

    def on_toggle_auto(self):
        self._auto_continue = not self._auto_continue
        print(f"  auto_continue: {'ON' if self._auto_continue else 'OFF'}")

    def on_discard_key(self):
        """[d] 키: 현재 trial 만 버린다 (stationary). 스케줄·세션 유지."""
        if self._mode != "stationary" or self._stationary is None:
            print("  [d] 는 stationary 모드 전용")
            return
        print(f"  [d] {self._stationary.discard_current_trial()}")

    def on_new_session_key(self):
        """[n] 키 두 번: 스케줄을 처음부터 다시 시작 (진행 위치를 버린다).

        한 번 누르면 경고만 하고 10초 안에 다시 누르면 실행한다. 한 번의 오타로 2시간치
        블록 균형이 날아가는 걸 막기 위한 것이다.
        """
        if self._mode != "stationary" or self._stationary is None:
            print("  [n] 는 stationary 모드 전용")
            return
        now = time.time()
        armed_at = getattr(self, "_new_session_armed_at", 0.0)
        if now - armed_at > 10.0:
            self._new_session_armed_at = now
            print("  [n] 새 세션? 진행 중인 스케줄 위치를 버립니다. "
                  "확인하려면 10초 안에 [n] 다시 — 이어서 하려면 [f]")
            return
        self._new_session_armed_at = 0.0
        self._stationary.start_session(int(self._p("ss_n_trials")), force_new=True)

    def on_stop(self):
        """[s] 키: 현재 진행 중 즉시 중단 → IDLE. 노드 유지 ([q] 는 저장+종료).

        stationary 세션에서는 스케줄 위치가 보존되고 [f] 로 재개된다. **한 trial 만 버리려면
        [s] 가 아니라 [d] 를 쓴다** — [s] 는 세션을 IDLE 로 되돌린다.
        """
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
        """안전 종료: 저장 후 정리.

        rosbag 정리를 finally 에 두는 이유 — 2026-08-14 하루에 좀비 레코더가 세 번
        남았다(11:36, 14:03, 14:37). 예전 구조는 `_finish_episode` → `_save_checkpoint`
        가 예외를 던지면 그 아래 `_stop_rosbag` 이 통째로 건너뛰어졌고, `_shutdown_done`
        가드 때문에 `finally: node.shutdown()` 재호출도 즉시 반환해 **부분 종료가
        영구화**됐다. 남은 레코더는 세션이 끝난 뒤에도 분당 10MB 씩 계속 쓰고, 다음
        세션과 같은 토픽을 이중 기록한다.
        """
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        try:
            if self._fsm == ST_EPISODE:
                self._finish_episode("quit")
            self._stop_twist()
            self.pub_action.publish(UInt32(data=1))  # stand
            self._walking_active = False
            self._save_checkpoint()
        finally:
            # 로봇 정지는 위에서 이미 했다. 여기서는 기록물만 확실히 닫는다.
            try:
                self._stop_rosbag()
            except Exception as e:
                self.get_logger().error(f"rosbag 정리 실패: {e}")
            try:
                self._event_csv.close()
            except Exception:
                pass

        self.get_logger().info(
            f"Shutdown. ep={self._total_episodes} steps={self._total_steps} "
            f"buf={len(self.buffer)}")

    # ═══════════════════════════════════════════
    # Terminal Output
    # ═══════════════════════════════════════════

    def _schedule_progress(self):
        """평가 세션의 진행도. 스케줄이 없으면 None (수집 세션).

        **`_trial_idx`/`ss_n_trials` 를 진행도로 쓰면 안 된다.** 그 분수는 평가 설계와
        분자·분모가 둘 다 다르다:
          - 분모 `ss_n_trials`(90)은 **폐기 재시행 여유 상한**이지 설계 크기가 아니다.
            설계 크기는 스케줄 길이(54)다.
          - 분자 `_trial_idx` 는 warm-up 과 폐기 재시행까지 포함한 **총 시도 횟수**다.
            폐기된 trial 은 스케줄을 소비하지 않으므로(stationary_fsm 의 `_sched_pos`)
            시도 횟수와 완료 칸수가 벌어진다.
        `done_count` 에 `_total_episodes` 를 쓰던 것도 같은 종류의 오류였다 —
        `resume:=true` 인 평가 세션에서는 이전 수집 세션분까지 누적된 값이 찍힌다.
        """
        st = self._stationary
        if st is None:
            return None
        try:
            sched = st._schedule()
        except Exception:
            return None
        if not sched:
            return None

        total = len(sched)
        done = min(int(getattr(st, "_sched_pos", 0)), total)
        trial = int(getattr(st, "_trial_idx", 0))
        n_warm = int(self._p("ss_warmup_trials"))
        cond = getattr(st, "_condition", None) or "-"

        if bool(getattr(st, "_is_warmup", False)):
            # warm-up 은 스케줄을 소비하지 않고 분석에서도 빠진다 — 따로 표시한다.
            label = f"warm-up {trial}/{n_warm} · 조건 {cond}"
        else:
            blk = int(getattr(st, "_block_idx", -1))
            blk_s = f"blk {blk}/{total // st._schedule_block_size()} · " if blk > 0 else ""
            label = (f"{blk_s}조건 {cond} · 스케줄 {done}/{total}"
                     f" (시도 {trial})")
        return {"label": label, "done": done, "total": total,
                "remaining": max(total - done, 0), "cond": cond, "trial": trial,
                "warmup": bool(getattr(st, "_is_warmup", False)),
                "block": int(getattr(st, "_block_idx", -1)),
                "n_blocks": total // st._schedule_block_size(),
                "offsets": self._condition_start_offsets(cond)}

    def _condition_start_offsets(self, cond):
        """조건의 trial 시작 보정값 (모니터 표시용). 알 수 없으면 None.

        조작자가 화면에서 "지금 조건이 뭐고 어디서 출발하는지" 를 바로 봐야 한다 —
        08-07 에 조건 C 가 학습 분포 밖 지점에서 출발하는 것을 15 trial 돌린 뒤에야
        로그를 뒤져서 알았다.
        """
        st = self._stationary
        if st is None or not cond or cond == "-":
            return None
        try:
            return [round(float(v), 4) for v in st._condition_offsets(cond)]
        except Exception:
            return None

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
        sched_prog = None
        if self._stationary is not None:
            ui_state = self._stationary._state
            total = int(getattr(self._stationary, "_session_trials", 0) or 0)
            trial = int(self._stationary._trial_idx)
            ui_label = f"trial {trial}/{total}"
            sched_prog = self._schedule_progress()
            if sched_prog is not None:
                ui_label = sched_prog["label"]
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
        if sched_prog is not None:
            # 조작자가 매 trial 확인해야 하는 것 — 몇 번째인지, 어떤 조건인지, 어디서 출발하는지
            state.update(
                cond=sched_prog["cond"], trial=sched_prog["trial"],
                warmup=sched_prog["warmup"], block=sched_prog["block"],
                n_blocks=sched_prog["n_blocks"],
                cond_offsets=sched_prog["offsets"],
                sched_done=sched_prog["done"], sched_total=sched_prog["total"],
            )
        if self._stationary is not None:
            spec = self._stationary._melon_expected_spec()
            if spec is not None:
                state.update(
                    melon_load_id=spec.load_id,
                    melon_ids=list(spec.melon_ids),
                    melon_expected_mass_kg=spec.true_mass_kg,
                    melon_actual_ids=list(self._melon_load_ids),
                    melon_actual_mass_kg=self._true_mass_kg,
                    melon_load_segment=spec.load_segment,
                )
        # 다음 trial 을 기다리는 중인지 — 모니터가 크게 띄운다
        state["awaiting_operator"] = bool(
            self._stationary is not None and ui_state == "SS_WAIT_RETURN")
        # 배치/복귀 대기 중에만 목표 위치 안내 (stationary: 정면 4m)
        if self._stationary is not None and ui_state in (
                "SS_IDLE", "SS_WAIT_RETURN", "SS_DONE"):
            if sched_prog is not None:
                # 평가 세션: 진행도는 스케줄 소비량이다 (아래 _schedule_progress 참조).
                state.update(
                    target_d=float(self._p("ss_placement_target_dist_m")),
                    target_y=0.0,
                    target_idx=min(sched_prog["done"] + 1, sched_prog["total"]),
                    target_total=sched_prog["total"],
                    done_count=sched_prog["done"],
                    remaining=sched_prog["remaining"],
                )
            else:
                state.update(
                    target_d=float(self._p("ss_placement_target_dist_m")),
                    target_y=0.0,
                    target_idx=trial,
                    target_total=total,
                    # 수집 세션은 resume 시 _total_episodes 가 누적이라 세션 진행도가
                    # 아니다. trial 이 이 세션에서 시작한 횟수이므로 그쪽을 쓴다.
                    done_count=trial,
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

    def _lidar_ui_rows(self, tbl):
        """라이다 방 좌표(lidar_room 노드)의 실시간 상태를 패널에 덧붙인다.

        노드가 없으면 한 줄로 조용히 표시 — 마커 단독 운용을 방해하지 않는다.
        값은 /lidar_room/state 캐시(_lidar_last)에서 읽으므로 추가 비용이 없다.
        """
        tbl.add_section()
        lt = self._lidar_last
        if lt is None:
            tbl.add_row("라이다", "[dim]— (lidar_room 노드 미기동)[/]")
            return
        recv_t, d = lt
        age = self.get_clock().now().nanoseconds * 1e-9 - recv_t
        if age > 3.0:
            tbl.add_row("라이다", f"[red]● 끊김[/] (마지막 수신 {age:.0f}s 전)")
            return
        if len(d) < 6 or d[1] < 1.0:
            tbl.add_row("라이다", "[yellow]● 벽 추적 실패[/] (이번 창 무효)")
            return
        tbl.add_row("라이다", "[green]● 정상[/]")
        tbl.add_row("  x / y", f"{d[2]:+.3f} / {d[3]:+.3f} m  (벽 수직거리)")
        tbl.add_row("  yaw / d_lat", f"{d[4]:+.2f}°  /  {d[5]*100:+.2f} cm")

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

        self._lidar_ui_rows(tbl)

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

        self._lidar_ui_rows(tbl)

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
        lid = ""
        if self._lidar_last is not None:
            recv_t, d = self._lidar_last
            fresh = (self.get_clock().now().nanoseconds * 1e-9 - recv_t) < 3.0
            if fresh and len(d) >= 6 and d[1] >= 1.0:
                lid = f"  lidar d_lat {d[5]*100:+.2f}cm"
        txt = (f"  [cyan]EP_INIT[/] ep#{self._total_episodes}  "
               f"standstill {elapsed:.1f}/{duration:.1f}s  "
               f"frames {n_collected}/{min_f}  marker {det}{lid}"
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
            # 문턱 두 개를 나란히 찍는다 — 어느 쪽이 먼저인지가 이 줄에서 바로 보여야 한다.
            ("  learning starts",     f"buffer {self._learning_starts()} "
                                      f"(batch_size {self._p('batch_size')}, "
                                      f"learning_starts {self._p('learning_starts')})"),
            ("  policy acts from",    f"step {int(self._p('warmup_steps')) + 1}  "
                                      f"(warmup_steps {self._p('warmup_steps')})"),
            ("  warmup_episodes",     f"{self._p('warmup_episodes')}  (0=step기반)"),
            ("  updates_per_step",    f"{self._p('updates_per_step')}"),
            ("Training",    ""),
            ("  resume",              f"{self._p('resume')}"),
            ("  eval_mode",           f"{self._p('eval_mode')}"),
            # 어떤 정책이 실제로 로드됐는지 기동 배너에 남긴다 — 이게 없어서
            # "무작위 정책으로 평가" 를 세 세션 동안 못 봤다 (worklog 08-11 17:40)
            ("  loaded ckpt",         os.path.basename(
                getattr(self, "_eval_loaded_ckpt_path", "") or "(없음 — 학습 시작)")),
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
        # 배너를 다 찍은 뒤에 경고한다 — 위에서 찍으면 설정 더미에 묻힌다.
        self._warn_if_policy_acts_untrained()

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
            elif ch in ("d", "D"):
                node.on_discard_key()
            elif ch in ("n", "N"):
                node.on_new_session_key()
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
    # 멈춘 노드의 스택을 sudo 없이 뽑기 위한 트리거.
    #   kill -USR1 <pid>   → 모든 스레드의 파이썬 스택이 이 터미널 stderr 로 나온다
    # 2026-08-14 실기: LiDAR 제동 경로로 trial 2~3회를 마친 뒤 마커 검출 콜백만
    # 죽는데(노드는 파라미터 응답·FSM 동작 정상, 디버그 이미지만 0장) 어느 락에서
    # 잠기는지 밖에서 볼 방법이 없었다. py-spy 는 ptrace_scope=1 때문에 sudo 가 필요해
    # 운영 중에 붙이기 어렵다. 이 등록은 신호가 오기 전까지 아무 비용도 없다.
    import faulthandler
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)

    rclpy.init(args=args)
    stop = threading.Event()
    # 터미널 창을 닫으면 SIGHUP, service/외부 종료는 보통 SIGTERM 이다. 기본 handler 는
    # Python 을 즉시 끝내 `finally -> node.shutdown() -> _stop_rosbag()` 을 건너뛴다.
    # rosbag 은 별도 session(os.setsid)이라 부모만 죽으면 orphan 으로 남으므로, 두 신호를
    # main-loop 종료 요청으로 바꾼다. rosbag 시작보다 먼저 설치해 startup 창도 막는다.
    previous_handlers, shutdown_signal = install_graceful_shutdown_handlers(stop)
    node = None
    executor = None

    try:
        node = SACCalibratorNode()

        # MultiThreadedExecutor — IMU/marker/set_param 이 timer 콜백과 병렬 실행 가능
        # (ReentrantCallbackGroup 에 붙은 콜백만 실제로 병렬. default group 은 serial)
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)

        key_t = threading.Thread(target=_key_listener, args=(node, stop), daemon=True)
        key_t.start()

        while rclpy.ok() and not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        print("\n  Ctrl+C — saving checkpoint...")
        if node is not None:
            node.shutdown()
    finally:
        try:
            if shutdown_signal["signal"] is not None:
                print(f"\n  signal {shutdown_signal['signal']} — saving and stopping rosbag...")
            if node is not None:
                node.shutdown()
        finally:
            if executor is not None:
                executor.shutdown()
            if node is not None:
                node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            # cleanup 중 같은 신호가 다시 와도 즉시 사망하지 않게 가장 마지막에 복원한다.
            restore_signal_handlers(previous_handlers)
            sys.stdout.write("\033[?25h")
            print("\nSAC Calibrator ended.")


if __name__ == "__main__":
    main()
