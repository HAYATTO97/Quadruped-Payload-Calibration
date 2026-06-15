#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/common.py
센서 스냅샷, GPS 유틸, CSV 헤더, 횡편차 추적기

CSV_HEADER 는 calibration_test 와 동일해서 RL replay buffer 와 호환된다.
"""

import csv
import math
import os
import shutil
import threading
import time
from datetime import datetime
from typing import List, Optional

import numpy as np

from sensor_msgs.msg import Imu, JointState, NavSatFix
from nav_msgs.msg import Odometry

NAN = float("nan")
_N_JOINTS = 12  # V60: 4 legs x 3 joints


# ──────────────────────────────────────────────
# Utility Functions
# ──────────────────────────────────────────────

def quaternion_to_rpy_deg(x, y, z, w):
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def yaw_deg_to_quat(yaw_deg):
    yaw_rad = math.radians(yaw_deg)
    return (0.0, 0.0, math.sin(yaw_rad / 2.0), math.cos(yaw_rad / 2.0))


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    rlat1, rlat2 = math.radians(lat1), math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(rlat1) * math.cos(rlat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def dual_antenna_heading_deg(lat1, lon1, lat2, lon2):
    """gnss1=전방, gnss2=후방 → gnss2→gnss1 bearing (deg, 북=0 시계+)."""
    dlat = math.radians(lat1 - lat2)
    dlon = math.radians(lon1 - lon2)
    cos_ref = math.cos(math.radians((lat1 + lat2) / 2.0))
    dx_east = dlon * cos_ref
    dy_north = dlat
    return math.degrees(math.atan2(dx_east, dy_north))


def _fmt(v: float, prec: int = 4) -> str:
    return "" if math.isnan(v) else f"{v:.{prec}f}"


# ──────────────────────────────────────────────
# CSV Header (calibration_test 호환)
# ──────────────────────────────────────────────

CSV_HEADER: List[str] = [
    # meta (3)
    "timestamp", "event", "elapsed_sec",
    # IMU attitude (3)
    "roll_deg", "pitch_deg", "yaw_deg",
    # IMU angular velocity (3)
    "gyro_x", "gyro_y", "gyro_z",
    # body velocity (6) — /gx5/nav/odom twist
    "vx", "vy", "vz", "wx", "wy", "wz",
    # joint positions (12)
    "jp_0", "jp_1", "jp_2", "jp_3", "jp_4", "jp_5",
    "jp_6", "jp_7", "jp_8", "jp_9", "jp_10", "jp_11",
    # joint velocities (12)
    "jv_0", "jv_1", "jv_2", "jv_3", "jv_4", "jv_5",
    "jv_6", "jv_7", "jv_8", "jv_9", "jv_10", "jv_11",
    # parameters (3)
    "offset_x", "offset_y", "payload_mass",
    # action (3)
    "delta_x", "delta_y", "delta_mass",
    # odom lateral / reward (2)
    "d_lateral_odom", "reward",
    # odom ENU + headings (4)
    "odom_x", "odom_y", "gx5_heading_deg", "dual_ant_heading_deg",
    # body odom (4)
    "body_x", "body_y", "body_vx", "body_vy",
    # ZED visual odom (4)
    "zed_x", "zed_y", "zed_vx", "zed_vy",
    # GNSS1 (6)
    "gnss1_lat", "gnss1_lon", "gnss1_cov_e", "gnss1_cov_n",
    "gnss1_status", "d_lateral_gnss1",
    # GNSS2 (6)
    "gnss2_lat", "gnss2_lon", "gnss2_cov_e", "gnss2_cov_n",
    "gnss2_status", "d_lateral_gnss2",
    # memo (1)
    "detail",
]


# ──────────────────────────────────────────────
# Sensor Snapshots
# ──────────────────────────────────────────────

class ImuSnapshot:
    def __init__(self):
        self.roll = NAN; self.pitch = NAN; self.yaw = NAN
        self.gyro_x = NAN; self.gyro_y = NAN; self.gyro_z = NAN
        self._lock = threading.Lock()

    def update(self, msg: Imu):
        q = msg.orientation
        r, p, y = quaternion_to_rpy_deg(q.x, q.y, q.z, q.w)
        av = msg.angular_velocity
        with self._lock:
            self.roll, self.pitch, self.yaw = r, p, y
            self.gyro_x, self.gyro_y, self.gyro_z = av.x, av.y, av.z

    def get(self):
        with self._lock:
            return self.roll, self.pitch, self.yaw

    def get_full(self):
        with self._lock:
            return (self.roll, self.pitch, self.yaw,
                    self.gyro_x, self.gyro_y, self.gyro_z)


class OdomSnapshot:
    def __init__(self):
        self.x = NAN; self.y = NAN; self.yaw_deg = NAN
        self.vx = NAN; self.vy = NAN; self.vz = NAN
        self.wx = NAN; self.wy = NAN; self.wz = NAN
        self._lock = threading.Lock()

    def update(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tl = msg.twist.twist.linear
        ta = msg.twist.twist.angular
        _, _, yaw = quaternion_to_rpy_deg(q.x, q.y, q.z, q.w)
        with self._lock:
            self.x, self.y, self.yaw_deg = p.x, p.y, yaw
            self.vx, self.vy, self.vz = tl.x, tl.y, tl.z
            self.wx, self.wy, self.wz = ta.x, ta.y, ta.z

    def get(self):
        with self._lock:
            return self.x, self.y

    def get_heading(self):
        with self._lock:
            return self.yaw_deg

    def get_velocity(self):
        with self._lock:
            return self.vx, self.vy, self.vz, self.wx, self.wy, self.wz


class GnssFixSnapshot:
    STATUS_NO_FIX = -1

    def __init__(self):
        self.lat = NAN; self.lon = NAN
        self.cov_ee = NAN; self.cov_nn = NAN
        self.status = -1
        self._lock = threading.Lock()

    def update(self, msg: NavSatFix):
        cov = msg.position_covariance
        with self._lock:
            self.lat, self.lon = msg.latitude, msg.longitude
            self.cov_ee, self.cov_nn = cov[0], cov[4]
            self.status = msg.status.status

    def get(self):
        with self._lock:
            return self.lat, self.lon

    def get_cov(self):
        with self._lock:
            return self.cov_ee, self.cov_nn

    def get_status(self):
        with self._lock:
            return self.status


class JointStateSnapshot:
    def __init__(self, n_joints: int = _N_JOINTS):
        self._n = n_joints
        self.positions: List[float] = [NAN] * n_joints
        self.velocities: List[float] = [NAN] * n_joints
        self._lock = threading.Lock()

    def update(self, msg: JointState):
        n = self._n
        with self._lock:
            if msg.position:
                self.positions = [msg.position[i] if i < len(msg.position) else NAN
                                  for i in range(n)]
            if msg.velocity:
                self.velocities = [msg.velocity[i] if i < len(msg.velocity) else NAN
                                   for i in range(n)]

    def get(self):
        with self._lock:
            return list(self.positions), list(self.velocities)


# ──────────────────────────────────────────────
# Lateral Deviation Trackers
# ──────────────────────────────────────────────

class OdomLateralTracker:
    """ENU 로컬 좌표(m) 와 heading 을 기준으로 한 횡편차."""

    def __init__(self):
        self._ref_x = NAN; self._ref_y = NAN
        self._heading_rad = NAN
        self._initialized = False
        self._history: List[float] = []

    def set_reference(self, x: float, y: float, heading_deg: float):
        if math.isnan(x) or math.isnan(y) or math.isnan(heading_deg):
            return
        self._ref_x, self._ref_y = x, y
        self._heading_rad = math.radians(heading_deg)
        self._initialized = True
        self._history.clear()

    def compute(self, x: float, y: float) -> float:
        if not self._initialized or math.isnan(x) or math.isnan(y):
            return NAN
        dx, dy = x - self._ref_x, y - self._ref_y
        d_lat = dx * math.cos(self._heading_rad) - dy * math.sin(self._heading_rad)
        self._history.append(d_lat)
        return d_lat

    def get_stats(self):
        if not self._history:
            return NAN, NAN, NAN
        abs_vals = [abs(v) for v in self._history]
        return sum(abs_vals) / len(abs_vals), max(abs_vals), self._history[-1]

    def reset(self):
        self._initialized = False
        self._history.clear()


class GpsLateralTracker:
    """WGS84 위경도(deg) 와 heading 을 기준으로 한 횡편차."""

    def __init__(self):
        self._ref_lat = NAN; self._ref_lon = NAN
        self._heading_rad = NAN
        self._initialized = False
        self._history: List[float] = []

    def set_reference(self, lat: float, lon: float, heading_deg: float):
        if math.isnan(lat) or math.isnan(lon) or math.isnan(heading_deg):
            return
        self._ref_lat, self._ref_lon = lat, lon
        self._heading_rad = math.radians(heading_deg)
        self._initialized = True
        self._history.clear()

    def compute(self, lat: float, lon: float) -> float:
        if not self._initialized or math.isnan(lat) or math.isnan(lon):
            return NAN
        R = 6371000.0
        dlat = math.radians(lat - self._ref_lat)
        dlon = math.radians(lon - self._ref_lon)
        dx_east = R * dlon * math.cos(math.radians(self._ref_lat))
        dy_north = R * dlat
        d_lat = dx_east * math.cos(self._heading_rad) - dy_north * math.sin(self._heading_rad)
        self._history.append(d_lat)
        return d_lat

    def get_stats(self):
        if not self._history:
            return NAN, NAN, NAN
        abs_vals = [abs(v) for v in self._history]
        return sum(abs_vals) / len(abs_vals), max(abs_vals), self._history[-1]

    def reset(self):
        self._initialized = False
        self._history.clear()


# ──────────────────────────────────────────────
# CSV Writer (간단 래퍼)
# ──────────────────────────────────────────────

class CSVWriter:
    """Thread-safe CSV writer with CSV_HEADER."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._file = open(path, "w", newline="")
        self._writer = csv.writer(self._file)
        self._writer.writerow(CSV_HEADER)
        self._lock = threading.Lock()
        self.start_time = time.time()
        self.row_count = 0

    def write_row(self, row: list):
        with self._lock:
            self._writer.writerow(row)
            self._file.flush()
            self.row_count += 1

    def close(self):
        self._file.close()


# ──────────────────────────────────────────────
# Step-level Raw Transition Logger (offline 재학습용)
# ──────────────────────────────────────────────

class StepTransitionLogger:
    """SAC buffer 와 별개로 raw (obs, action, reward, next_obs) 를 저장한다.

    용도:
      - history_k 변경(3→5→...) 시 오프라인으로 재구성
      - 다른 off-policy / offline RL (TD3, IQL, CQL, AWAC, ...) 적용
      - reward 재설계 후 재계산 (d_lateral 원본을 보존하므로 가능)

    에피소드 동안 메모리에 쌓아두고 `flush_episode()` 에서 npz 로 누적 저장한다
    (기존 파일이 있으면 concatenate 해서 다시 쓴다).
    """

    _ARRAY_FIELDS = ("prev_obs", "action", "next_obs")
    _FLOAT_FIELDS = ("reward", "d_lateral",
                     "offset_x", "offset_y", "payload_mass")
    _INT_FIELDS = ("ep_id", "step_idx")
    _BOOL_FIELDS = ("terminal", "truncated", "success")

    def __init__(self, path: str, obs_dim: int = 32, action_dim: int = 3):
        self.path = path
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self._buf: List[dict] = []
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    def push(self, *, ep_id: int, step_idx: int,
             prev_obs, action, reward: float, next_obs,
             d_lateral: float, terminal: bool, truncated: bool,
             success: bool, offset_x: float, offset_y: float,
             payload_mass: float, timestamp: Optional[float] = None) -> None:
        if timestamp is None:
            timestamp = time.time()
        self._buf.append({
            "ep_id": int(ep_id),
            "step_idx": int(step_idx),
            "prev_obs": np.asarray(prev_obs, dtype=np.float32),
            "action": np.asarray(action, dtype=np.float32),
            "reward": float(reward),
            "next_obs": np.asarray(next_obs, dtype=np.float32),
            "d_lateral": float(d_lateral),
            "terminal": bool(terminal),
            "truncated": bool(truncated),
            "success": bool(success),
            "offset_x": float(offset_x),
            "offset_y": float(offset_y),
            "payload_mass": float(payload_mass),
            "timestamp": float(timestamp),
            "end_reason": "",
        })

    def flush_episode(self, end_reason: str = "") -> int:
        """현재 buffer 를 npz 에 이어 붙여 저장한다. 반환: 새로 저장된 row 수."""
        if not self._buf:
            return 0
        if end_reason:
            self._buf[-1]["end_reason"] = end_reason

        batch = self._buf
        self._buf = []

        arrays: dict = {}
        for k in self._ARRAY_FIELDS:
            arrays[k] = np.stack([t[k] for t in batch]).astype(np.float32)
        for k in self._FLOAT_FIELDS:
            arrays[k] = np.asarray([t[k] for t in batch], dtype=np.float32)
        for k in self._INT_FIELDS:
            arrays[k] = np.asarray([t[k] for t in batch], dtype=np.int32)
        for k in self._BOOL_FIELDS:
            arrays[k] = np.asarray([t[k] for t in batch], dtype=np.bool_)
        arrays["timestamp"] = np.asarray(
            [t["timestamp"] for t in batch], dtype=np.float64)
        arrays["end_reason"] = np.asarray(
            [t["end_reason"] for t in batch], dtype="<U32")

        if os.path.exists(self.path):
            try:
                with np.load(self.path, allow_pickle=False) as old:
                    for k in list(arrays.keys()):
                        if k in old.files:
                            arrays[k] = np.concatenate(
                                [old[k], arrays[k]], axis=0)
            except Exception:
                # 기존 파일이 손상됐으면 덮어쓰지 않고 백업으로 옮긴다
                shutil.move(self.path, self.path + ".corrupt")

        np.savez_compressed(self.path, **arrays)
        return len(batch)

    def abort_episode(self) -> int:
        """에피소드를 무효 처리하고 현재 버퍼를 버린다. 반환: 버린 row 수."""
        n = len(self._buf)
        self._buf = []
        return n

    @property
    def pending(self) -> int:
        return len(self._buf)
