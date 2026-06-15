#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/marker_tracker.py

Reference-line 기반 AprilTag 마커 추적기 (실내 RL 학습 전용).

동작:
  1. 에피소드 시작 시 정지 상태에서 N 프레임 수집 → 평균 → 기준선 (p0, h0) 고정
  2. 에피소드 진행 중 프레임마다 현재 위치 p_t 측정
  3. d_lateral = cross2d(h0, p_t - p0)  (signed 수직 거리, 마커 frame)
  4. forward_dist = dot(h0, p_t - p0)   (기준선 따라 전진 거리)

좌표 규약 (pupil_apriltags):
  - point_cam = R @ point_marker + t
  - 카메라 위치 (marker frame): p = -R.T @ t
  - 카메라 forward (marker frame): h = R.T @ [0,0,1] = R[2, :]  (3번째 행)

마커 배치 가정: 마커는 수직면에 부착, +x = 수평 lateral, +y = 상방, +z = 마커 앞(로봇 쪽).
2D 계산은 x-z 평면.

프레임 단위 raw 로깅:
  모든 검출 프레임의 raw R, t + 계산된 position/heading 을 버퍼에 저장.
  에피소드 종료 시 CSV 로 flush.
"""

import math
import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


NAN = float("nan")


def _cross2d(a: np.ndarray, b: np.ndarray) -> float:
    """2D signed cross product: a × b = a[0]*b[1] - a[1]*b[0]."""
    return float(a[0] * b[1] - a[1] * b[0])


@dataclass
class MarkerFrameRecord:
    """프레임 단위 raw 로깅 레코드."""
    timestamp: float
    episode_id: int
    phase: str                 # "init" / "step" / "idle" / "between"
    step_idx: int              # -1 if not in step
    frame_idx_in_phase: int
    marker_detected: bool
    tvec: Tuple[float, float, float]     # camera→marker translation (camera frame)
    rvec: Tuple[float, float, float]     # rotation vector (camera frame)
    robot_pos_marker: Tuple[float, float, float]   # -R.T @ t (marker frame)
    robot_heading_marker: Tuple[float, float, float]  # R[2, :] (marker forward in marker frame)
    d_lateral_raw: float       # 기준선 대비 횡편차 (ref set 전에는 NAN)
    distance_to_marker: float  # |t| (m)
    used_in_average: bool      # init/step 평균에 사용됐는지


class MarkerReferenceLineTracker:
    """
    Reference-line 기반 마커 추적기.

    에피소드 lifecycle:
      reset() → start_collecting("init") → N 프레임 update() → finalize_reference_line()
        → start_collecting("step") per step → get_step_d_lateral() → ...
      end_episode() → flush CSV

    Thread-safe.
    """

    def __init__(self, detection_max_age_sec: float = 1.0):
        self._lock = threading.Lock()
        self._detection_max_age_sec = detection_max_age_sec

        # 최신 single-frame detection (idle 표시용)
        self._last_detection_time = 0.0
        self._last_tvec = np.array([NAN, NAN, NAN])
        self._last_rvec = np.array([NAN, NAN, NAN])
        self._last_pos_marker = np.array([NAN, NAN, NAN])
        self._last_heading_marker = np.array([NAN, NAN, NAN])
        self._last_distance = NAN

        # 기준선 (marker frame, 2D x-z)
        self._ref_set = False
        self._ref_p0 = np.array([NAN, NAN])           # 2D (x, z)
        self._ref_h0 = np.array([NAN, NAN])           # unit vector 2D
        self._ref_p0_full = np.array([NAN, NAN, NAN]) # 3D (시각화용)
        self._ref_h0_full = np.array([NAN, NAN, NAN]) # 3D (시각화용)

        # 수집 버퍼 (init / step phase 동안)
        self._collecting = False
        self._collect_phase = ""     # "init" / "step"
        self._collect_step_idx = -1
        self._collect_pos_list: List[np.ndarray] = []      # 3D robot pos in marker frame
        self._collect_heading_list: List[np.ndarray] = []  # 3D robot heading in marker frame

        # 에피소드 컨텍스트
        self._episode_id = 0
        self._current_phase = "idle"
        self._current_step_idx = -1
        self._frame_idx_in_phase = 0

        # 프레임 로그 (raw 데이터, episode 종료 시 flush)
        self._frame_log: List[MarkerFrameRecord] = []

    # ════════════════════════════════════════════
    # Detection update (marker_img_cb 에서 호출)
    # ════════════════════════════════════════════

    def update(self, pose_R, pose_t, timestamp: float):
        """
        AprilTag 검출 결과 수신. pose_R(3x3), pose_t(3,) — pupil_apriltags 원본.

        저장 + collecting 중이면 버퍼에 추가 + 로그 추가.
        """
        R = np.asarray(pose_R, dtype=np.float64)
        t = np.asarray(pose_t, dtype=np.float64).flatten()

        # robot (camera) position in marker frame
        pos_marker = -R.T @ t
        # robot forward direction in marker frame (camera +z axis transformed)
        heading_marker = R.T @ np.array([0.0, 0.0, 1.0])
        distance = float(np.linalg.norm(t))

        # rvec from R (approximate — used for logging only)
        try:
            import cv2 as _cv2
            rvec, _ = _cv2.Rodrigues(R)
            rvec = rvec.flatten()
        except Exception:
            rvec = np.array([NAN, NAN, NAN])

        with self._lock:
            self._last_detection_time = timestamp
            self._last_tvec = t.copy()
            self._last_rvec = rvec
            self._last_pos_marker = pos_marker.copy()
            self._last_heading_marker = heading_marker.copy()
            self._last_distance = distance

            # d_lateral 순간값 (기준선 있으면 계산)
            d_lat_raw = NAN
            if self._ref_set:
                d_lat_raw = self._compute_d_lateral_xz(pos_marker)

            used_in_avg = False
            if self._collecting:
                self._collect_pos_list.append(pos_marker.copy())
                self._collect_heading_list.append(heading_marker.copy())
                used_in_avg = True

            # Frame log 추가
            self._frame_log.append(MarkerFrameRecord(
                timestamp=timestamp,
                episode_id=self._episode_id,
                phase=self._current_phase,
                step_idx=self._current_step_idx,
                frame_idx_in_phase=self._frame_idx_in_phase,
                marker_detected=True,
                tvec=tuple(t.tolist()),
                rvec=tuple(rvec.tolist()),
                robot_pos_marker=tuple(pos_marker.tolist()),
                robot_heading_marker=tuple(heading_marker.tolist()),
                d_lateral_raw=d_lat_raw,
                distance_to_marker=distance,
                used_in_average=used_in_avg,
            ))
            self._frame_idx_in_phase += 1

    def note_missed_detection(self, timestamp: float):
        """검출 실패 프레임도 로그에 기록 (주기적으로 호출, 선택)."""
        with self._lock:
            self._frame_log.append(MarkerFrameRecord(
                timestamp=timestamp,
                episode_id=self._episode_id,
                phase=self._current_phase,
                step_idx=self._current_step_idx,
                frame_idx_in_phase=self._frame_idx_in_phase,
                marker_detected=False,
                tvec=(NAN, NAN, NAN),
                rvec=(NAN, NAN, NAN),
                robot_pos_marker=(NAN, NAN, NAN),
                robot_heading_marker=(NAN, NAN, NAN),
                d_lateral_raw=NAN,
                distance_to_marker=NAN,
                used_in_average=False,
            ))
            self._frame_idx_in_phase += 1

    # ════════════════════════════════════════════
    # Realtime query (idle 로그용)
    # ════════════════════════════════════════════

    def get_live_status(self) -> dict:
        """
        IDLE/INIT/RUNNING 중 터미널에 표시할 실시간 정보.

        Returns dict with:
          detected: bool
          age_sec: float     (마지막 검출로부터 경과 시간)
          distance_m: float
          pos_marker: (x, y, z)
          heading_marker: (x, y, z)
          yaw_marker_deg: float   (마커 frame 에서 로봇의 yaw, atan2(h_x, h_z))
          consec_frames: int       (연속 유효 프레임 수 — 간단히 frame_log 끝쪽 카운트)
        """
        with self._lock:
            now = time.time()
            age = now - self._last_detection_time if self._last_detection_time > 0 else float("inf")
            detected = age <= self._detection_max_age_sec

            # yaw = 마커 frame 에서 카메라 전방 방향의 각도 (horizontal)
            # 실측: 로봇이 마커 정면일 때 h ≈ [0, 0, +1] (robot pos 가 -z 쪽)
            # atan2(hx, hz) 로 "마커 정면으로부터 몇 도 기울어졌나" 계산 (0° = 정면)
            hx = self._last_heading_marker[0]
            hz = self._last_heading_marker[2]
            yaw_deg = NAN
            if not (math.isnan(hx) or math.isnan(hz)):
                yaw_deg = math.degrees(math.atan2(hx, hz))

            return {
                "detected": detected,
                "age_sec": age,
                "distance_m": self._last_distance,
                "pos_marker": tuple(self._last_pos_marker.tolist()),
                "heading_marker": tuple(self._last_heading_marker.tolist()),
                "yaw_marker_deg": yaw_deg,
            }

    # ════════════════════════════════════════════
    # Reference line lifecycle
    # ════════════════════════════════════════════

    def reset_for_new_episode(self, episode_id: int):
        """에피소드 시작 전 리셋. 기준선/버퍼/phase 초기화."""
        with self._lock:
            self._episode_id = episode_id
            self._ref_set = False
            self._ref_p0 = np.array([NAN, NAN])
            self._ref_h0 = np.array([NAN, NAN])
            self._collecting = False
            self._collect_pos_list.clear()
            self._collect_heading_list.clear()
            self._current_phase = "between"
            self._current_step_idx = -1
            self._frame_idx_in_phase = 0

    def start_collecting(self, phase: str, step_idx: int = -1):
        """특정 phase 동안 frame 을 평균 버퍼에 모으기 시작.

        phase: "init" (기준선 설정용) / "step" (per-step d_lateral 평균)
        """
        with self._lock:
            self._collecting = True
            self._collect_phase = phase
            self._collect_step_idx = step_idx
            self._collect_pos_list.clear()
            self._collect_heading_list.clear()
            self._current_phase = phase
            self._current_step_idx = step_idx
            self._frame_idx_in_phase = 0

    def stop_collecting(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int]:
        """
        수집 종료 및 평균 반환.

        Returns:
          avg_pos: 3D position (marker frame)  or None if no frames
          avg_heading: 3D heading (unit)        or None if no frames
          n_used: 평균에 사용된 프레임 수 (outlier rejection 후)
        """
        with self._lock:
            self._collecting = False
            # phase 를 "between" 으로 reset — 다음 start_collecting 또는
            # reset_for_new_episode 가 호출될 때까지 logging 이 forward 로
            # stuck 되지 않도록 (forward block 길이 분석 정확도 확보).
            self._current_phase = "between"
            self._frame_idx_in_phase = 0
            if len(self._collect_pos_list) == 0:
                return None, None, 0

            pos_arr = np.stack(self._collect_pos_list, axis=0)      # (N, 3)
            hdg_arr = np.stack(self._collect_heading_list, axis=0)  # (N, 3)

            # Outlier rejection: median 기준 3σ (position 기준)
            med = np.median(pos_arr, axis=0)
            dev = np.linalg.norm(pos_arr - med, axis=1)
            mad = np.median(dev) + 1e-6
            mask = dev < (3.0 * mad * 1.4826)  # 1.4826 ≈ Gaussian σ/MAD
            if mask.sum() < max(3, len(pos_arr) // 2):
                # 과도하게 제외되면 전체 사용
                mask = np.ones(len(pos_arr), dtype=bool)

            avg_pos = pos_arr[mask].mean(axis=0)
            avg_hdg = hdg_arr[mask].mean(axis=0)
            # Heading 정규화 (mean 후 길이 복구)
            norm = np.linalg.norm(avg_hdg)
            if norm > 1e-6:
                avg_hdg = avg_hdg / norm

            return avg_pos, avg_hdg, int(mask.sum())

    def finalize_reference_line(self) -> bool:
        """
        init phase 수집 종료 + 기준선 고정.

        Returns:
          success: bool — 기준선 설정 성공 여부
        """
        avg_pos, avg_hdg, n_used = self.stop_collecting()
        if avg_pos is None or n_used < 3:
            return False

        with self._lock:
            self._ref_p0_full = avg_pos
            self._ref_h0_full = avg_hdg
            # 2D (x-z 평면) 추출 + 정규화
            p0_xz = np.array([avg_pos[0], avg_pos[2]])
            h0_xz = np.array([avg_hdg[0], avg_hdg[2]])
            norm = np.linalg.norm(h0_xz)
            if norm < 1e-4:
                return False
            h0_xz = h0_xz / norm
            self._ref_p0 = p0_xz
            self._ref_h0 = h0_xz
            self._ref_set = True
            return True

    def has_reference(self) -> bool:
        with self._lock:
            return self._ref_set

    def get_reference(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(p0_3d, h0_3d) — 시각화용 3D 기준선. 미설정 시 (None, None)."""
        with self._lock:
            if not self._ref_set:
                return None, None
            return self._ref_p0_full.copy(), self._ref_h0_full.copy()

    def get_reference_init_frames(self) -> int:
        """init phase 에서 수집된 프레임 수 (실시간 progress 용)."""
        with self._lock:
            if self._collecting and self._collect_phase == "init":
                return len(self._collect_pos_list)
            return 0

    # ════════════════════════════════════════════
    # Per-step d_lateral
    # ════════════════════════════════════════════

    def _compute_d_lateral_xz(self, pos_marker_3d: np.ndarray) -> float:
        """주어진 position (3D, marker frame) 에서 기준선 대비 d_lateral (2D x-z)."""
        if not self._ref_set:
            return NAN
        p_xz = np.array([pos_marker_3d[0], pos_marker_3d[2]])
        v = p_xz - self._ref_p0
        return _cross2d(self._ref_h0, v)

    def _compute_forward_xz(self, pos_marker_3d: np.ndarray) -> float:
        """주어진 position 에서 기준선 따라 전진 거리 (2D x-z)."""
        if not self._ref_set:
            return NAN
        p_xz = np.array([pos_marker_3d[0], pos_marker_3d[2]])
        v = p_xz - self._ref_p0
        return float(np.dot(self._ref_h0, v))

    def get_step_stats(self) -> Tuple[float, float, float, int]:
        """
        step 수집 종료 + 평균 기반 (d_lateral, forward_dist, distance_to_marker, n_used).
        stop_collecting() 호출하므로 collect 상태는 리셋됨.

        마커 미검출로 수집 실패 시 (NAN, NAN, NAN, 0).
        """
        avg_pos, _, n_used = self.stop_collecting()
        if avg_pos is None:
            return NAN, NAN, NAN, 0
        d_lat = self._compute_d_lateral_xz(avg_pos)
        fwd = self._compute_forward_xz(avg_pos)
        dist = float(np.linalg.norm(avg_pos))
        return d_lat, fwd, dist, n_used

    def get_current_forward_dist(self) -> float:
        """수집 없이 현재 최신 프레임 기준의 전진 거리 (기준선 따라). 미설정 시 NAN."""
        with self._lock:
            if not self._ref_set:
                return NAN
            age = time.time() - self._last_detection_time
            if age > self._detection_max_age_sec:
                return NAN
            pos = self._last_pos_marker
            return self._compute_forward_xz(pos)

    def get_current_distance_to_marker(self) -> float:
        """최신 검출 프레임에서 로봇→마커 Euclidean 거리 (m). 미검출 시 NAN."""
        with self._lock:
            age = time.time() - self._last_detection_time
            if age > self._detection_max_age_sec:
                return NAN
            pos = self._last_pos_marker
            if np.any(np.isnan(pos)):
                return NAN
            return float(np.linalg.norm(pos))

    def get_current_d_lateral(self) -> float:
        """최신 검출 프레임 기준 d_lateral (기준선 대비 signed 횡편차, m).
        ref 미설정 / 미검출 / 너무 오래된 검출 시 NAN."""
        with self._lock:
            if not self._ref_set:
                return NAN
            age = time.time() - self._last_detection_time
            if age > self._detection_max_age_sec:
                return NAN
            pos = self._last_pos_marker
            if np.any(np.isnan(pos)):
                return NAN
            return self._compute_d_lateral_xz(pos)

    def get_detection_age(self) -> float:
        """최근 검출로부터 경과 시간 (초). 검출 없으면 매우 큰 값."""
        with self._lock:
            if self._last_detection_time <= 0.0:
                return 1e9
            return time.time() - self._last_detection_time

    def get_last_valid_snapshot(self) -> dict:
        """마지막 *유효 검출* 시점의 상태 — age 게이트 없음 (lost 사후 분석용).

        get_current_* 계열과 달리 검출이 끊긴 뒤에도 마지막 값을 반환한다.
        검출 이력이 전혀 없으면 전부 NaN.

        Returns dict: d_lateral, distance_m, yaw_deg, age_sec
        """
        with self._lock:
            age = (time.time() - self._last_detection_time
                   if self._last_detection_time > 0 else NAN)
            d_lat = NAN
            if self._ref_set and not np.any(np.isnan(self._last_pos_marker)):
                d_lat = self._compute_d_lateral_xz(self._last_pos_marker)
            hx = self._last_heading_marker[0]
            hz = self._last_heading_marker[2]
            yaw_deg = NAN
            if not (math.isnan(hx) or math.isnan(hz)):
                yaw_deg = math.degrees(math.atan2(hx, hz))
            return {
                "d_lateral": d_lat,
                "distance_m": self._last_distance,
                "yaw_deg": yaw_deg,
                "age_sec": age,
            }

    def get_forward_phase_stats(self) -> Tuple[float, float, float, float, int]:
        """전진 phase 종료 + frame-level RMS 기반 통계.

        Returns:
            d_lat_mean: 평균 |d_lateral|
            d_lat_rms:  sqrt(mean(d_lateral²))
            fwd_mean:   평균 forward 거리 (수집 구간)
            dist_mean:  평균 마커 거리
            n_used:     사용된 프레임 수

        실패 (미검출) 시 (NAN, NAN, NAN, NAN, 0).
        """
        with self._lock:
            self._collecting = False
            if not self._ref_set or len(self._collect_pos_list) == 0:
                self._collect_pos_list.clear()
                self._collect_heading_list.clear()
                return NAN, NAN, NAN, NAN, 0
            pos_arr = np.stack(self._collect_pos_list, axis=0)

        d_lats = np.array([self._compute_d_lateral_xz(p) for p in pos_arr])
        fwds = np.array([self._compute_forward_xz(p) for p in pos_arr])
        dists = np.linalg.norm(pos_arr, axis=1)

        valid = ~np.isnan(d_lats)
        n = int(valid.sum())
        if n == 0:
            with self._lock:
                self._collect_pos_list.clear()
                self._collect_heading_list.clear()
            return NAN, NAN, NAN, NAN, 0

        d_lat_mean = float(np.mean(np.abs(d_lats[valid])))
        d_lat_rms = float(np.sqrt(np.mean(d_lats[valid] ** 2)))
        fwd_mean = float(np.mean(fwds[valid]))
        dist_mean = float(np.mean(dists[valid]))

        with self._lock:
            self._collect_pos_list.clear()
            self._collect_heading_list.clear()
        return d_lat_mean, d_lat_rms, fwd_mean, dist_mean, n

    # ════════════════════════════════════════════
    # Frame log
    # ════════════════════════════════════════════

    def flush_frame_log(self, csv_path: str, append: bool = True) -> int:
        """
        수집된 프레임 로그를 CSV 에 저장. 저장 후 내부 버퍼 비움.

        Returns: 기록된 row 수.
        """
        import csv
        import os
        with self._lock:
            log = self._frame_log
            self._frame_log = []

        if not log:
            return 0

        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        file_exists = os.path.exists(csv_path)
        mode = "a" if (append and file_exists) else "w"

        header = [
            "timestamp", "episode_id", "phase", "step_idx", "frame_idx_in_phase",
            "marker_detected",
            "tvec_x", "tvec_y", "tvec_z",
            "rvec_x", "rvec_y", "rvec_z",
            "robot_pos_marker_x", "robot_pos_marker_y", "robot_pos_marker_z",
            "robot_heading_marker_x", "robot_heading_marker_y", "robot_heading_marker_z",
            "d_lateral_raw", "distance_to_marker", "used_in_average",
        ]
        with open(csv_path, mode, newline="") as f:
            w = csv.writer(f)
            if mode == "w":
                w.writerow(header)
            for rec in log:
                w.writerow([
                    f"{rec.timestamp:.6f}", rec.episode_id, rec.phase,
                    rec.step_idx, rec.frame_idx_in_phase,
                    int(rec.marker_detected),
                    *[f"{v:.6f}" if not math.isnan(v) else "" for v in rec.tvec],
                    *[f"{v:.6f}" if not math.isnan(v) else "" for v in rec.rvec],
                    *[f"{v:.6f}" if not math.isnan(v) else "" for v in rec.robot_pos_marker],
                    *[f"{v:.6f}" if not math.isnan(v) else "" for v in rec.robot_heading_marker],
                    f"{rec.d_lateral_raw:.6f}" if not math.isnan(rec.d_lateral_raw) else "",
                    f"{rec.distance_to_marker:.6f}" if not math.isnan(rec.distance_to_marker) else "",
                    int(rec.used_in_average),
                ])
        return len(log)
