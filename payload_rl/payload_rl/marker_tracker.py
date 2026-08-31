#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/marker_tracker.py

Reference-line 기반 AprilTag 마커 추적기 (실내 RL 학습 전용).

동작:
  1. 에피소드 시작 시 정지 상태에서 N 프레임 모아 평균 내 기준선 (p0, h0) 고정
  2. 에피소드 진행 중 프레임마다 현재 위치 p_t 측정
  3. d_lateral = cross2d(h0, p_t - p0)  (signed 수직 거리, 마커 frame)
  4. forward_dist = dot(h0, p_t - p0)   (기준선 따라 전진 거리)

좌표 규약 (pupil_apriltags):
  - point_cam = R @ point_marker + t
  - 카메라 위치 (marker frame): p = -R.T @ t
  - 카메라 forward (marker frame): h = R.T @ [0,0,1] = R[2, :]  (3번째 행)

마커 배치: 마커는 수직면에 부착되고 +x = 수평 lateral, +y = 상방.
2D 계산은 x-z 평면에서 한다.

**+z 는 마커 뒤(벽 안쪽, 로봇 반대편)를 향한다** — 2026-08-04 실측 확인. 4.25m 배치에서
기준점이 `(+0.004, +0.383, -4.239)`, 카메라 forward 가 `(-0.008, +0.014, +0.9999)` 로
나온다. 즉 카메라는 z<0 에 있고 forward 는 +z 쪽(마커를 향한다). 예전 주석은 "+z = 로봇 쪽"
이라고 적혀 있었는데 반대였다. 계산은 x-z 평면 cross product 라 자기 일관적이어서 동작에는
영향이 없었지만, **d_lateral 의 부호를 이 주석으로 추론하면 뒤집힌다.**
정면 대비 yaw 는 `atan2(h[0], h[2])` 다 (위 실측값으로 -0.45°).

프레임 단위 raw 로깅:
  검출된 모든 프레임의 raw R, t 와 계산된 position/heading 을 버퍼에 모아두고
  에피소드 종료 시 CSV 로 flush 한다.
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

    에피소드 흐름:
      reset() → start_collecting("init") → N 프레임 update() → finalize_reference_line()
        → step 마다 start_collecting("step") → get_step_d_lateral() → ...
      end_episode() → flush CSV

    Thread-safe.
    """

    def __init__(self, detection_max_age_sec: float = 1.0):
        self._lock = threading.Lock()
        self._detection_max_age_sec = detection_max_age_sec

        # 최신 단일 프레임 detection (idle 표시용)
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
        AprilTag 검출 결과를 받는다. pose_R(3x3), pose_t(3,) 는 pupil_apriltags 원본.

        최신값으로 저장하고, collecting 중이면 버퍼에도 넣은 뒤 로그를 남긴다.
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

            # d_lateral 순간값 (기준선이 있으면 계산)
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
        """검출 실패 프레임도 로그에 남긴다 (주기적 호출, 선택사항)."""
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
          consec_frames: int       (연속 유효 프레임 수, frame_log 끝쪽을 센 값)
        """
        with self._lock:
            now = time.time()
            age = now - self._last_detection_time if self._last_detection_time > 0 else float("inf")
            detected = age <= self._detection_max_age_sec

            # yaw 는 마커 frame 에서 카메라 전방 방향의 수평 각도.
            # 실측상 로봇이 마커 정면이면 h ≈ [0, 0, +1] (robot pos 는 -z 쪽).
            # atan2(hx, hz) 로 마커 정면 기준 몇 도 기울었는지 구한다 (0° = 정면).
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
        """에피소드 시작 전 리셋. 기준선, 버퍼, phase 를 초기화한다."""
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
        """특정 phase 동안 frame 을 평균 버퍼에 모으기 시작한다.

        phase: "init" (기준선 설정용) / "step" (step 별 d_lateral 평균)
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
        수집을 끝내고 평균을 반환한다.

        Returns:
          avg_pos: 3D position (marker frame)  or None if no frames
          avg_heading: 3D heading (unit)        or None if no frames
          n_used: 평균에 사용된 프레임 수 (outlier rejection 적용 후)
        """
        with self._lock:
            self._collecting = False
            # phase 를 "between" 으로 되돌린다. 다음 start_collecting 이나
            # reset_for_new_episode 가 불릴 때까지 logging 이 forward 에
            # 머물지 않게 해서 forward block 길이 분석 정확도를 지킨다.
            self._current_phase = "between"
            self._frame_idx_in_phase = 0
            if len(self._collect_pos_list) == 0:
                return None, None, 0

            pos_arr = np.stack(self._collect_pos_list, axis=0)      # (N, 3)
            hdg_arr = np.stack(self._collect_heading_list, axis=0)  # (N, 3)

            # Outlier rejection: position 의 median 기준 3σ
            med = np.median(pos_arr, axis=0)
            dev = np.linalg.norm(pos_arr - med, axis=1)
            mad = np.median(dev) + 1e-6
            mask = dev < (3.0 * mad * 1.4826)  # 1.4826 ≈ Gaussian σ/MAD
            if mask.sum() < max(3, len(pos_arr) // 2):
                # 너무 많이 잘려나가면 그냥 전체를 쓴다
                mask = np.ones(len(pos_arr), dtype=bool)

            avg_pos = pos_arr[mask].mean(axis=0)
            avg_hdg = hdg_arr[mask].mean(axis=0)
            # 평균 낸 heading 의 길이를 다시 1 로 정규화
            norm = np.linalg.norm(avg_hdg)
            if norm > 1e-6:
                avg_hdg = avg_hdg / norm

            return avg_pos, avg_hdg, int(mask.sum())

    def finalize_reference_line(self) -> bool:
        """
        init phase 수집을 끝내고 기준선을 고정한다.

        Returns:
          success: bool — 기준선 설정 성공 여부
        """
        avg_pos, avg_hdg, n_used = self.stop_collecting()
        if avg_pos is None or n_used < 3:
            return False

        with self._lock:
            self._ref_p0_full = avg_pos
            self._ref_h0_full = avg_hdg
            # x-z 평면 성분만 뽑아 정규화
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
        """(p0_3d, h0_3d) 시각화용 3D 기준선. 미설정 시 (None, None)."""
        with self._lock:
            if not self._ref_set:
                return None, None
            return self._ref_p0_full.copy(), self._ref_h0_full.copy()

    def get_reference_init_frames(self) -> int:
        """init phase 에서 지금까지 모인 프레임 수 (실시간 progress 표시용)."""
        with self._lock:
            if self._collecting and self._collect_phase == "init":
                return len(self._collect_pos_list)
            return 0

    # ════════════════════════════════════════════
    # Per-step d_lateral
    # ════════════════════════════════════════════

    def _compute_d_lateral_xz(self, pos_marker_3d: np.ndarray) -> float:
        """주어진 position(3D, marker frame) 의 기준선 대비 d_lateral (x-z 평면)."""
        if not self._ref_set:
            return NAN
        p_xz = np.array([pos_marker_3d[0], pos_marker_3d[2]])
        v = p_xz - self._ref_p0
        return _cross2d(self._ref_h0, v)

    def _compute_forward_xz(self, pos_marker_3d: np.ndarray) -> float:
        """주어진 position 의 기준선 방향 전진 거리 (x-z 평면)."""
        if not self._ref_set:
            return NAN
        p_xz = np.array([pos_marker_3d[0], pos_marker_3d[2]])
        v = p_xz - self._ref_p0
        return float(np.dot(self._ref_h0, v))

    def get_step_stats(self) -> Tuple[float, float, float, int]:
        """
        step 수집을 끝내고 평균 기반 (d_lateral, forward_dist, distance_to_marker, n_used)
        를 반환한다. stop_collecting() 을 호출하므로 collect 상태는 리셋된다.

        마커 미검출로 수집에 실패하면 (NAN, NAN, NAN, 0).
        """
        avg_pos, _, n_used = self.stop_collecting()
        if avg_pos is None:
            return NAN, NAN, NAN, 0
        d_lat = self._compute_d_lateral_xz(avg_pos)
        fwd = self._compute_forward_xz(avg_pos)
        dist = float(np.linalg.norm(avg_pos))
        return d_lat, fwd, dist, n_used

    def get_current_forward_dist(self) -> float:
        """수집 없이 최신 프레임 기준 기준선 방향 전진 거리. 미설정 시 NAN."""
        with self._lock:
            if not self._ref_set:
                return NAN
            age = time.time() - self._last_detection_time
            if age > self._detection_max_age_sec:
                return NAN
            pos = self._last_pos_marker
            return self._compute_forward_xz(pos)

    def get_current_distance_to_marker(self) -> float:
        """최신 검출 프레임의 로봇→마커 Euclidean 거리(m). 미검출 시 NAN."""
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
        ref 미설정, 미검출, 검출이 너무 오래됐으면 NAN."""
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

    def get_current_motion_snapshot(self) -> dict:
        """전진 안전 판정에 필요한 최신 검출값을 한 lock 에서 읽는다.

        개별 ``get_current_*`` 호출 사이에 marker callback 이 들어오면 d_lateral 과
        detection_time 이 서로 다른 프레임에서 올 수 있다. 연속 프레임 한계 가드는
        그 조합을 쓰면 실제 3개 초과 프레임을 2개로 셀 수 있으므로, 안전 판정자는
        이 원자 스냅샷 하나만 사용해야 한다.

        Returns dict: d_lateral, forward_dist, distance_m, detection_time, age_sec
        """
        with self._lock:
            det_t = float(self._last_detection_time)
            age = time.time() - det_t if det_t > 0.0 else 1e9
            d_lat = NAN
            fwd = NAN
            dist = NAN
            pos = self._last_pos_marker
            if age <= self._detection_max_age_sec and not np.any(np.isnan(pos)):
                dist = float(np.linalg.norm(pos))
                if self._ref_set:
                    d_lat = self._compute_d_lateral_xz(pos)
                    fwd = self._compute_forward_xz(pos)
            return {
                "d_lateral": d_lat,
                "forward_dist": fwd,
                "distance_m": dist,
                "detection_time": det_t,
                "age_sec": age,
            }

    def get_detection_age(self) -> float:
        """최근 검출로부터 경과 시간(초). 검출 이력이 없으면 매우 큰 값."""
        with self._lock:
            if self._last_detection_time <= 0.0:
                return 1e9
            return time.time() - self._last_detection_time

    def get_last_detection_time(self) -> float:
        """최근 검출 프레임의 타임스탬프. 검출 이력이 없으면 0.0.

        같은 프레임을 두 번 세지 않으려는 쪽에서 쓴다. get_detection_age() 는
        호출할 때마다 값이 달라져서 "새 프레임인가" 를 판별할 수 없다 —
        get_current_* 계열은 새 검출이 올 때까지 같은 값을 계속 돌려주므로,
        그걸 폴링해서 세면 폴링 주기만큼 중복 계수가 된다.
        """
        with self._lock:
            return float(self._last_detection_time)

    def get_last_valid_snapshot(self) -> dict:
        """마지막 *유효 검출* 시점의 상태. age 게이트가 없다 (lost 사후 분석용).

        get_current_* 계열과 달리 검출이 끊긴 뒤에도 마지막 값을 돌려준다.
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

    def get_forward_phase_metrics(
            self, max_d_lateral_m: Optional[float] = None) -> dict:
        """전진 phase 를 끝내고 프레임 단위 지표를 한 번에 낸다 (수집 버퍼를 비운다).

        평균 |d_lateral| 하나로는 구분되지 않는 것들이 있어 함께 낸다:
          - `bias` (부호 있는 평균) 와 `resid_sd` — **치우침과 흔들림**을 분리한다.
            |평균| 은 둘을 뭉갠다. 계통적으로 한쪽으로 밀리는 것(보정으로 고칠 수 있음)과
            최적점 부근에서 부호가 무작위인 것(보정으로 못 고침)이 같은 값으로 나온다.
          - `drift_cm_per_m` — d_lateral 을 진행 거리로 회귀한 기울기. 평균은 측정 구간
            길이에 비례해 커지지만(선형 드리프트면 평균 = 종점편차/2) 기울기는 둔감하다.
            조기 종료로 구간이 짧아진 trial 이 좋아 보이는 편향을 피할 수 있다.
          - `d_lat_end` — 마지막 0.25m 평균. "3m 가면 얼마나 벗어나나" 에 직접 답한다.
          - `max_abs` — 진짜 최댓값. 안전 한계(max_d_lateral_m)와의 여유를 보려면 필요하다.
          - `max_consecutive_over_limit` — 원래 검출 순서에서 안전 한계를 연속 초과한
            최대 프레임 수. 정지 명령 뒤 settle 중 들어온 프레임까지 포함한다.

        실패(기준선 없음/검출 0) 시 n_used=0 이고 나머지는 NAN.
        """
        with self._lock:
            self._collecting = False
            if not self._ref_set or len(self._collect_pos_list) == 0:
                self._collect_pos_list.clear()
                self._collect_heading_list.clear()
                return self._empty_forward_metrics()
            pos_arr = np.stack(self._collect_pos_list, axis=0)

        d_lats = np.array([self._compute_d_lateral_xz(p) for p in pos_arr])
        fwds = np.array([self._compute_forward_xz(p) for p in pos_arr])
        dists = np.linalg.norm(pos_arr, axis=1)

        valid = ~np.isnan(d_lats) & ~np.isnan(fwds)
        n = int(valid.sum())
        with self._lock:
            self._collect_pos_list.clear()
            self._collect_heading_list.clear()
        if n == 0:
            return self._empty_forward_metrics()

        d = d_lats[valid]
        f = fwds[valid]
        m = {
            "n_used": n,
            "mean_abs": float(np.mean(np.abs(d))),
            "rms": float(np.sqrt(np.mean(d ** 2))),
            "max_abs": float(np.max(np.abs(d))),
            "bias": float(np.mean(d)),
            "sd": float(np.std(d, ddof=1)) if n > 1 else NAN,
            "fwd_mean": float(np.mean(f)),
            "dist_mean": float(np.mean(dists[valid])),
            "span_m": float(np.max(f) - np.min(f)),
            "drift_cm_per_m": NAN,
            "resid_sd": NAN,
            "d_lat_end": NAN,
            "max_consecutive_over_limit": 0,
        }

        # polling 이 끝난 뒤 settle 중 들어온 검출도 같은 수집 버퍼에 있다. 원래
        # 프레임 순서에서 연속 초과를 다시 세어 TOCTOU/정지 직전 race 로 놓친 안전
        # 실패가 정상 success transition 으로 보존되는 것을 막는다.
        if (max_d_lateral_m is not None
                and math.isfinite(float(max_d_lateral_m))
                and float(max_d_lateral_m) >= 0.0):
            limit = float(max_d_lateral_m)
            run = 0
            max_run = 0
            for value in d:
                if abs(float(value)) > limit:
                    run += 1
                    max_run = max(max_run, run)
                else:
                    run = 0
            m["max_consecutive_over_limit"] = max_run

        # 드리프트 기울기 — 구간이 너무 짧으면 기울기가 노이즈에 지배되므로 내지 않는다
        if n >= 3 and m["span_m"] >= 0.5:
            slope, intercept = np.polyfit(f, d, 1)
            m["drift_cm_per_m"] = float(slope) * 100.0
            resid = d - (slope * f + intercept)
            m["resid_sd"] = float(np.std(resid, ddof=1)) if n > 2 else NAN

        # 종점 편차 — 마지막 0.25m 구간 평균
        tail = f >= (np.max(f) - 0.25)
        if int(tail.sum()) > 0:
            m["d_lat_end"] = float(np.mean(d[tail]))
        return m

    @staticmethod
    def _empty_forward_metrics() -> dict:
        return {
            "n_used": 0, "mean_abs": NAN, "rms": NAN, "max_abs": NAN,
            "bias": NAN, "sd": NAN, "fwd_mean": NAN, "dist_mean": NAN,
            "span_m": NAN, "drift_cm_per_m": NAN, "resid_sd": NAN,
            "d_lat_end": NAN, "max_consecutive_over_limit": 0,
        }

    def get_forward_phase_stats(self) -> Tuple[float, float, float, float, int]:
        """`get_forward_phase_metrics` 의 5-tuple 호환 래퍼.

        Returns: (평균 |d_lateral|, RMS, 평균 forward 거리, 평균 마커 거리, 프레임 수)
        주의 — 이 호출도 수집 버퍼를 비운다. 둘 중 하나만 부를 것.
        """
        m = self.get_forward_phase_metrics()
        if m["n_used"] == 0:
            return NAN, NAN, NAN, NAN, 0
        return (m["mean_abs"], m["rms"], m["fwd_mean"], m["dist_mean"], m["n_used"])

    # ════════════════════════════════════════════
    # Frame log
    # ════════════════════════════════════════════

    def flush_frame_log(self, csv_path: str, append: bool = True) -> int:
        """
        모아둔 프레임 로그를 CSV 에 저장하고 내부 버퍼를 비운다.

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
