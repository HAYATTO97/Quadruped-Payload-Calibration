"""Pure fail-closed decisions for LiDAR front-wall stopping.

ROS ownership and Twist publishing stay in ``StationaryFSM``.  Keeping the
decision state here makes every safety transition hardware-free testable.
"""

from dataclasses import dataclass
import math
import statistics
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class LidarWallSnapshot:
    recv_time: float
    valid: bool
    x: float
    d_lat: float
    ref_epoch: int
    rms_front: float = math.nan
    rms_side: float = math.nan
    yaw_deg: float = math.nan
    yaw_room_deg: float = math.nan


@dataclass(frozen=True)
class LidarReferenceEstimate:
    snapshot: LidarWallSnapshot
    n_frames: int


def _circular_mean_deg(values: Sequence[float]) -> float:
    radians = [math.radians(float(v)) for v in values]
    x = sum(math.cos(v) for v in radians)
    y = sum(math.sin(v) for v in radians)
    if math.hypot(x, y) <= 1e-12:
        return math.nan
    return math.degrees(math.atan2(y, x))


def aggregate_lidar_reference(
        samples: Sequence[LidarWallSnapshot], *, min_frames: int = 5,
        max_wall_rms_m: float = math.inf) -> Optional[LidarReferenceEstimate]:
    """Average unique, valid post-walk samples into one departure reference."""
    if min_frames < 1:
        raise ValueError("min_frames must be positive")
    unique = []
    seen_times = set()
    for s in samples:
        vals = (s.recv_time, s.x, s.d_lat, s.rms_front, s.rms_side,
                s.yaw_deg, s.yaw_room_deg)
        if (not s.valid or not all(math.isfinite(v) for v in vals)
                or s.rms_front > max_wall_rms_m
                or s.rms_side > max_wall_rms_m
                or s.recv_time in seen_times):
            continue
        seen_times.add(s.recv_time)
        unique.append(s)
    if len(unique) < min_frames:
        return None
    epochs = {s.ref_epoch for s in unique}
    if len(epochs) != 1:
        return None
    chosen = unique[:min_frames]
    snapshot = LidarWallSnapshot(
        recv_time=max(s.recv_time for s in chosen), valid=True,
        x=statistics.fmean(s.x for s in chosen),
        d_lat=statistics.fmean(s.d_lat for s in chosen),
        ref_epoch=chosen[0].ref_epoch,
        rms_front=statistics.fmean(s.rms_front for s in chosen),
        rms_side=statistics.fmean(s.rms_side for s in chosen),
        yaw_deg=_circular_mean_deg([s.yaw_deg for s in chosen]),
        yaw_room_deg=_circular_mean_deg([s.yaw_room_deg for s in chosen]))
    return LidarReferenceEstimate(snapshot=snapshot, n_frames=len(chosen))


def snapshot_from_state(data, recv_time: float) -> Optional[LidarWallSnapshot]:
    """Parse the versioned `/lidar_room/state` prefix; malformed input is absent.

    V3 layout: t, valid, x, y, yaw_absolute, d_lat, ref_epoch, then wall
    triples (distance, rms, npoints), followed by yaw_delta from the epoch
    reference.  The final relative yaw is required to define a departure line.
    """
    if data is None or len(data) < 14 or (len(data) - 8) % 3 != 0:
        return None
    try:
        return LidarWallSnapshot(
            recv_time=float(recv_time), valid=bool(int(data[1])),
            x=float(data[2]), d_lat=float(data[5]), ref_epoch=int(data[6]),
            rms_front=float(data[8]), rms_side=float(data[11]),
            yaw_deg=float(data[-1]), yaw_room_deg=float(data[4]))
    except (TypeError, ValueError, OverflowError):
        return None


def _wrap180(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def departure_heading_deg(yaw_room_deg: float, mount_yaw_deg: float) -> float:
    """출발 heading 이 벽 축에서 몇 도 틀어져 있는지 (측정 좌표계 부호).

    왜 `yaw_delta` 로는 안 되는가 — `yaw_delta` 는 기준 epoch 이후의 **회전량**이라
    출발 시점에는 구조적으로 0 근처다(기준을 출발 자세에서 잡으므로). 그것으로
    회전시킨 "출발선" 은 사실상 벽과 평행한 선이고, 로봇을 벽에 5° 틀어 놓으면
    똑바로 걸어도 9cm/m 의 가짜 드리프트가 생긴다 (2026-08-14 14:37 실측: 마커와
    RMS 14cm 불일치, 기준선을 바로잡으면 2cm).

    `yaw_room`(state[4])은 정면벽 법선의 센서 프레임 각과 `yaw_room = -180 - ang0`
    관계다 (08-14 5개 세션 ±0.2° 실측). 센서 프레임은 로봇에 고정돼 있으므로 이
    값은 **로봇과 벽 사이의 각**을 담는다. 로봇 정면은 센서 프레임에서
    `-mount_yaw_deg` 이므로

        theta = ang0 - (-mount_yaw) = -(180 - mount_yaw) - yaw_room

    `mount_yaw_deg` 정밀도가 그대로 기준선 정밀도다 — 1° 오차가 8m 에서 14cm 다.
    """
    return _wrap180(-(180.0 - float(mount_yaw_deg)) - float(yaw_room_deg))


def departure_deviation(x: float, d_lat: float, x_start: float,
                        d_lat_start: float, theta_deg: float) -> float:
    """출발점을 지나 출발 heading 을 따르는 직선까지의 수직거리."""
    th = math.radians(theta_deg)
    along = x_start - x          # 정면벽에 가까워진 만큼이 전진 거리
    cross = d_lat - d_lat_start
    return math.cos(th) * cross - math.sin(th) * along


def measurement_fingerprint(s: LidarWallSnapshot) -> tuple:
    """동결 판정용 지문 — 측정값만 담고 수신 시각은 담지 않는다.

    2026-08-14 실기: 드라이버가 클라우드 발행을 멈춰도 room node 는 같은 점군을
    계속 재피팅해 `valid=1`, 같은 거리를 5Hz 로 내보냈다. 수신 시각은 계속
    새로우므로 `recv_time` 기반 신선도·중복 판정은 전부 통과한다. 살아 있는
    센서의 fit 은 정지 상태에서도 매 프레임 1e-5 m 수준으로 흔들리므로
    (08-14 CSV: 1345 프레임 중 1340 프레임이 직전과 다른 값), 측정값이 **비트
    단위로 같은** 프레임이 연속되면 그것은 정지가 아니라 센서 동결이다.
    """
    return (s.x, s.d_lat, s.yaw_deg, s.rms_front, s.rms_side)


@dataclass(frozen=True)
class LidarWallConfig:
    expected_start_m: float
    stop_distance_m: float
    start_tolerance_m: float
    max_age_sec: float
    invalid_grace_sec: float
    stop_confirm_frames: int
    max_step_m: float
    dlat_limit_m: float
    dlat_confirm_frames: int
    backup_margin_m: float
    max_wall_rms_m: float
    slow_distance_m: float = 2.5
    stop_lead_m: float = 0.2
    wall_rms_confirm_frames: int = 3
    frozen_confirm_frames: int = 5
    mount_yaw_deg: float = 22.4
    control_profile: str = "brake_v3"

    def __post_init__(self):
        if self.expected_start_m <= self.stop_distance_m:
            raise ValueError("expected_start_m must exceed stop_distance_m")
        if self.stop_confirm_frames < 1 or self.dlat_confirm_frames < 1:
            raise ValueError("confirmation frame counts must be positive")
        if self.wall_rms_confirm_frames < 1:
            raise ValueError("wall_rms_confirm_frames must be positive")
        if self.frozen_confirm_frames < 2:
            raise ValueError("frozen_confirm_frames must be at least 2")
        if self.control_profile not in ("brake_v3", "marker_matched_v1"):
            raise ValueError("unknown LiDAR control profile")
        if (self.control_profile == "brake_v3" and not (
                self.stop_distance_m + self.stop_lead_m < self.slow_distance_m
                < self.expected_start_m)):
            raise ValueError(
                "stop_distance + stop_lead < slow_distance < expected_start required")


@dataclass(frozen=True)
class LidarWallDecision:
    action: str
    reason: str
    x: float = math.nan
    traveled: float = math.nan


class LidarWallGuard:
    """Stateful front-wall identity, validity, lateral and stop guard."""

    def __init__(self, config: LidarWallConfig):
        self.c = config
        self.x_start: Optional[float] = None
        self.d_lat_start: Optional[float] = None
        self.departure_theta_deg: float = math.nan
        self.x_prev: Optional[float] = None
        self.ref_epoch: Optional[int] = None
        self.invalid_since: Optional[float] = None
        self.stop_count = 0
        self.dlat_count = 0
        self.wall_rms_count = 0
        self.last_recv_time: Optional[float] = None
        self.last_fingerprint: Optional[tuple] = None
        self.frozen_count = 0
        self.slow_sent = False
        self.yaw_start_deg = math.nan

    @staticmethod
    def _finite(*values) -> bool:
        return all(math.isfinite(v) for v in values)

    def _fresh(self, s: LidarWallSnapshot, now: float) -> bool:
        return self._finite(s.recv_time) and 0.0 <= now - s.recv_time <= self.c.max_age_sec

    def departure_deviation(self, s: LidarWallSnapshot) -> float:
        """출발선 대비 횡편차. 출발 전이거나 각을 못 정했으면 raw d_lat 로 물러선다."""
        if (self.x_start is None or self.d_lat_start is None
                or not math.isfinite(self.departure_theta_deg)):
            return s.d_lat
        return departure_deviation(s.x, s.d_lat, self.x_start,
                                   self.d_lat_start, self.departure_theta_deg)

    def departure_coordinates(self, s: LidarWallSnapshot) -> tuple[float, float]:
        """Return forward and lateral coordinates in the departure-line frame."""
        if (self.x_start is None or self.d_lat_start is None
                or not math.isfinite(self.departure_theta_deg)):
            return math.nan, math.nan
        theta = math.radians(self.departure_theta_deg)
        along_wall = self.x_start - s.x
        cross_wall = s.d_lat - self.d_lat_start
        forward = (math.cos(theta) * along_wall
                   + math.sin(theta) * cross_wall)
        lateral = (math.cos(theta) * cross_wall
                   - math.sin(theta) * along_wall)
        return forward, lateral

    def _wall_fit_ok(self, s: LidarWallSnapshot) -> bool:
        vals = (s.rms_front, s.rms_side)
        return all(math.isfinite(v) and v <= self.c.max_wall_rms_m for v in vals)

    def start(self, s: Optional[LidarWallSnapshot], now: float) -> LidarWallDecision:
        if s is None or not self._fresh(s, now):
            return LidarWallDecision("abort", "lidar_stale")
        if not s.valid:
            return LidarWallDecision("abort", "lidar_invalid", x=s.x)
        if not self._finite(s.x, s.d_lat, s.yaw_deg,
                            s.rms_front, s.rms_side):
            return LidarWallDecision("abort", "lidar_nonfinite", x=s.x)
        if not self._wall_fit_ok(s):
            return LidarWallDecision("abort", "wall_fit_rms", x=s.x)
        if abs(s.x - self.c.expected_start_m) > self.c.start_tolerance_m:
            return LidarWallDecision("abort", "start_distance", x=s.x)
        self.x_start = self.x_prev = s.x
        self.d_lat_start = s.d_lat
        # 출발선 각은 출발 순간에 한 번만 정한다. 주행 중 다시 잡으면 로봇이 휜
        # 만큼 기준선도 따라 휘어 편차가 항상 0 으로 보인다.
        self.departure_theta_deg = departure_heading_deg(
            s.yaw_room_deg, self.c.mount_yaw_deg)
        self.yaw_start_deg = s.yaw_deg
        self.ref_epoch = s.ref_epoch
        self.invalid_since = None
        self.stop_count = self.dlat_count = self.wall_rms_count = 0
        self.last_recv_time = s.recv_time
        self.last_fingerprint = measurement_fingerprint(s)
        self.frozen_count = 0
        self.slow_sent = False
        return LidarWallDecision("continue", "started", x=s.x, traveled=0.0)

    def update(self, s: Optional[LidarWallSnapshot], now: float) -> LidarWallDecision:
        if self.x_start is None:
            return LidarWallDecision("abort", "not_started")
        if s is None or not self._fresh(s, now):
            return LidarWallDecision("abort", "lidar_stale")
        # FSM poll(10Hz)이 room state(5Hz)보다 빠르다. 같은 표본을 여러 번 읽어도
        # "연속 N프레임" 카운터를 채우지 않게 한다.
        if s.recv_time == self.last_recv_time:
            traveled = self.x_start - s.x
            return LidarWallDecision("continue", "duplicate_sample", s.x, traveled)
        self.last_recv_time = s.recv_time
        if not s.valid or not self._finite(
                s.x, s.d_lat, s.yaw_deg, s.rms_front, s.rms_side):
            if self.invalid_since is None:
                self.invalid_since = now
            if now - self.invalid_since > self.c.invalid_grace_sec:
                return LidarWallDecision("abort", "lidar_invalid", x=s.x)
            return LidarWallDecision("continue", "invalid_grace", x=s.x)
        self.invalid_since = None

        traveled = self.x_start - s.x
        # 센서 동결 — 값이 비트 단위로 같은 프레임이 이어지면 정지가 아니라 고장이다.
        # 이 검사가 없으면 얼어붙은 거리가 정지 문턱에 영영 닿지 않아 로봇은
        # max_forward 타임아웃까지 벽으로 전진한다 (2026-08-14 14:08 실기).
        fingerprint = measurement_fingerprint(s)
        if (self.last_fingerprint is not None
                and fingerprint == self.last_fingerprint):
            self.frozen_count += 1
            if self.frozen_count >= self.c.frozen_confirm_frames:
                return LidarWallDecision("abort", "lidar_frozen", s.x, traveled)
        else:
            self.frozen_count = 0
        self.last_fingerprint = fingerprint
        if s.ref_epoch != self.ref_epoch:
            return LidarWallDecision("abort", "ref_epoch_changed", s.x, traveled)
        if self.x_prev is not None and abs(s.x - self.x_prev) > self.c.max_step_m:
            return LidarWallDecision("abort", "wall_distance_jump", s.x, traveled)
        if not self._wall_fit_ok(s):
            self.wall_rms_count += 1
            if self.wall_rms_count >= self.c.wall_rms_confirm_frames:
                return LidarWallDecision("abort", "wall_fit_rms", s.x, traveled)
            return LidarWallDecision("continue", "wall_fit_rms_grace", s.x, traveled)
        self.wall_rms_count = 0
        self.x_prev = s.x

        expected_travel = self.c.expected_start_m - self.c.stop_distance_m
        if traveled >= expected_travel + self.c.backup_margin_m:
            return LidarWallDecision("abort", "travel_backup", s.x, traveled)

        # 안전 한계는 **출발선 대비** 편차로 본다. 벽 축 기준 raw d_lat 을 쓰면
        # 로봇을 벽에 5° 틀어 놓은 것만으로 8m 에서 0.74m 가 찍혀 멀쩡한 주행이
        # `lidar_dlat_limit` 로 오중단된다 (2026-08-14 실측 배치각 5.3°).
        deviation = self.departure_deviation(s)
        if abs(deviation) > self.c.dlat_limit_m:
            self.dlat_count += 1
        else:
            self.dlat_count = 0
        if self.dlat_count >= self.c.dlat_confirm_frames:
            return LidarWallDecision("abort", "lidar_dlat_limit", s.x, traveled)

        # Official marker-matched protocol: keep the collected Marker motion
        # contract exactly — constant 0.3 m/s and one fresh sensor threshold.
        # LiDAR-specific fail-closed checks above still apply.
        if self.c.control_profile == "marker_matched_v1":
            if s.x < self.c.stop_distance_m:
                return LidarWallDecision(
                    "finish", "lidar_marker_stop_threshold", s.x, traveled)
            return LidarWallDecision("continue", "forward", s.x, traveled)

        stop_command_m = self.c.stop_distance_m + self.c.stop_lead_m
        if s.x <= stop_command_m:
            self.stop_count += 1
        else:
            self.stop_count = 0
        if self.stop_count >= self.c.stop_confirm_frames:
            return LidarWallDecision("finish", "lidar_stop_confirmed", s.x, traveled)
        if not self.slow_sent and s.x <= self.c.slow_distance_m:
            self.slow_sent = True
            return LidarWallDecision("slow", "lidar_slow_distance", s.x, traveled)
        return LidarWallDecision("continue", "forward", s.x, traveled)


class LidarTrajectoryAccumulator:
    """Collect unique LiDAR frames and emit Marker-compatible path metrics."""

    def __init__(self, guard: LidarWallGuard):
        self.guard = guard
        self._last_recv_time = None
        self._forward = []
        self._lateral = []
        self._distance = []

    def add(self, s: Optional[LidarWallSnapshot]) -> bool:
        if (s is None or not s.valid or s.recv_time == self._last_recv_time
                or s.ref_epoch != self.guard.ref_epoch):
            return False
        vals = (s.recv_time, s.x, s.d_lat, s.rms_front, s.rms_side,
                s.yaw_deg, s.yaw_room_deg)
        if (not all(math.isfinite(v) for v in vals)
                or s.rms_front > self.guard.c.max_wall_rms_m
                or s.rms_side > self.guard.c.max_wall_rms_m):
            return False
        forward, lateral = self.guard.departure_coordinates(s)
        if not (math.isfinite(forward) and math.isfinite(lateral)):
            return False
        self._last_recv_time = s.recv_time
        self._forward.append(forward)
        self._lateral.append(lateral)
        self._distance.append(s.x)
        return True

    def metrics(self) -> dict:
        if not self._forward:
            return self._empty_metrics()
        f = np.asarray(self._forward, dtype=float)
        d = np.asarray(self._lateral, dtype=float)
        distance = np.asarray(self._distance, dtype=float)
        n = len(f)
        result = {
            "n_used": n,
            "mean_abs": float(np.mean(np.abs(d))),
            "rms": float(np.sqrt(np.mean(d ** 2))),
            "max_abs": float(np.max(np.abs(d))),
            "bias": float(np.mean(d)),
            "sd": float(np.std(d, ddof=1)) if n > 1 else math.nan,
            "fwd_mean": float(np.mean(f)),
            "dist_mean": float(np.mean(distance)),
            "span_m": float(np.max(f) - np.min(f)),
            "drift_cm_per_m": math.nan,
            "resid_sd": math.nan,
            "d_lat_end": math.nan,
        }
        if n >= 3 and result["span_m"] >= 0.5:
            slope, intercept = np.polyfit(f, d, 1)
            result["drift_cm_per_m"] = float(slope) * 100.0
            residual = d - (slope * f + intercept)
            result["resid_sd"] = float(np.std(residual, ddof=1))
        tail = f >= (np.max(f) - 0.25)
        if int(tail.sum()) > 0:
            result["d_lat_end"] = float(np.mean(d[tail]))
        return result

    @staticmethod
    def _empty_metrics() -> dict:
        return {
            "n_used": 0, "mean_abs": math.nan, "rms": math.nan,
            "max_abs": math.nan, "bias": math.nan, "sd": math.nan,
            "fwd_mean": math.nan, "dist_mean": math.nan,
            "span_m": math.nan, "drift_cm_per_m": math.nan,
            "resid_sd": math.nan, "d_lat_end": math.nan,
        }


@dataclass(frozen=True)
class LidarSettleConfig:
    target_distance_m: float
    min_safe_distance_m: float
    max_safe_distance_m: float
    max_age_sec: float
    min_settle_sec: float
    stable_window_sec: float
    max_stable_span_m: float
    timeout_sec: float
    dlat_limit_m: float
    max_wall_rms_m: float
    frozen_confirm_frames: int = 5

    def __post_init__(self):
        if not (0.0 < self.min_safe_distance_m <= self.target_distance_m
                <= self.max_safe_distance_m):
            raise ValueError("safe band must contain target_distance_m")
        if not (0.0 < self.stable_window_sec <= self.min_settle_sec
                < self.timeout_sec):
            raise ValueError("stable_window <= min_settle < timeout required")
        if self.max_stable_span_m <= 0.0:
            raise ValueError("max_stable_span_m must be positive")
        if self.frozen_confirm_frames < 2:
            raise ValueError("frozen_confirm_frames must be at least 2")


@dataclass(frozen=True)
class LidarSettleDecision:
    action: str
    reason: str
    x: float = math.nan
    d_lat: float = math.nan
    heading_error_deg: float = math.nan
    duration: float = math.nan
    stable_span_m: float = math.nan


def marker_matched_endpoint(
        guard: LidarWallGuard, s: Optional[LidarWallSnapshot], now: float,
        duration: float) -> LidarSettleDecision:
    """Validate and transform the fixed-delay endpoint without changing motion."""
    if s is None or not guard._fresh(s, now):
        return LidarSettleDecision("fail", "endpoint_lidar_stale", duration=duration)
    vals = (s.x, s.d_lat, s.yaw_deg, s.rms_front, s.rms_side)
    if not s.valid or not all(math.isfinite(v) for v in vals):
        return LidarSettleDecision(
            "fail", "endpoint_lidar_invalid", x=s.x, duration=duration)
    if s.ref_epoch != guard.ref_epoch:
        return LidarSettleDecision(
            "fail", "ref_epoch_changed", x=s.x, d_lat=s.d_lat,
            duration=duration)
    if not guard._wall_fit_ok(s):
        return LidarSettleDecision(
            "fail", "endpoint_wall_rms", x=s.x, d_lat=s.d_lat,
            duration=duration)
    d_lat = guard.departure_deviation(s)
    heading = _wrap180(s.yaw_deg - guard.yaw_start_deg)
    if not all(math.isfinite(v) for v in (d_lat, heading)):
        return LidarSettleDecision(
            "fail", "endpoint_nonfinite", x=s.x, d_lat=d_lat,
            heading_error_deg=heading, duration=duration)
    return LidarSettleDecision(
        "success", "marker_matched_endpoint", x=s.x, d_lat=d_lat,
        heading_error_deg=heading, duration=duration)


class LidarSettleMonitor:
    """Zero-Twist 뒤 실제 endpoint가 안정됐는지 LiDAR 고유 표본으로 판정한다."""

    def __init__(self, config: LidarSettleConfig):
        self.c = config
        self.start_time: Optional[float] = None
        self.initial_x = math.nan
        self.initial_d_lat = math.nan
        self.initial_yaw_deg = math.nan
        self.ref_epoch: Optional[int] = None
        self.last_recv_time: Optional[float] = None
        self.last_fingerprint: Optional[tuple] = None
        self.frozen_count = 0
        self.samples = []
        self._terminal: Optional[LidarSettleDecision] = None

    def start(self, *, initial_x: float, initial_d_lat: float,
              initial_yaw_deg: float, ref_epoch: int, now: float,
              departure_theta_deg: float = math.nan) -> None:
        """`departure_theta_deg` 는 벽 축 대비 출발 heading 각(guard 가 정한 값).

        주지 않으면 `initial_yaw_deg` 로 물러서는데, 그 값은 `yaw_delta` 라
        출발 시 항상 0 근처다 — 즉 기준선이 로봇 heading 이 아니라 벽 축이 된다.
        """
        self.start_time = float(now)
        self.initial_x = float(initial_x)
        self.initial_d_lat = float(initial_d_lat)
        self.initial_yaw_deg = float(initial_yaw_deg)
        self.departure_theta_deg = (float(departure_theta_deg)
                                    if math.isfinite(departure_theta_deg)
                                    else float(initial_yaw_deg))
        self.ref_epoch = int(ref_epoch)
        self.last_recv_time = None
        self.last_fingerprint = None
        self.frozen_count = 0
        self.samples = []
        self._terminal = None
        if not all(math.isfinite(v) for v in (
                self.initial_x, self.initial_d_lat, self.initial_yaw_deg,
                self.start_time)):
            self._terminal = LidarSettleDecision(
                "fail", "settle_reference_invalid")

    def _decision(self, action, reason, *, x=math.nan, dlat=math.nan,
                  heading=math.nan, duration=math.nan, span=math.nan):
        d = LidarSettleDecision(action, reason, x, dlat, heading, duration, span)
        if action in ("success", "fail"):
            self._terminal = d
        return d

    def update(self, s: Optional[LidarWallSnapshot], now: float) -> LidarSettleDecision:
        if self._terminal is not None:
            return self._terminal
        if self.start_time is None:
            return self._decision("fail", "settle_not_started")
        duration = float(now) - self.start_time
        if duration >= self.c.timeout_sec:
            return self._decision("fail", "settle_timeout", duration=duration)
        if s is None or not math.isfinite(s.recv_time) or not (
                0.0 <= now - s.recv_time <= self.c.max_age_sec):
            return self._decision("continue", "settle_lidar_stale", duration=duration)
        if s.recv_time == self.last_recv_time:
            return self._decision("continue", "duplicate_sample", duration=duration)
        self.last_recv_time = s.recv_time
        if s.ref_epoch != self.ref_epoch:
            return self._decision("fail", "ref_epoch_changed", x=s.x,
                                  dlat=s.d_lat, duration=duration)
        vals = (s.x, s.d_lat, s.yaw_deg, s.rms_front, s.rms_side)
        if not s.valid or not all(math.isfinite(v) for v in vals):
            return self._decision("continue", "settle_invalid", duration=duration)
        # 정착 판정은 "값이 안 움직인다"를 성공으로 읽는다. 그래서 동결된 센서가
        # span 0.00 m 로 가장 완벽한 PASS 를 만든다 — 여기서 막지 않으면 죽은
        # 라이다가 최고 품질의 종점 측정으로 기록된다.
        fingerprint = measurement_fingerprint(s)
        if (self.last_fingerprint is not None
                and fingerprint == self.last_fingerprint):
            self.frozen_count += 1
            if self.frozen_count >= self.c.frozen_confirm_frames:
                return self._decision("fail", "settle_lidar_frozen", x=s.x,
                                      dlat=s.d_lat, duration=duration)
        else:
            self.frozen_count = 0
        self.last_fingerprint = fingerprint

        self.samples.append(s)
        if duration < self.c.min_settle_sec:
            return self._decision("continue", "settling_min_time", duration=duration)

        cutoff = s.recv_time - self.c.stable_window_sec
        window = [v for v in self.samples if v.recv_time >= cutoff]
        older = [v for v in self.samples if v.recv_time < cutoff]
        # 창이 **데이터로 덮였는가**를 묻는다. 창 안 표본들의 시간 폭으로 물으면
        # 안 된다 — 5Hz 표본은 창 경계(now-1.0s)에 정확히 떨어지지 않으므로 그 폭은
        # 항상 1초보다 짧다(08-14 실측 0.799~0.9999s). 그래서 로봇이 1.27m 에서
        # 0.06cm 폭으로 완벽히 멈춰 있어도 게이트가 영원히 안 열렸고 7초 timeout 이
        # 났다. 창보다 오래된 표본이 하나라도 있으면 창은 덮인 것이다.
        if not older or len(window) < 2:
            return self._decision("continue", "settling_window_short", duration=duration)
        # 덮였다고 해서 촘촘하다는 뜻은 아니다 — 창 안에 구멍이 있으면 그 사이에
        # 움직인 것을 못 본다. 경계 직전 표본부터 이어서 간격을 확인한다.
        marks = [older[-1]] + window
        gaps = [b.recv_time - a.recv_time for a, b in zip(marks, marks[1:])]
        if max(gaps) > self.c.max_age_sec:
            return self._decision("continue", "settling_window_gap", duration=duration)
        xs = [v.x for v in window]
        span = max(xs) - min(xs)
        if span > self.c.max_stable_span_m:
            return self._decision("continue", "settling_motion", duration=duration,
                                  span=span)

        x = float(statistics.median(xs))
        room_dlat = float(statistics.median(v.d_lat for v in window))
        # room d_lat의 원점은 standstill reference고 축은 **벽**이다. 결과 지표는
        # 실제 전진 출발 pose를 지나고 출발 heading을 따르는 직선까지의 수직거리다.
        dlat = departure_deviation(x, room_dlat, self.initial_x,
                                   self.initial_d_lat,
                                   self.departure_theta_deg)
        heading = float(statistics.median(
            _wrap180(v.yaw_deg - self.initial_yaw_deg) for v in window))
        rms_front = float(statistics.median(v.rms_front for v in window))
        rms_side = float(statistics.median(v.rms_side for v in window))
        common = dict(x=x, dlat=dlat, heading=heading,
                      duration=duration, span=span)
        if not all(math.isfinite(v) for v in (x, dlat, heading, span)):
            return self._decision("fail", "settle_result_nonfinite", **common)
        if not (self.c.min_safe_distance_m <= x <= self.c.max_safe_distance_m):
            return self._decision("fail", "final_distance_unsafe", **common)
        if abs(dlat) > self.c.dlat_limit_m:
            return self._decision("fail", "final_dlat_limit", **common)
        if max(rms_front, rms_side) > self.c.max_wall_rms_m:
            return self._decision("fail", "final_wall_rms", **common)
        return self._decision("success", "settled_safe", **common)
