"""Pure continuous-window qualification for LiDAR wall experiments."""

from dataclasses import dataclass
import math
from typing import Sequence, Tuple

import numpy as np

from payload_rl.lidar_wall_guard import (
    LidarWallSnapshot, measurement_fingerprint,
)


@dataclass(frozen=True)
class PreflightReport:
    passed: bool
    reasons: Tuple[str, ...]
    n: int
    valid_rate: float
    duration: float
    x_mean: float
    x_sd: float
    rms_front_median: float
    rms_side_median: float
    epochs: Tuple[int, ...]
    max_step: float
    max_gap: float
    max_frozen_run: int = 0


def _longest_identical_run(rows: Sequence[LidarWallSnapshot]) -> int:
    """직전 표본과 측정값이 완전히 같은 프레임의 최장 연속 길이."""
    longest = run = 0
    prev = None
    for s in rows:
        fingerprint = measurement_fingerprint(s)
        run = run + 1 if prev is not None and fingerprint == prev else 0
        prev = fingerprint
        longest = max(longest, run)
    return longest


def qualify(samples: Sequence[LidarWallSnapshot], expected_start_m: float, *,
            window_sec: float = 3.0, min_valid_rate: float = 0.90,
            start_tolerance_m: float = 0.50, max_x_sd_m: float = 0.05,
            max_rms_m: float = 0.05, max_step_m: float = 0.50,
            max_gap_sec: float = 0.50,
            frozen_confirm_frames: int = 5) -> PreflightReport:
    reasons = []
    rows = list(samples)
    n = len(rows)
    times = np.array([s.recv_time for s in rows], dtype=float)
    finite_times = times[np.isfinite(times)]
    duration = (float(finite_times.max() - finite_times.min())
                if len(finite_times) >= 2 else 0.0)
    gaps = np.abs(np.diff(times)) if len(times) >= 2 else np.array([])
    largest_gap = float(np.max(gaps)) if len(gaps) else math.inf
    if duration < window_sec:
        reasons.append("window_short")
    if not np.all(np.isfinite(times)) or largest_gap > max_gap_sec:
        reasons.append("message_gap")

    valid = [s for s in rows if s.valid and math.isfinite(s.x)
             and math.isfinite(s.d_lat)]
    valid_rate = len(valid) / n if n else 0.0
    if valid_rate < min_valid_rate:
        reasons.append("valid_rate")
    if not valid or not all(math.isfinite(s.yaw_deg) for s in valid):
        reasons.append("yaw_nonfinite")
    rms_finite = bool(valid) and all(
        math.isfinite(s.rms_front) and math.isfinite(s.rms_side) for s in valid)
    if not rms_finite:
        reasons.append("rms_nonfinite")

    xs = np.array([s.x for s in valid], dtype=float)
    x_mean = float(np.mean(xs)) if len(xs) else math.nan
    x_sd = float(np.std(xs)) if len(xs) else math.nan
    if not math.isfinite(x_mean) or abs(x_mean - expected_start_m) > start_tolerance_m:
        reasons.append("start_distance")
    if not math.isfinite(x_sd) or x_sd > max_x_sd_m:
        reasons.append("distance_sd")
    steps = np.abs(np.diff(xs)) if len(xs) >= 2 else np.array([])
    largest_step = float(np.max(steps)) if len(steps) else 0.0
    if largest_step > max_step_m:
        reasons.append("distance_jump")

    epochs = tuple(sorted({int(s.ref_epoch) for s in valid}))
    if len(epochs) != 1:
        reasons.append("epoch_changed")
    front = [s.rms_front for s in valid if math.isfinite(s.rms_front)]
    side = [s.rms_side for s in valid if math.isfinite(s.rms_side)]
    front_median = float(np.median(front)) if front else math.nan
    side_median = float(np.median(side)) if side else math.nan
    if (not math.isfinite(front_median) or not math.isfinite(side_median)
            or front_median > max_rms_m or side_median > max_rms_m):
        reasons.append("wall_rms")

    # 동결 검사는 다른 모든 지표가 통과한 뒤에도 남는다. 얼어붙은 센서는 sd 0,
    # gap 0, valid 100% 로 **가장 좋은 preflight 점수**를 받는다 — 안정성 지표가
    # 고장 모드를 보상하는 구조라, 값의 완전 동일 연속을 따로 봐야만 걸린다.
    frozen_run = _longest_identical_run(valid)
    if frozen_run >= frozen_confirm_frames:
        reasons.append("sensor_frozen")

    unique_reasons = tuple(dict.fromkeys(reasons))
    return PreflightReport(
        passed=not unique_reasons, reasons=unique_reasons, n=n,
        valid_rate=valid_rate, duration=duration, x_mean=x_mean, x_sd=x_sd,
        rms_front_median=front_median, rms_side_median=side_median,
        epochs=epochs, max_step=largest_step, max_gap=largest_gap,
        max_frozen_run=frozen_run)
