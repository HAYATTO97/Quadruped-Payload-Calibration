"""Whole-trial integrity and metrics for official LiDAR evaluations."""

from dataclasses import dataclass
import math
import re
from typing import Mapping, Sequence, Tuple

import numpy as np


def _f(row, key):
    try:
        return float(row.get(key, "nan"))
    except (TypeError, ValueError):
        return math.nan


@dataclass(frozen=True)
class Agreement:
    n: int
    slope: float
    intercept: float
    correlation: float
    mae: float
    rmse: float


@dataclass(frozen=True)
class TrialResult:
    uid: int
    condition: str
    passed: bool
    reasons: Tuple[str, ...]
    valid_rate: float
    start_x: float
    stop_command_x: float
    stop_x: float
    stop_error: float
    heading_error_deg: float
    rms_median: float
    dlat_mean: float
    dlat_bias: float
    dlat_resid_sd: float
    drift_cm_per_m: float
    dlat_end: float
    dlat_max_abs: float
    span_m: float


def _event_for_uid(event: Mapping, uid: int) -> bool:
    detail = str(event.get("detail", ""))
    match = re.search(r"\buid=(\d+)\b", detail)
    return match is not None and int(match.group(1)) == uid


def analyze_trial(lidar_rows: Sequence[Mapping], stats: Mapping,
                  events: Sequence[Mapping], target: float = 1.5,
                  tolerance: float = 0.15, min_safe_distance: float = 1.0,
                  max_safe_distance: float = 2.0,
                  max_shift_condition: float | None = None) -> TrialResult:
    """Analyze one trial using the settled endpoint as the scientific result.

    ``target`` remains the controller aim and is retained for reporting.  PASS is
    based on the predeclared collision-safe endpoint band, not an arbitrary
    closeness tolerance around that aim. ``tolerance`` remains in the signature
    only for backward compatibility with older callers.
    """
    uid = int(float(stats.get("trial_uid", -1)))
    rows = [r for r in lidar_rows
            if int(float(r.get("trial_uid", uid))) == uid
            and r.get("fsm_state", "SS_FORWARD") == "SS_FORWARD"]
    reasons = []
    if stats.get("reason") != "lidar_stop_success":
        reasons.append("termination_reason")
    own_events = [e for e in events if _event_for_uid(e, uid)]
    if not any(e.get("event") == "SS_TWIST_STOP" and "zero=1" in str(e.get("detail", ""))
               for e in own_events):
        reasons.append("zero_twist_missing")
    valid = [r for r in rows if int(_f(r, "valid")) == 1
             and math.isfinite(_f(r, "x")) and math.isfinite(_f(r, "d_lat"))]
    valid_rate = len(valid) / len(rows) if rows else 0.0
    if valid_rate < 0.90:
        reasons.append("valid_rate")
    if max_shift_condition is not None:
        conds = [_f(r, "cond_diag") for r in valid]
        if (not conds or any(not math.isfinite(v) or v > max_shift_condition
                             for v in conds)):
            reasons.append("shift_condition")
    epochs = {int(_f(r, "ref_epoch")) for r in valid
              if math.isfinite(_f(r, "ref_epoch"))}
    if len(epochs) != 1:
        reasons.append("epoch_changed")

    xs = np.array([_f(r, "x") for r in valid])
    ds = np.array([_f(r, "d_lat") for r in valid])
    start_x = float(xs[0]) if len(xs) else math.nan
    row_stop_x = float(xs[-1]) if len(xs) else math.nan
    stats_stop_x = _f(stats, "lidar_final_x")
    stop_x = stats_stop_x if math.isfinite(stats_stop_x) else row_stop_x
    stop_command_x = _f(stats, "lidar_stop_command_x")
    stop_error = stop_x - target if math.isfinite(stop_x) else math.nan
    if (not math.isfinite(stop_x) or stop_x < min_safe_distance or
            stop_x > max_safe_distance):
        reasons.append("final_distance_unsafe")
    if len(xs) >= 2 and float(np.max(np.abs(np.diff(xs)))) > 0.50:
        reasons.append("distance_jump")
    rms = [_f(r, key) for r in valid for key in ("rms0", "rms1")]
    rms_median = float(np.median(rms)) if rms and all(map(math.isfinite, rms)) else math.nan
    if not math.isfinite(rms_median):
        reasons.append("rms_nonfinite")
    elif rms_median > 0.05:
        reasons.append("wall_rms")

    travel = start_x - xs if len(xs) else np.array([])
    span = float(travel[-1]) if len(travel) else math.nan
    if len(ds) >= 2 and np.ptp(travel) > 1e-9:
        slope, intercept = np.polyfit(travel, ds, 1)
        resid_sd = float(np.std(ds - (slope * travel + intercept)))
        drift = float(slope * 100.0)
    else:
        resid_sd = drift = math.nan
    row_dlat_end = float(np.mean(ds[-min(5, len(ds)):])) if len(ds) else math.nan
    final_dlat = _f(stats, "lidar_final_dlat")
    final_dlat = final_dlat if math.isfinite(final_dlat) else row_dlat_end
    if not math.isfinite(final_dlat):
        reasons.append("final_dlat_nonfinite")
    elif abs(final_dlat) > 0.5:
        reasons.append("final_dlat_limit")

    heading_error = _f(stats, "lidar_heading_error_deg")
    if not math.isfinite(heading_error):
        yaws = np.array([_f(r, "yaw") for r in valid])
        yaws = yaws[np.isfinite(yaws)]
        if len(yaws) >= 2:
            heading_error = float((yaws[-1] - yaws[0] + 180.0) % 360.0 - 180.0)
    if not math.isfinite(heading_error):
        reasons.append("heading_error_nonfinite")

    # marker_matched_v1 runtime metrics are already transformed into the
    # departure-line coordinate system. Raw room CSV d_lat is the fixed
    # Cartesian room-Y displacement and remains a diagnostic fallback.
    def metric(key, fallback):
        value = _f(stats, key)
        return value if math.isfinite(value) else fallback

    dlat_mean = metric(
        "d_mean", float(np.mean(np.abs(ds))) if len(ds) else math.nan)
    dlat_bias = metric("d_lat_bias", float(np.mean(ds)) if len(ds) else math.nan)
    resid_sd = metric("d_lat_resid_sd", resid_sd)
    drift = metric("drift_cm_per_m", drift)
    dlat_end = metric("d_lat_end", row_dlat_end)
    dlat_max_abs = metric(
        "d_lat_max_abs", float(np.max(np.abs(ds))) if len(ds) else math.nan)
    span = metric("span_m", span)

    unique_reasons = tuple(dict.fromkeys(reasons))
    return TrialResult(
        uid=uid, condition=str(stats.get("condition", "")),
        passed=not unique_reasons, reasons=unique_reasons,
        valid_rate=valid_rate, start_x=start_x,
        stop_command_x=stop_command_x, stop_x=stop_x,
        stop_error=stop_error, heading_error_deg=heading_error,
        rms_median=rms_median,
        dlat_mean=dlat_mean,
        dlat_bias=dlat_bias,
        dlat_resid_sd=resid_sd, drift_cm_per_m=drift,
        dlat_end=dlat_end,
        dlat_max_abs=dlat_max_abs,
        span_m=span)


def sensor_agreement(rows: Sequence[Mapping], *, marker_key: str,
                     lidar_key: str) -> Agreement:
    pairs = [(_f(r, lidar_key), _f(r, marker_key)) for r in rows]
    pairs = [(x, y) for x, y in pairs if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 2:
        return Agreement(len(pairs), *(math.nan,) * 5)
    x, y = map(np.asarray, zip(*pairs))
    slope, intercept = np.polyfit(x, y, 1)
    error = y - (slope * x + intercept)
    correlation = float(np.corrcoef(x, y)[0, 1]) if np.std(x) and np.std(y) else math.nan
    return Agreement(len(x), float(slope), float(intercept), correlation,
                     float(np.mean(np.abs(error))),
                     float(np.sqrt(np.mean(error ** 2))))
