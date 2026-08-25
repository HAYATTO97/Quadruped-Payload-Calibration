"""Pure analysis for repeated AprilTag reference-line estimates.

The live checker deliberately keeps ROS and AprilTag detection outside this
module.  This makes the reference-quality contract testable without hardware.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np


SCHEMA = "payload_rl.marker_reference_quality.v1"


def robust_reference(
    positions: np.ndarray,
    headings: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Match the runtime tracker's median/MAD reference averaging."""
    pos = np.asarray(positions, dtype=np.float64)
    hdg = np.asarray(headings, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions must have shape (N,3), got {pos.shape}")
    if hdg.shape != pos.shape:
        raise ValueError(f"headings shape {hdg.shape} != positions {pos.shape}")
    if len(pos) < 3:
        raise ValueError("at least 3 detected poses are required")
    if not np.isfinite(pos).all() or not np.isfinite(hdg).all():
        raise ValueError("positions/headings contain non-finite values")

    med = np.median(pos, axis=0)
    dev = np.linalg.norm(pos - med, axis=1)
    mad = float(np.median(dev)) + 1e-6
    mask = dev < (3.0 * mad * 1.4826)
    if int(mask.sum()) < max(3, len(pos) // 2):
        mask = np.ones(len(pos), dtype=bool)

    p0 = pos[mask].mean(axis=0)
    h0 = hdg[mask].mean(axis=0)
    norm = float(np.linalg.norm(h0))
    if norm < 1e-6:
        raise ValueError("mean heading norm is zero")
    return p0, h0 / norm, int(mask.sum())


def _range(values: Sequence[float]) -> float:
    return float(max(values) - min(values)) if values else float("nan")


def _sample_std(values: Sequence[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")


def reference_windows(
    positions: np.ndarray,
    headings: np.ndarray,
    *,
    window_size: int,
    projection_distances_m: Iterable[float],
) -> list[dict]:
    """Build non-overlapping reference estimates from contiguous poses."""
    if window_size < 3:
        raise ValueError("window_size must be >= 3")
    pos = np.asarray(positions, dtype=np.float64)
    hdg = np.asarray(headings, dtype=np.float64)
    distances = tuple(float(x) for x in projection_distances_m)
    if not distances or any(x < 0.0 or not math.isfinite(x) for x in distances):
        raise ValueError("projection distances must be finite and non-negative")

    windows = []
    for start in range(0, len(pos) - window_size + 1, window_size):
        stop = start + window_size
        p0, h0, n_used = robust_reference(pos[start:stop], hdg[start:stop])
        heading_deg = math.degrees(math.atan2(float(h0[0]), float(h0[2])))
        line_x = {
            f"{distance:g}": float(p0[0] + distance * h0[0])
            for distance in distances
        }
        windows.append({
            "window_index": len(windows),
            "sample_start": start,
            "sample_stop": stop,
            "n_input": window_size,
            "n_used": n_used,
            "p0_x_m": float(p0[0]),
            "p0_z_m": float(p0[2]),
            "heading_deg": float(heading_deg),
            "line_x_m": line_x,
        })
    return windows


def build_quality_report(
    positions: np.ndarray,
    headings: np.ndarray,
    *,
    processed_frames: int,
    detected_frames: int,
    target_distance_m: float = 8.0,
    distance_tolerance_m: float = 0.5,
    window_size: int = 5,
    projection_distances_m: Iterable[float] = (0.0, 2.0, 4.0, 6.5),
    endpoint_distance_m: float = 6.5,
    min_detection_rate: float = 0.80,
    min_windows: int = 4,
    max_heading_range_deg: float = 0.50,
    max_endpoint_range_m: float = 0.020,
) -> Dict[str, object]:
    """Summarize repeated references and apply a fail-closed quality gate.

    ``endpoint_distance_m`` is the intended forward span, not the starting
    marker range.  For the historical 8.0 -> 1.5 m protocol it is 6.5 m.
    """
    pos = np.asarray(positions, dtype=np.float64)
    hdg = np.asarray(headings, dtype=np.float64)
    if processed_frames <= 0:
        raise ValueError("processed_frames must be positive")
    if detected_frames != len(pos) or len(hdg) != len(pos):
        raise ValueError("detected_frames must match pose array length")
    if detected_frames > processed_frames:
        raise ValueError("detected_frames cannot exceed processed_frames")

    projection_distances = tuple(float(x) for x in projection_distances_m)
    if not any(abs(x - endpoint_distance_m) < 1e-9
               for x in projection_distances):
        projection_distances += (float(endpoint_distance_m),)
    windows = reference_windows(
        pos, hdg, window_size=window_size,
        projection_distances_m=projection_distances)

    distance_values = np.linalg.norm(pos, axis=1) if len(pos) else np.array([])
    distance_mean = (float(distance_values.mean())
                     if len(distance_values) else float("nan"))
    distance_std = (float(distance_values.std(ddof=1))
                    if len(distance_values) > 1 else float("nan"))
    detection_rate = float(detected_frames / processed_frames)

    heading_values = [float(w["heading_deg"]) for w in windows]
    p0_values = [float(w["p0_x_m"]) for w in windows]
    projection_repeatability = {}
    for distance in projection_distances:
        key = f"{distance:g}"
        values = [float(w["line_x_m"][key]) for w in windows]
        projection_repeatability[key] = {
            "distance_m": distance,
            "mean_m": float(np.mean(values)) if values else float("nan"),
            "std_m": _sample_std(values),
            "range_m": _range(values),
            "min_m": float(min(values)) if values else float("nan"),
            "max_m": float(max(values)) if values else float("nan"),
        }

    endpoint_key = f"{float(endpoint_distance_m):g}"
    endpoint_range = float(
        projection_repeatability[endpoint_key]["range_m"])
    heading_range = _range(heading_values)
    checks = {
        "enough_windows": len(windows) >= int(min_windows),
        "detection_rate": detection_rate >= float(min_detection_rate),
        "target_distance": (
            math.isfinite(distance_mean)
            and abs(distance_mean - target_distance_m) <= distance_tolerance_m
        ),
        "heading_repeatability": (
            math.isfinite(heading_range)
            and heading_range <= max_heading_range_deg
        ),
        "endpoint_repeatability": (
            math.isfinite(endpoint_range)
            and endpoint_range <= max_endpoint_range_m
        ),
    }

    return {
        "schema": SCHEMA,
        "summary": {
            "processed_frames": int(processed_frames),
            "detected_frames": int(detected_frames),
            "detection_rate": detection_rate,
            "distance_mean_m": distance_mean,
            "distance_std_m": distance_std,
            "window_size": int(window_size),
            "n_windows": len(windows),
            "unused_detected_frames": int(len(pos) % window_size),
        },
        "repeatability": {
            "p0_x_mean_m": float(np.mean(p0_values)) if p0_values else float("nan"),
            "p0_x_std_m": _sample_std(p0_values),
            "p0_x_range_m": _range(p0_values),
            "heading_mean_deg": (
                float(np.mean(heading_values)) if heading_values else float("nan")
            ),
            "heading_std_deg": _sample_std(heading_values),
            "heading_range_deg": heading_range,
            "projection": projection_repeatability,
        },
        "thresholds": {
            "target_distance_m": float(target_distance_m),
            "distance_tolerance_m": float(distance_tolerance_m),
            "endpoint_distance_m": float(endpoint_distance_m),
            "min_detection_rate": float(min_detection_rate),
            "min_windows": int(min_windows),
            "max_heading_range_deg": float(max_heading_range_deg),
            "max_endpoint_range_m": float(max_endpoint_range_m),
        },
        "checks": checks,
        "pass": all(checks.values()),
        "windows": windows,
    }
