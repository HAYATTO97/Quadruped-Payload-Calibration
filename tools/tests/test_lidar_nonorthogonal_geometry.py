#!/usr/bin/env python3
"""비직교 벽에서도 LiDAR 변위를 직교 방 좌표로 복원하는 계약 시험."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lidar_sector_fit import solve_room_shift  # noqa: E402
from lidar_room_node import reference_wall_record  # noqa: E402


def _normal(az_deg):
    a = math.radians(az_deg)
    return np.array([math.cos(a), math.sin(a), 0.0])


def _case(translation_xy, wall_angle_deg=87.8, current_yaw_deg=12.0):
    """기준 법선과 거리 변화는 고정하고 현재 법선만 센서 yaw 만큼 돌린다."""
    base_normals = [_normal(180.0), _normal(180.0 + wall_angle_deg)]
    base_distances = [4.0, 2.0]
    yaw = math.radians(current_yaw_deg)
    rot = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                    [math.sin(yaw), math.cos(yaw), 0.0],
                    [0.0, 0.0, 1.0]])
    v = np.asarray(translation_xy, dtype=float)
    base = {
        i: {"n": n, "dist": d}
        for i, (n, d) in enumerate(zip(base_normals, base_distances))
    }
    fits = {
        i: {"n": rot @ n, "dist": d - float(n[:2] @ v)}
        for i, (n, d) in enumerate(zip(base_normals, base_distances))
    }
    # 첫 벽의 반대 법선을 방 안쪽 +X, Y=ZxX 로 정의한다.
    X = -base_normals[0][:2]
    Y = np.array([-X[1], X[0]])
    return solve_room_shift(fits, base, X, Y, max_condition=5.0), fits, base


def test_forward_motion_does_not_become_lateral_drift_on_87_8_degree_walls():
    sol, fits, base = _case((-2.5, 0.0))
    assert sol is not None
    assert sol["forward"] == pytest.approx(2.5, abs=1e-9)
    assert sol["lateral"] == pytest.approx(0.0, abs=1e-9)

    # 종전 방식(두 번째 벽 거리 변화)은 약 9.6 cm를 가짜 횡변위로 만든다.
    naive_side_delta = fits[1]["dist"] - base[1]["dist"]
    assert abs(naive_side_delta) > 0.09


def test_true_lateral_motion_is_recovered_in_reference_room_frame():
    sol, _, _ = _case((-2.5, 0.12))
    assert sol is not None
    assert sol["forward"] == pytest.approx(2.5, abs=1e-9)
    assert sol["lateral"] == pytest.approx(0.12, abs=1e-9)


def test_nearly_parallel_walls_fail_closed():
    sol, _, _ = _case((-2.5, 0.0), wall_angle_deg=5.0)
    assert sol is None


def test_reference_sidecar_preserves_exact_fitted_normal():
    wall = {
        "az0": 337.6, "ang0": -22.4, "d0": 4.0, "label": "front",
        "f": {"n": np.array([0.923, -0.381, 0.041]),
              "rms": 0.012, "npts": 4321},
    }
    record = reference_wall_record(wall)
    assert record["normal_xyz"] == pytest.approx([0.923, -0.381, 0.041])
    assert record["ang0"] == -22.4


import pytest  # noqa: E402  (테스트 본문 가독성을 위해 헬퍼 뒤에서 가져온다)
