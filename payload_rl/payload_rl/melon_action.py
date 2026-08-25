#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1D residual-y 정책 행동과 3D 물리 명령 사이의 adapter.

참외 주 분석의 정책 행동 차원은 **1** 이다 (worklog 2026-08-20 14:26):
    policy_action = [delta_y],  delta_x = 0,  delta_mass = 0

이유는 이동 시간이 아니라 통계다 — 224 transition 안에서 행동 공간 coverage 를 확보하고,
관측되지 않은 x/declared-mass 조합을 actor 가 내놓는 위험을 없애기 위한 것이다.

**하지 않는 것** (명시적 금지 사항):
  - 3D actor 를 만든 뒤 x/mass 출력만 버리는 방식
  - buffer 에 x/mass 를 0 으로만 채우면서 3D actor 를 학습하는 방식
  - 참외 모드를 위해 전역 `ACTION_DIM=3` 의 의미를 바꾸는 방식
전역 ACTION_DIM 은 그대로 3 이고, 기존 Site-A 3D 정책·checkpoint 는 영향받지 않는다.
참외 모드에서만 policy/critic/buffer 의 action_dim 이 1 이 된다.

경계 위반은 전부 fail-closed 다. 값을 깎아서 진행하지 않고 거부한다 — 깎으면 기록된
policy action 과 실제 적용값이 어긋나서 buffer 가 조용히 오염된다.
"""

from dataclasses import dataclass
from typing import Sequence, Tuple

POLICY_ACTION_DIM = 1
POLICY_ACTION_AXES: Tuple[str, ...] = ("delta_y",)
PHYSICAL_ACTION_DIM = 3
PHYSICAL_ACTION_ADAPTER: Tuple[object, ...] = (0, "delta_y", 0)


class ActionBoundError(ValueError):
    """delta 또는 누적 한계 위반. 호출부는 step 을 소비하지 않아야 한다."""


@dataclass(frozen=True)
class ResidualYLimits:
    delta_y_limit: float          # 한 step 에 움직일 수 있는 |delta_y| 상한
    cumulative_y_limit: float     # |offset_y| 절대 상한

    def __post_init__(self):
        if self.delta_y_limit <= 0 or self.cumulative_y_limit <= 0:
            raise ValueError("한계값은 양수여야 한다")
        if self.delta_y_limit > self.cumulative_y_limit:
            raise ValueError(
                f"delta_y_limit({self.delta_y_limit}) 가 "
                f"cumulative_y_limit({self.cumulative_y_limit}) 보다 크다 — "
                "한 step 으로 누적 한계를 넘을 수 있는 설정이다")


def to_physical(delta_y: float) -> Tuple[float, float, float]:
    """scalar 정책 출력 → 물리 delta [0, delta_y, 0].

    x 와 declared mass 는 항상 정확히 0 이다. 이 함수만이 1D→3D 변환 지점이다.
    """
    value = float(delta_y)
    if value != value:                     # NaN
        raise ActionBoundError("delta_y 가 NaN 이다")
    return (0.0, value, 0.0)


def policy_action_from_target(target_y: float, current_y: float) -> float:
    """수집 때 기록할 정책 action. 고정 behavior target 에서 역산한다."""
    return float(target_y) - float(current_y)


def apply_residual(current_y: float, delta_y: float,
                   limits: ResidualYLimits) -> Tuple[float, Tuple[float, float, float]]:
    """(post_y, 물리 delta) 를 돌려준다. 한계 위반은 ActionBoundError.

    clip 하지 않는 이유 — clip 하면 buffer 의 policy_action 과 실제 적용된 값이
    달라져서 학습이 존재하지 않는 행동을 배운다.
    """
    physical = to_physical(delta_y)
    value = physical[1]
    if abs(value) > limits.delta_y_limit + 1e-12:
        raise ActionBoundError(
            f"delta_y {value:+.4f} 가 delta_y_limit {limits.delta_y_limit} 초과 "
            "— step 을 소비하지 않고 거부한다")
    post_y = float(current_y) + value
    if abs(post_y) > limits.cumulative_y_limit + 1e-12:
        raise ActionBoundError(
            f"누적 offset_y {post_y:+.4f} 가 cumulative_y_limit "
            f"{limits.cumulative_y_limit} 초과 — step 을 소비하지 않고 거부한다")
    return post_y, physical


def check_behavior_target(target_y: float, current_y: float,
                          limits: ResidualYLimits) -> float:
    """고정 behavior target 의 사전 안전 검사. 통과하면 delta_y 를 돌려준다."""
    delta = policy_action_from_target(target_y, current_y)
    apply_residual(current_y, delta, limits)      # 위반이면 여기서 예외
    return delta


def manifest_contract(limits: ResidualYLimits) -> dict:
    """checkpoint/schedule manifest 에 박아 둘 행동 계약."""
    return {
        "policy_action_dim": POLICY_ACTION_DIM,
        "policy_action_axes": list(POLICY_ACTION_AXES),
        "physical_action_dim": PHYSICAL_ACTION_DIM,
        "physical_action_adapter": list(PHYSICAL_ACTION_ADAPTER),
        "delta_y_limit": limits.delta_y_limit,
        "cumulative_y_limit": limits.cumulative_y_limit,
    }


def require_grid(values: Sequence[float] | None, source: str) -> Tuple[float, ...]:
    """behavior_target_y grid 를 강제한다. 없으면 수집을 거부한다 (fail-closed).

    안전 관련 값이라 코드가 임의로 기본값을 만들지 않는다.
    """
    if values is None or len(tuple(values)) == 0:
        raise ActionBoundError(
            f"behavior_target_y grid 가 비어 있다 (출처: {source}). "
            "코드가 임의로 정하지 않는다 — config 또는 승인된 artifact 로 주어야 하며, "
            "없으면 수집을 시작하지 않는다")
    grid = tuple(float(v) for v in values)
    if len(set(grid)) != len(grid):
        raise ActionBoundError(f"grid 에 중복 값이 있다: {grid}")
    return tuple(sorted(grid))
