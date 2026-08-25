#!/usr/bin/env python3
"""1D residual-y → 3D 물리 adapter: x/mass 고정, 경계 fail-closed, grid 강제."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import (ActionBoundError, POLICY_ACTION_AXES,   # noqa: E402
                                     POLICY_ACTION_DIM, PHYSICAL_ACTION_DIM,
                                     ResidualYLimits, apply_residual,
                                     check_behavior_target, manifest_contract,
                                     policy_action_from_target, require_grid,
                                     to_physical)


def main():
    assert POLICY_ACTION_DIM == 1 and POLICY_ACTION_AXES == ("delta_y",)
    assert PHYSICAL_ACTION_DIM == 3

    # ── scalar dy → [0, dy, 0]; x/mass 는 항상 정확히 0 ──
    for dy in (-0.08, -0.001, 0.0, 0.0345, 0.08):
        physical = to_physical(dy)
        assert physical[0] == 0.0 and physical[2] == 0.0, physical
        assert physical[1] == dy
        assert len(physical) == 3

    limits = ResidualYLimits(delta_y_limit=0.08, cumulative_y_limit=0.16)

    # ── 정상 누적 ──
    post, physical = apply_residual(0.0, 0.05, limits)
    assert abs(post - 0.05) < 1e-12 and physical == (0.0, 0.05, 0.0)
    post2, _ = apply_residual(post, 0.05, limits)
    assert abs(post2 - 0.10) < 1e-12

    # ── delta 한계 초과 = fail-closed (clip 하지 않는다) ──
    try:
        apply_residual(0.0, 0.09, limits)
        raise AssertionError("delta 한계를 넘었는데 통과했다")
    except ActionBoundError as exc:
        assert "delta_y_limit" in str(exc), exc

    # ── 누적 한계 초과 = fail-closed ──
    try:
        apply_residual(0.12, 0.06, limits)      # delta 는 OK, 누적 0.18 초과
        raise AssertionError("누적 한계를 넘었는데 통과했다")
    except ActionBoundError as exc:
        assert "cumulative_y_limit" in str(exc), exc

    # 경계값은 정확히 허용
    assert abs(apply_residual(0.08, 0.08, limits)[0] - 0.16) < 1e-12
    assert abs(apply_residual(0.0, -0.08, limits)[0] + 0.08) < 1e-12

    # ── NaN 거부 ──
    try:
        to_physical(float("nan"))
        raise AssertionError("NaN 이 통과했다")
    except ActionBoundError:
        pass

    # ── delta_y_limit > cumulative_y_limit 인 설정 자체를 거부 ──
    try:
        ResidualYLimits(delta_y_limit=0.2, cumulative_y_limit=0.1)
        raise AssertionError("한 step 으로 누적 한계를 넘는 설정이 통과했다")
    except ValueError as exc:
        assert "cumulative_y_limit" in str(exc), exc

    # ── 고정 behavior target 역산 ──
    assert abs(policy_action_from_target(0.03, -0.02) - 0.05) < 1e-12
    assert abs(check_behavior_target(0.03, -0.02, limits) - 0.05) < 1e-12
    try:
        check_behavior_target(0.09, -0.02, limits)     # 이동 0.11 > 0.08
        raise AssertionError("도달 불가한 target 이 통과했다")
    except ActionBoundError as exc:
        assert "delta_y_limit" in str(exc), exc

    # ── grid fail-closed ──
    for empty in (None, [], ()):
        try:
            require_grid(empty, "test")
            raise AssertionError(f"빈 grid({empty!r}) 가 통과했다")
        except ActionBoundError as exc:
            assert "fail" in str(exc) or "없으면" in str(exc), exc
    assert require_grid([0.03, -0.03, 0.0], "test") == (-0.03, 0.0, 0.03)
    try:
        require_grid([0.03, 0.03], "test")
        raise AssertionError("중복 grid 가 통과했다")
    except ActionBoundError:
        pass

    # ── manifest 계약 ──
    contract = manifest_contract(limits)
    assert contract["policy_action_dim"] == 1
    assert contract["policy_action_axes"] == ["delta_y"]
    assert contract["physical_action_dim"] == 3
    assert contract["physical_action_adapter"] == [0, "delta_y", 0]
    assert contract["delta_y_limit"] == 0.08
    assert contract["cumulative_y_limit"] == 0.16

    print("PASS: melon 1D residual-y action adapter")


if __name__ == "__main__":
    main()
