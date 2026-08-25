#!/usr/bin/env python3
"""sequence FSM: reset 경계·carried_y 보존·neutral 복원·실패 비소비·terminal."""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import ActionBoundError, ResidualYLimits      # noqa: E402
from payload_rl.melon_sequence_fsm import (FsmContractError,               # noqa: E402
                                           MelonSequenceFsm,
                                           OperatorConfirmationRequired, Phase)

HASH = "a" * 64
LIMITS = ResidualYLimits(delta_y_limit=0.08, cumulative_y_limit=0.16)


def fresh():
    fsm = MelonSequenceFsm(limits=LIMITS, schedule_sha256=HASH, sequence_id=1)
    fsm.reset_sequence_start()
    return fsm


def run_step(fsm, delta_y):
    fsm.apply_carried()
    fsm.mark_settled()
    pre = fsm.observe()
    fsm.apply_policy_delta(delta_y)
    fsm.arrive()
    return pre, fsm.commit_step()


def main():
    # ── reset 은 sequence 시작에서만 ──
    fsm = fresh()
    assert fsm.carried_y == 0.0 and fsm.step_idx == 0
    run_step(fsm, 0.05)
    try:
        fsm.reset_sequence_start()
        raise AssertionError("중간 step 에서 reset 이 통과했다")
    except FsmContractError as exc:
        assert "sequence 시작에서만" in str(exc), exc

    # ── 중간 step 에서 carried_y 유지 ──
    assert abs(fsm.carried_y - 0.05) < 1e-12, fsm.carried_y
    fsm.add_melon()
    fsm.begin_next_step()
    assert fsm.step_idx == 1
    assert abs(fsm.carried_y - 0.05) < 1e-12, "참외 추가가 carried_y 를 지웠다"

    # ── 복귀 neutral 은 carried_y 를 보존하고, 관측은 재적용 뒤에만 ──
    fsm2 = fresh()
    run_step(fsm2, 0.06)
    assert fsm2.phase is Phase.RETURN
    fsm2.safe_return_neutral()
    assert abs(fsm2.carried_y - 0.06) < 1e-12, "neutral 이 carried_y 를 바꿨다"
    ok, why = fsm2.can_observe()
    assert not ok and "neutral" in why, (ok, why)
    fsm2.add_melon()
    fsm2.begin_next_step()
    ok, why = fsm2.can_observe()
    assert not ok, "carried_y 재적용 전에 관측이 허용됐다"
    fsm2.apply_carried()
    ok, why = fsm2.can_observe()
    assert not ok and "정착" in why, (ok, why)     # 정착 확인 전에는 불가
    fsm2.mark_settled()
    ok, why = fsm2.can_observe()
    assert ok, why
    assert abs(fsm2.observe() - 0.06) < 1e-12

    # ── abort 는 step 을 소비하지 않고 pre-step y 로 복원 ──
    fsm3 = fresh()
    fsm3.apply_carried(); fsm3.mark_settled(); fsm3.observe()
    fsm3.apply_policy_delta(0.07)
    assert abs(fsm3.carried_y - 0.07) < 1e-12
    outcome = fsm3.fail_measurement("marker_lost")
    assert not outcome.consumed and not outcome.stored and not outcome.terminal
    assert abs(fsm3.carried_y - 0.0) < 1e-12, "pre-step y 로 복원되지 않았다"
    assert fsm3.step_idx == 0 and fsm3.consumed_steps == 0
    assert fsm3.aborted_attempts == 1 and fsm3.stored_transitions == 0

    # user discard 도 동일
    fsm3.apply_carried(); fsm3.mark_settled(); fsm3.observe()
    fsm3.apply_policy_delta(0.04)
    outcome = fsm3.user_discard()
    assert not outcome.consumed and not outcome.stored
    assert fsm3.step_idx == 0 and fsm3.stored_transitions == 0

    # /set_param 실패는 운영자 확인 요구 + 미소비
    outcome = fsm3.fail_set_param("service_timeout", restore_to=0.0)
    assert outcome.requires_operator and not outcome.consumed and not outcome.stored

    # ── 한계 위반은 step 을 소비하지 않는다 ──
    fsm4 = fresh()
    fsm4.apply_carried(); fsm4.mark_settled(); fsm4.observe()
    try:
        fsm4.apply_policy_delta(0.09)
        raise AssertionError("delta 한계를 넘었는데 통과했다")
    except ActionBoundError:
        pass
    assert fsm4.consumed_steps == 0 and abs(fsm4.carried_y) < 1e-12

    # ── 전도/안전 초과는 penalty 저장 + episode terminal, 자동 재진행 금지 ──
    fsm5 = fresh()
    fsm5.apply_carried(); fsm5.mark_settled(); fsm5.observe()
    fsm5.apply_policy_delta(0.03)
    outcome = fsm5.safety_terminal("fall_detected")
    assert outcome.stored and outcome.terminal and outcome.requires_operator
    assert not outcome.consumed, "실패 sequence 가 schedule step 을 소비했다"
    assert fsm5.phase is Phase.SEQUENCE_FAILED

    # ── 8 step 완주: 마지막만 terminal, valid transition 은 8개 ──
    fsm6 = fresh()
    for step in range(8):
        if step:
            fsm6.add_melon(); fsm6.begin_next_step()
        _, outcome = run_step(fsm6, 0.02 if step % 2 == 0 else -0.02)
        assert outcome.consumed and outcome.stored
        assert outcome.terminal == (step == 7), (step, outcome)
    assert fsm6.phase is Phase.SEQUENCE_DONE
    assert fsm6.stored_transitions == 8 and fsm6.consumed_steps == 8
    assert fsm6.aborted_attempts == 0

    # ── resume 검증 ──
    fsm7 = fresh()
    run_step(fsm7, 0.05)
    fsm7.add_melon(); fsm7.begin_next_step()
    fsm7.verify_resume(schedule_sha256=HASH, sequence_id=1, step_idx=1, carried_y=0.05)
    for bad in ({"schedule_sha256": "b" * 64}, {"sequence_id": 2},
                {"step_idx": 5}, {"carried_y": 0.0}):
        kwargs = dict(schedule_sha256=HASH, sequence_id=1, step_idx=1, carried_y=0.05)
        kwargs.update(bad)
        try:
            fsm7.verify_resume(**kwargs)
            raise AssertionError(f"틀린 재개 상태가 통과했다: {bad}")
        except OperatorConfirmationRequired:
            pass

    print("PASS: melon sequence FSM contract")


if __name__ == "__main__":
    main()
