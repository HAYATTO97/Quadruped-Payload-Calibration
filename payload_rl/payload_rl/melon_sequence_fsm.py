#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v2 수집 FSM 계약 (순수 로직 — ROS·하드웨어 의존 없음).

핵심은 두 개념의 분리다 (worklog 2026-08-20 14:53):

  A. safe_return_neutral   — 수동 복귀 중 **안전을 위해** neutral offset 을 적용한다.
                             학습 context 를 초기화하는 동작이 **아니다**.
  B. reset_sequence_start  — **complete sequence 시작에서만** 수행한다.
                             carried_y 를 초기값으로 설정한다.

그래서 `ss_reset_offset_each_trial=false` 같은 전역 스위치로 처리하지 않는다. 그 방식은
"복귀 중 안전"과 "학습 경계"를 한 플래그에 묶어버려서, 안전 때문에 neutral 을 쓰면 학습
context 도 함께 지워진다.

다음 관측은 **carried_y 를 재적용하고 정착을 확인한 뒤에만** 허용한다. 이 순서를 어기면
`s_(k+1)` 의 offset_y slot 이 neutral 값이 되어 residual 의 출발점이 틀어진다.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from payload_rl.melon_action import ActionBoundError, ResidualYLimits, apply_residual


class Phase(str, Enum):
    SEQUENCE_START = "SEQUENCE_START"
    APPLY_CARRIED = "APPLY_CARRIED"      # carried_y 적용 후 정착 대기
    OBSERVE = "OBSERVE"                  # s_k 관측 가능
    DRIVE = "DRIVE"                      # 물리 delta 적용 후 직진
    ARRIVED = "ARRIVED"                  # reward 측정, pending 기록
    RETURN = "RETURN"                    # 수동 복귀 (neutral 허용)
    ADD_MELON = "ADD_MELON"              # 다음 참외 적재
    SEQUENCE_DONE = "SEQUENCE_DONE"
    SEQUENCE_FAILED = "SEQUENCE_FAILED"


class FsmContractError(RuntimeError):
    """상태 전이 계약 위반. 조용히 진행하지 않는다."""


class OperatorConfirmationRequired(RuntimeError):
    """운영자 확인 없이 다음 step 으로 갈 수 없는 상태."""


@dataclass
class StepOutcome:
    consumed: bool                 # schedule step 을 소비했는가
    stored: bool                   # transition 을 저장했는가
    terminal: bool                 # episode 를 종료했는가
    reason: str
    requires_operator: bool = False


@dataclass
class MelonSequenceFsm:
    """한 sequence 를 진행하는 상태기.

    valid transition 은 `stored=True` 인 것만 센다 — abort·실패 attempt 는 포함하지 않는다.
    """
    limits: ResidualYLimits
    schedule_sha256: str
    sequence_id: int
    sequence_start_y: float = 0.0
    neutral_y: float = 0.0
    steps_per_sequence: int = 8

    phase: Phase = Phase.SEQUENCE_START
    step_idx: int = 0
    carried_y: float = field(default=0.0)
    _pre_step_y: float = field(default=0.0)
    _applied_y: Optional[float] = field(default=None)
    _settled: bool = field(default=False)
    _neutral_active: bool = field(default=False)
    stored_transitions: int = 0
    consumed_steps: int = 0
    aborted_attempts: int = 0
    audit: List[Dict[str, object]] = field(default_factory=list)

    # ── sequence 경계 ────────────────────────────────────────────────────
    def reset_sequence_start(self) -> float:
        """complete sequence 시작에서만 호출한다. carried_y 를 초기값으로 둔다."""
        if self.phase not in (Phase.SEQUENCE_START, Phase.SEQUENCE_DONE,
                              Phase.SEQUENCE_FAILED):
            raise FsmContractError(
                f"reset_sequence_start 는 sequence 시작에서만 허용된다 "
                f"(현재 {self.phase.value}, step {self.step_idx}). 중간 step 에서 부르면 "
                "학습 context 가 끊긴다")
        self.carried_y = float(self.sequence_start_y)
        self.step_idx = 0
        self.stored_transitions = 0
        self.consumed_steps = 0
        self._pre_step_y = self.carried_y
        self._applied_y = None
        self._settled = False
        self._neutral_active = False
        self.phase = Phase.APPLY_CARRIED
        self._log("reset_sequence_start", carried_y=self.carried_y)
        return self.carried_y

    # ── carried_y 적용/정착/관측 ─────────────────────────────────────────
    def apply_carried(self) -> float:
        """carried_y 를 물리에 적용한다. 관측 전 필수 단계다."""
        if self.phase not in (Phase.APPLY_CARRIED,):
            raise FsmContractError(
                f"apply_carried 는 APPLY_CARRIED 에서만 (현재 {self.phase.value})")
        self._applied_y = float(self.carried_y)
        self._neutral_active = False
        self._settled = False
        self._log("apply_carried", carried_y=self.carried_y)
        return self._applied_y

    def mark_settled(self) -> None:
        if self._applied_y is None:
            raise FsmContractError("carried_y 를 적용하기 전에는 정착을 표시할 수 없다")
        if abs(self._applied_y - self.carried_y) > 1e-9:
            raise FsmContractError(
                f"적용된 offset({self._applied_y:+.6f}) 이 carried_y"
                f"({self.carried_y:+.6f}) 와 다르다")
        self._settled = True
        self.phase = Phase.OBSERVE

    def can_observe(self) -> Tuple[bool, str]:
        """다음 상태를 관측해도 되는가. carried_y 재적용 + 정착이 전제다."""
        if self._neutral_active:
            return False, "복귀용 neutral 이 아직 적용된 상태다 — carried_y 를 재적용해야 한다"
        if self._applied_y is None:
            return False, "carried_y 가 적용되지 않았다"
        if abs(self._applied_y - self.carried_y) > 1e-9:
            return False, "적용값이 carried_y 와 다르다"
        if not self._settled:
            return False, "정착 확인이 없다"
        if self.phase is not Phase.OBSERVE:
            return False, f"phase 가 {self.phase.value} 다"
        return True, "관측 가능"

    def observe(self) -> float:
        ok, why = self.can_observe()
        if not ok:
            raise FsmContractError(f"관측 불가: {why}")
        self._pre_step_y = float(self.carried_y)
        return self._pre_step_y

    # ── 행동 적용 ────────────────────────────────────────────────────────
    def apply_policy_delta(self, delta_y: float) -> Tuple[float, Tuple[float, float, float]]:
        """residual 을 적용한다. 한계 위반은 step 을 소비하지 않고 예외."""
        if self.phase is not Phase.OBSERVE:
            raise FsmContractError(
                f"행동은 OBSERVE 에서만 적용한다 (현재 {self.phase.value})")
        post_y, physical = apply_residual(self.carried_y, delta_y, self.limits)
        self.carried_y = post_y
        self._applied_y = post_y
        self.phase = Phase.DRIVE
        self._log("apply_policy_delta", delta_y=delta_y, post_y=post_y)
        return post_y, physical

    def arrive(self) -> None:
        if self.phase is not Phase.DRIVE:
            raise FsmContractError(f"arrive 는 DRIVE 에서만 (현재 {self.phase.value})")
        self.phase = Phase.ARRIVED

    # ── step 성공 ────────────────────────────────────────────────────────
    def commit_step(self) -> StepOutcome:
        """도착·측정이 정상인 step 을 소비한다. 마지막 step 이면 terminal."""
        if self.phase is not Phase.ARRIVED:
            raise FsmContractError(f"commit 은 ARRIVED 에서만 (현재 {self.phase.value})")
        self.consumed_steps += 1
        self.stored_transitions += 1
        terminal = self.step_idx >= self.steps_per_sequence - 1
        self._log("commit_step", step_idx=self.step_idx, post_y=self.carried_y,
                  terminal=terminal)
        if terminal:
            self.phase = Phase.SEQUENCE_DONE
            return StepOutcome(True, True, True, "sequence_done")
        self.phase = Phase.RETURN
        return StepOutcome(True, True, False, "step_committed")

    # ── 복귀 / 다음 참외 ─────────────────────────────────────────────────
    def safe_return_neutral(self) -> float:
        """복귀 중 안전용 neutral. carried_y 는 **보존**된다."""
        if self.phase not in (Phase.RETURN, Phase.ADD_MELON):
            raise FsmContractError(
                f"neutral 은 복귀 구간에서만 (현재 {self.phase.value})")
        self._neutral_active = True
        self._applied_y = float(self.neutral_y)
        self._settled = False
        self._log("safe_return_neutral", neutral_y=self.neutral_y,
                  carried_y_preserved=self.carried_y)
        return self.neutral_y

    def add_melon(self) -> None:
        if self.phase is not Phase.RETURN:
            raise FsmContractError(f"참외 적재는 RETURN 이후다 (현재 {self.phase.value})")
        self.phase = Phase.ADD_MELON

    def begin_next_step(self) -> int:
        """다음 step 으로 넘어간다. carried_y 재적용 단계로 들어간다."""
        if self.phase is not Phase.ADD_MELON:
            raise FsmContractError(
                f"begin_next_step 은 ADD_MELON 뒤에만 (현재 {self.phase.value})")
        self.step_idx += 1
        self.phase = Phase.APPLY_CARRIED
        self._settled = False
        self._log("begin_next_step", step_idx=self.step_idx, carried_y=self.carried_y)
        return self.step_idx

    # ── 실패 처리 ────────────────────────────────────────────────────────
    def fail_measurement(self, reason: str) -> StepOutcome:
        """marker/기록/측정 실패 — 미저장·미소비, pre-step carried_y 복원, 같은 step 재시도."""
        self.carried_y = float(self._pre_step_y)
        self.aborted_attempts += 1
        self._applied_y = None
        self._settled = False
        self._neutral_active = False
        self.phase = Phase.APPLY_CARRIED
        self._log("fail_measurement", reason=reason, restored_y=self.carried_y)
        return StepOutcome(False, False, False, f"measurement_failed:{reason}")

    def fail_set_param(self, reason: str, restore_to: float) -> StepOutcome:
        """/set_param 실패 — fail-closed. 적용 전 값으로 best-effort 복원 후 운영자 확인."""
        self.carried_y = float(restore_to)
        self.aborted_attempts += 1
        self._applied_y = None
        self._settled = False
        self.phase = Phase.APPLY_CARRIED
        self._log("fail_set_param", reason=reason, restored_y=self.carried_y,
                  requires_operator=True)
        return StepOutcome(False, False, False, f"set_param_failed:{reason}",
                           requires_operator=True)

    def user_discard(self, reason: str = "operator") -> StepOutcome:
        """사용자 discard — 미저장·미소비, 같은 step 유지."""
        self.carried_y = float(self._pre_step_y)
        self.aborted_attempts += 1
        self._applied_y = None
        self._settled = False
        self._neutral_active = False
        self.phase = Phase.APPLY_CARRIED
        self._log("user_discard", reason=reason, restored_y=self.carried_y)
        return StepOutcome(False, False, False, f"user_discard:{reason}")

    def safety_terminal(self, reason: str) -> StepOutcome:
        """전도·안전 한계 초과 — penalty transition 저장 + episode terminal. 자동 재진행 금지."""
        self.stored_transitions += 1
        self.phase = Phase.SEQUENCE_FAILED
        self._log("safety_terminal", reason=reason, step_idx=self.step_idx)
        return StepOutcome(False, True, True, f"safety_terminal:{reason}",
                           requires_operator=True)

    # ── 재개 ─────────────────────────────────────────────────────────────
    def verify_resume(self, *, schedule_sha256: str, sequence_id: int,
                      step_idx: int, carried_y: float) -> None:
        """restart/resume 시 schedule·위치·carried_y 가 일치하는지 확인한다."""
        problems = []
        if schedule_sha256 != self.schedule_sha256:
            problems.append(f"schedule hash {schedule_sha256[:12]} != "
                            f"{self.schedule_sha256[:12]}")
        if sequence_id != self.sequence_id:
            problems.append(f"sequence_id {sequence_id} != {self.sequence_id}")
        if step_idx != self.step_idx:
            problems.append(f"step_idx {step_idx} != {self.step_idx}")
        if abs(carried_y - self.carried_y) > 1e-6:
            problems.append(f"carried_y {carried_y:+.6f} != {self.carried_y:+.6f}")
        if problems:
            raise OperatorConfirmationRequired(
                "재개 상태가 맞지 않는다: " + "; ".join(problems) +
                " — 운영자 확인 없이 진행하지 않는다")

    def _log(self, event: str, **detail) -> None:
        self.audit.append({"event": event, "phase": self.phase.value,
                           "sequence_id": self.sequence_id, **detail})
