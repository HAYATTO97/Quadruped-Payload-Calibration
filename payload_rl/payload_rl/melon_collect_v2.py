#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v2 수집 런너 (하드웨어 어댑터 주입식).

ROS 를 직접 import 하지 않는다. 실제 센서·`/set_param`·주행은 `RobotAdapter` 프로토콜로
주입받고, 이 모듈은 **순서와 계약만** 강제한다. 그래서 hardware-free 테스트가 가능하다.

한 step 의 순서 (worklog 2026-08-20 14:53):
    carried_y 적용 → 정착 → s_k 관측 → 정책/고정 target 의 delta_y → 물리 [0,dy,0]
    → 직진 → 도착 reward → pending journal → (복귀·neutral 허용) → 참외 추가
    → carried_y 재적용·정착 → s_(k+1) 관측 → transition 완성 → buffer push

수집 중 online SAC action 선택을 하지 않는다. 모든 step 에서 schedule 의
`behavior_target_y` 를 쓰고 `delta_y = behavior_target_y - current_y` 를 기록한다.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from payload_rl.melon_action import (ActionBoundError, ResidualYLimits,
                                     check_behavior_target)
from payload_rl.melon_buffer import (DurableTransitionLog, MelonReplayBufferV2,
                                     MelonTransition)
from payload_rl.melon_features import FeatureSpec
from payload_rl.melon_pending import (PendingJournal, PendingJournalError,
                                      PendingRecord)
from payload_rl.melon_sequence import SequenceStep
from payload_rl.melon_sequence_fsm import (MelonSequenceFsm,
                                           OperatorConfirmationRequired,
                                           StepOutcome)

ONLINE_POLICY_FORBIDDEN = (
    "수집 중 online SAC action 선택은 금지다 — first-32 random warmup, 현재 buffer 로 "
    "만든 정책 action, 진행에 따라 정책으로 바뀌는 수집 모두 해당한다. 모든 step 은 "
    "schedule 의 behavior_target_y 를 쓴다")


class SetParamFailure(RuntimeError):
    """`/set_param` 실패. fail-closed 로 step 을 소비하지 않는다."""


class MeasurementFailure(RuntimeError):
    """marker/기록/측정 실패. step 을 소비하지 않고 같은 step 을 재시도한다."""


class SafetyLimitExceeded(RuntimeError):
    """전도 또는 안전 한계 초과. penalty transition + episode terminal."""


class OperatorDiscard(RuntimeError):
    """사용자 discard. 미저장·미소비, 같은 step 유지."""


class PendingCompletionRequired(RuntimeError):
    """도착·pending 기록은 끝났는데 그 뒤 단계가 실패했다.

    step 은 이미 소비됐고 `(s,a,r)` 은 journal 에 남아 있다. 같은 step 을 다시 돌리면
    안 된다 (측정이 두 번 들어간다). pending 을 **운영자 확인 후** 완성하거나 invalid 로
    처리해야 한다.
    """


class RobotAdapter(Protocol):
    """실제 하드웨어 경계. 구현체가 ROS 를 다룬다."""

    def set_offset(self, offset_x: float, offset_y: float,
                   declared_mass_kg: float) -> None: ...
    def wait_settled(self) -> None: ...
    def observe_raw_state(self) -> np.ndarray: ...        # (35,)
    def drive_forward(self) -> None: ...
    def measure_reward(self) -> Tuple[float, float]: ...  # (reward, d_lateral)
    def prompt_add_melon(self, step: SequenceStep) -> None: ...
    def confirm(self, message: str) -> bool: ...


@dataclass
class CollectionConfig:
    limits: ResidualYLimits
    fixed_offset_x: float
    fixed_declared_mass_kg: float
    safe_return_neutral_y: float
    sequence_start_y: float
    schedule_sha256: str
    safety_penalty_reward: float = -50.0
    use_neutral_on_return: bool = True


@dataclass
class StepReport:
    sequence_id: int
    step_idx: int
    outcome: StepOutcome
    pre_y: float
    post_y: float
    delta_y: float
    reward: Optional[float] = None


class MelonSequenceCollector:
    """schedule 을 따라 sequence 를 수집한다. 정책은 쓰지 않는다."""

    def __init__(self, adapter: RobotAdapter, config: CollectionConfig,
                 spec: FeatureSpec, buffer: MelonReplayBufferV2,
                 journal: PendingJournal,
                 durable_log: Optional[DurableTransitionLog] = None):
        self.adapter = adapter
        self.durable_log = durable_log
        self.config = config
        self.spec = spec
        self.buffer = buffer
        self.journal = journal
        self.reports: List[StepReport] = []
        self._trial_uid = 0

    # ── 안전 래퍼 ────────────────────────────────────────────────────────
    def _set_offset(self, fsm: MelonSequenceFsm, value: float,
                    restore_to: float) -> None:
        try:
            self.adapter.set_offset(self.config.fixed_offset_x, value,
                                    self.config.fixed_declared_mass_kg)
        except Exception as exc:                       # noqa: BLE001 — fail-closed
            outcome = fsm.fail_set_param(str(exc), restore_to=restore_to)
            try:                                       # best-effort 복원
                self.adapter.set_offset(self.config.fixed_offset_x, restore_to,
                                        self.config.fixed_declared_mass_kg)
            except Exception:                          # noqa: BLE001
                pass
            acknowledged = bool(self.adapter.confirm(
                f"/set_param 실패({exc}) — 적용 전 값 {restore_to:+.4f} 로 복원 시도. "
                "운영자 확인이 필요하다"))
            # 감사 기록을 남긴다 — 실패 attempt 도 추적 가능해야 한다
            # (단 valid transition 수에는 들어가지 않는다: consumed=stored=False)
            self.reports.append(StepReport(
                fsm.sequence_id, fsm.step_idx, outcome,
                pre_y=restore_to, post_y=fsm.carried_y, delta_y=0.0))
            if not acknowledged:
                raise OperatorConfirmationRequired(
                    f"/set_param 실패({exc}) 에 대한 운영자 확인이 없다 — "
                    "자동 재시도하지 않는다")
            raise SetParamFailure(outcome.reason) from exc

    def _set_offset_raw(self, value: float) -> None:
        """FSM 실패 전이 없이 적용만 한다. step 이 이미 소비된 뒤에 쓴다."""
        self.adapter.set_offset(self.config.fixed_offset_x, value,
                                self.config.fixed_declared_mass_kg)

    def _apply_and_settle(self, fsm: MelonSequenceFsm, value: float) -> None:
        self._set_offset(fsm, value, restore_to=fsm.carried_y)
        fsm.apply_carried()
        self.adapter.wait_settled()
        fsm.mark_settled()

    # ── 한 step ──────────────────────────────────────────────────────────
    def run_step(self, fsm: MelonSequenceFsm, step: SequenceStep,
                 next_step: Optional[SequenceStep]) -> StepReport:
        """schedule 한 행을 수행한다. 실패 계약은 전부 여기서 분기한다."""
        if step.step_idx != fsm.step_idx or step.sequence_id != fsm.sequence_id:
            raise OperatorConfirmationRequired(
                f"schedule({step.sequence_id}/{step.step_idx}) 와 FSM"
                f"({fsm.sequence_id}/{fsm.step_idx}) 위치가 다르다")
        pre_y = fsm.carried_y

        # 사전 안전 검사 — 한계 위반이면 step 을 소비하지 않는다
        try:
            delta_y = check_behavior_target(step.behavior_target_y, pre_y,
                                            self.config.limits)
        except ActionBoundError as exc:
            outcome = fsm.fail_measurement(f"behavior_target_rejected:{exc}")
            report = StepReport(step.sequence_id, step.step_idx, outcome,
                                pre_y, pre_y, 0.0)
            self.reports.append(report)
            raise MeasurementFailure(str(exc)) from exc

        if fsm.phase.value == "APPLY_CARRIED":
            self._apply_and_settle(fsm, pre_y)
        raw_state = np.asarray(self.adapter.observe_raw_state(), dtype=np.float32)
        fsm.observe()
        policy_state = self.spec.select(raw_state)

        post_y, physical = fsm.apply_policy_delta(delta_y)
        self._set_offset(fsm, post_y, restore_to=pre_y)
        # 새 offset 을 적용한 뒤 **전진 전에 정착을 기다린다.** 이걸 빼면 보정이 자세에
        # 반영되기 전에 걷기 시작해서, 측정한 횡편차가 적용한 offset 의 결과가 아니다.
        self.adapter.wait_settled()
        self._trial_uid += 1

        try:
            self.adapter.drive_forward()
            reward, d_lateral = self.adapter.measure_reward()
        except SafetyLimitExceeded as exc:
            return self._store_safety_penalty(fsm, step, raw_state, policy_state,
                                              pre_y, post_y, delta_y, physical, exc)
        except OperatorDiscard as exc:
            outcome = fsm.user_discard(str(exc))
            report = StepReport(step.sequence_id, step.step_idx, outcome,
                                pre_y, fsm.carried_y, delta_y)
            self.reports.append(report)
            return report
        except Exception as exc:                       # noqa: BLE001
            outcome = fsm.fail_measurement(str(exc))
            report = StepReport(step.sequence_id, step.step_idx, outcome,
                                pre_y, fsm.carried_y, delta_y)
            self.reports.append(report)
            if not bool(self.adapter.confirm(
                    f"측정 실패({exc}) — sequence {step.sequence_id} step "
                    f"{step.step_idx} 를 같은 조건으로 재시도할까")):
                raise OperatorConfirmationRequired(
                    f"측정 실패({exc}) 재시도에 대한 운영자 확인이 없다") from exc
            raise MeasurementFailure(str(exc)) from exc

        fsm.arrive()
        record = PendingRecord(
            sequence_id=step.sequence_id, step_idx=step.step_idx,
            schedule_sha256=self.config.schedule_sha256, pre_y=pre_y, post_y=post_y,
            behavior_target_y=step.behavior_target_y, policy_action_delta_y=delta_y,
            reward=float(reward), raw_reward=float(reward), d_lateral=float(d_lateral),
            raw_state=[float(v) for v in raw_state],
            selected_policy_state=[float(v) for v in policy_state],
            physical_delta_3d=[float(v) for v in physical], trial_uid=self._trial_uid,
            metadata=self._metadata(step))
        self.journal.write(record)
        outcome = fsm.commit_step()

        # ── 여기서부터는 step 이 **이미 소비**됐다 ──
        # 실패해도 같은 step 을 다시 돌리면 측정이 두 번 들어간다. pending 을 남긴 채
        # 운영자 확인을 요구한다 (PendingCompletionRequired).
        try:
            if outcome.terminal:
                # 마지막 step — 도착 후 terminal transition 으로 즉시 저장한다
                self._push(record, next_raw=raw_state, next_policy=policy_state,
                           sequence_done=True, step=step)
            else:
                if self.config.use_neutral_on_return:
                    fsm.safe_return_neutral()
                    self._set_offset_raw(self.config.safe_return_neutral_y)
                fsm.add_melon()
                if next_step is not None:
                    self.adapter.prompt_add_melon(next_step)
                fsm.begin_next_step()
                # 다음 관측 전에 carried_y 를 반드시 재적용·정착시킨다
                self._set_offset_raw(fsm.carried_y)
                fsm.apply_carried()
                self.adapter.wait_settled()
                fsm.mark_settled()
                next_raw = np.asarray(self.adapter.observe_raw_state(),
                                      dtype=np.float32)
                self._push(record, next_raw=next_raw,
                           next_policy=self.spec.select(next_raw),
                           sequence_done=False, step=step)
        except Exception as exc:                       # noqa: BLE001
            self.journal.audit("completion_failed", {
                "sequence_id": step.sequence_id, "step_idx": step.step_idx,
                "reason": str(exc), "retry_same_step": False})
            self.adapter.confirm(
                f"sequence {step.sequence_id} step {step.step_idx}: 도착·측정은 끝났고 "
                f"pending 에 남았으나 이후 단계가 실패했다({exc}). 같은 step 을 다시 "
                "돌리지 않는다 — pending 을 운영자 확인 후 완성하거나 invalid 로 "
                "처리해야 한다")
            raise PendingCompletionRequired(
                f"step {step.step_idx} 완성 실패: {exc}") from exc
        # 같은 프로세스에서 도착→완성까지 이어졌으므로 확인이 이미 성립한다.
        # (재개 경로는 resume_guard → 운영자 확인 → complete_pending 을 쓴다.)
        self.journal.complete(operator_confirmed=True, reason="inline_completion")

        report = StepReport(step.sequence_id, step.step_idx, outcome, pre_y, post_y,
                            delta_y, float(reward))
        self.reports.append(report)
        return report

    def _store_safety_penalty(self, fsm, step, raw_state, policy_state, pre_y,
                              post_y, delta_y, physical, exc) -> StepReport:
        """전도/안전 초과 — penalty 를 저장하고 episode 를 종료한다. 자동 재진행 금지."""
        outcome = fsm.safety_terminal(str(exc))
        self.buffer.push(MelonTransition(
            raw_state=raw_state, selected_policy_state=policy_state,
            policy_action_delta_y=delta_y, physical_delta_3d=tuple(physical),
            reward=self.config.safety_penalty_reward,
            raw_reward=self.config.safety_penalty_reward,
            actual_next_raw_state=raw_state, actual_next_policy_state=policy_state,
            sequence_done=True, sequence_id=step.sequence_id, step_idx=step.step_idx,
            trial_uid=self._trial_uid, pre_y=pre_y, post_y=post_y,
            behavior_target_y=step.behavior_target_y, success=False,
            reason=f"safety_terminal:{exc}", schedule_sha256=self.config.schedule_sha256,
            d_lateral=float("nan"), metadata=self._metadata(step)))
        self.adapter.confirm(f"안전 한계 초과({exc}) — sequence "
                             f"{step.sequence_id} 실패. 자동 재진행하지 않는다")
        report = StepReport(step.sequence_id, step.step_idx, outcome, pre_y, post_y,
                            delta_y, self.config.safety_penalty_reward)
        self.reports.append(report)
        return report

    def _push(self, record: PendingRecord, *, next_raw: np.ndarray,
              next_policy: np.ndarray, sequence_done: bool,
              step: SequenceStep) -> None:
        transition = MelonTransition(
            raw_state=np.asarray(record.raw_state, dtype=np.float32),
            selected_policy_state=np.asarray(record.selected_policy_state,
                                             dtype=np.float32),
            policy_action_delta_y=record.policy_action_delta_y,
            physical_delta_3d=tuple(record.physical_delta_3d),
            reward=record.reward, raw_reward=record.raw_reward,
            actual_next_raw_state=np.asarray(next_raw, dtype=np.float32),
            actual_next_policy_state=np.asarray(next_policy, dtype=np.float32),
            sequence_done=sequence_done, sequence_id=record.sequence_id,
            step_idx=record.step_idx, trial_uid=record.trial_uid,
            pre_y=record.pre_y, post_y=record.post_y,
            behavior_target_y=record.behavior_target_y, success=True,
            reason="success", schedule_sha256=record.schedule_sha256,
            d_lateral=record.d_lateral, metadata=self._metadata(step))
        # 영속 로그에 **먼저** fsync 로 남긴다. 메모리 buffer 만 채우고 pending 을 지우면
        # 최종 save() 전에 죽을 때 이미 완성된 valid transition 을 잃는다.
        if self.durable_log is not None:
            self.durable_log.append(transition)
        self.buffer.push(transition)

    def _metadata(self, step: SequenceStep) -> Dict[str, object]:
        """true mass·참외 ID 는 **metadata 에만** 남긴다 (정책 상태에는 없다)."""
        return {"added_melon_id": step.added_melon_id,
                "cumulative_melon_ids": "+".join(step.cumulative_melon_ids),
                "added_mass_g": step.added_mass_g,
                "logged_true_mass_kg": step.logged_true_mass_kg,
                "panel_repeat": step.panel_repeat}

    # ── sequence 하나 ────────────────────────────────────────────────────
    def run_sequence(self, steps: Sequence[SequenceStep],
                     max_retries: int = 3) -> List[StepReport]:
        fsm = MelonSequenceFsm(
            limits=self.config.limits, schedule_sha256=self.config.schedule_sha256,
            sequence_id=steps[0].sequence_id,
            sequence_start_y=self.config.sequence_start_y,
            neutral_y=self.config.safe_return_neutral_y)
        fsm.reset_sequence_start()
        out: List[StepReport] = []
        index = 0
        retries = 0
        while index < len(steps):
            step = steps[index]
            nxt = steps[index + 1] if index + 1 < len(steps) else None
            try:
                report = self.run_step(fsm, step, nxt)
            except PendingCompletionRequired:
                raise                                  # step 재시도 금지
            except (MeasurementFailure, SetParamFailure):
                retries += 1
                if retries > max_retries:
                    raise OperatorConfirmationRequired(
                        f"sequence {step.sequence_id} step {step.step_idx} 재시도 "
                        f"{max_retries}회 초과 — 운영자 확인이 필요하다")
                continue                              # 같은 step 재시도
            out.append(report)
            if report.outcome.terminal:
                break
            if report.outcome.consumed:
                retries = 0
                index += 1
        return out

    # ── 재개 ─────────────────────────────────────────────────────────────
    def resume_guard(self, *, expected_sequence_id: int, expected_step_idx: int,
                     carried_y: float) -> Tuple[bool, str]:
        """남은 pending 을 검사한다. 자동 소비하지 않는다."""
        return self.journal.inspect_for_resume(
            schedule_sha256=self.config.schedule_sha256,
            expected_sequence_id=expected_sequence_id,
            expected_step_idx=expected_step_idx, carried_y=carried_y)

    def complete_pending(self, step: SequenceStep, *, next_raw: np.ndarray,
                         next_policy: np.ndarray, sequence_done: bool,
                         operator_confirmed: bool) -> None:
        """검증된 pending 을 **운영자 확인 후** 완성한다 (재개 경로).

        `resume_guard()` 가 True 를 준 뒤에만 부른다. operator_confirmed 가 False 면
        journal 이 거부한다 — 자동 성공 처리 금지 계약이 여기서 지켜진다.
        """
        record = self.journal.read()
        if record is None:
            raise PendingJournalError("완성할 pending 이 없다")
        if (record.sequence_id, record.step_idx) != (step.sequence_id, step.step_idx):
            raise OperatorConfirmationRequired(
                f"pending({record.sequence_id}/{record.step_idx}) 과 "
                f"schedule({step.sequence_id}/{step.step_idx}) 이 다르다")
        # 확인 검사를 **먼저** 한다. push 를 앞세우면 거부된 완성도 buffer·영속 로그에
        # 들어가서, "자동 성공 처리 금지" 계약이 데이터 층에서 깨진다.
        if not operator_confirmed:
            raise PendingJournalError(
                "pending 완성은 운영자 확인이 필요하다 — 자동으로 성공 처리하지 않는다")
        self._push(record, next_raw=next_raw, next_policy=next_policy,
                   sequence_done=sequence_done, step=step)
        self.journal.complete(operator_confirmed=True, reason="resume_completion")
