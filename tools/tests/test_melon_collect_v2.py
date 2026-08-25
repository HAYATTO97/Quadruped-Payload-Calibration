#!/usr/bin/env python3
"""수집 런너: 고정 behavior action, 순서 계약, 실패 비소용, pending 흐름 (하드웨어 없음)."""

import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import ResidualYLimits                            # noqa: E402
from payload_rl.melon_buffer import (DurableTransitionLog,                     # noqa: E402
                                     MelonReplayBufferV2)
from payload_rl.melon_collect_v2 import (CollectionConfig, MeasurementFailure,  # noqa: E402
                                         MelonSequenceCollector, OperatorDiscard,
                                         PendingCompletionRequired,
                                         SafetyLimitExceeded, SetParamFailure)
from payload_rl.melon_features import FeatureSpec, OFFSET_Y_INDEX              # noqa: E402
from payload_rl.melon_pending import PendingJournal                            # noqa: E402
from payload_rl.melon_protocol import load_registry                            # noqa: E402
from payload_rl.melon_sequence import build_schedule                           # noqa: E402
from payload_rl.melon_sequence_fsm import (MelonSequenceFsm,                   # noqa: E402
                                           OperatorConfirmationRequired)

GRID = [-0.06, -0.03, 0.0, 0.03, 0.06]
LIMITS = ResidualYLimits(delta_y_limit=0.08, cumulative_y_limit=0.16)
SPEC = FeatureSpec(indices=(0, 1, OFFSET_Y_INDEX), names=("roll", "pitch", "offset_y"),
                   g2_source="synthetic", g2_effect_min=0.8, g2_stable_min=6)


class FakeRobot:
    """주입식 하드웨어 대역. 적용된 offset 을 상태에 반영해 순서 위반을 잡는다."""

    def __init__(self):
        self.applied = []
        self.offset_y = 0.0
        self.settled = False
        self.settled_at = []          # 정착을 기다린 시점의 offset
        self.drives = 0
        self.drive_offsets = []       # 전진 시점의 offset (정착 여부 확인용)
        self.drove_unsettled = []     # 정착 없이 전진한 사례
        self.prompts = []
        self.confirms = []
        self.confirm_reply = True
        self.fail_set_param_at = None
        self.fail_measure_at = None
        self.raise_safety_at = None
        self.raise_discard_at = None
        self._n_measure = 0

    def set_offset(self, ox, oy, mass):
        assert ox == 0.0 and mass == 8.0, (ox, mass)
        if self.fail_set_param_at is not None and len(self.applied) == self.fail_set_param_at:
            self.fail_set_param_at = None
            raise RuntimeError("service timeout")
        self.applied.append(oy)
        self.offset_y = oy
        self.settled = False

    def wait_settled(self):
        self.settled = True
        self.settled_at.append(self.offset_y)

    def observe_raw_state(self):
        assert self.settled, "정착 확인 전에 관측했다"
        state = np.zeros(35, np.float32)
        state[0], state[1] = 0.1, 2.5
        state[OFFSET_Y_INDEX] = self.offset_y      # 관측이 실제 적용값을 본다
        return state

    def drive_forward(self):
        self.drives += 1
        self.drive_offsets.append(self.offset_y)
        if not self.settled:
            self.drove_unsettled.append(self.offset_y)

    def measure_reward(self):
        self._n_measure += 1
        if self.raise_safety_at == self._n_measure:
            raise SafetyLimitExceeded("fall_detected")
        if self.raise_discard_at == self._n_measure:
            raise OperatorDiscard("operator")
        if self.fail_measure_at == self._n_measure:
            raise RuntimeError("marker_lost")
        return -0.1 - 0.01 * self._n_measure, 0.03

    def prompt_add_melon(self, step):
        self.prompts.append((step.sequence_id, step.step_idx, step.added_melon_id))

    def confirm(self, message):
        self.confirms.append(message)
        return self.confirm_reply


def setup(tmp, robot=None):
    reg = load_registry(os.path.join(ROOT, "experiments", "melon_202608", "melons.json"))
    rows = build_schedule(reg.masses_g, reg.baseline_kg, target_grid=GRID,
                          sequence_start_y=0.0, delta_y_limit=0.08,
                          cumulative_y_limit=0.16, panel_repeats=1, seed=20260820,
                          training_ids=reg.training_ids)
    digest = "1" * 64
    buffer = MelonReplayBufferV2(policy_state_dim=SPEC.dim, schedule_sha256=digest)
    journal = PendingJournal(tmp)
    config = CollectionConfig(limits=LIMITS, fixed_offset_x=0.0,
                              fixed_declared_mass_kg=8.0, safe_return_neutral_y=0.0,
                              sequence_start_y=0.0, schedule_sha256=digest)
    bot = robot or FakeRobot()
    log = DurableTransitionLog(os.path.join(tmp, "transitions.jsonl"))
    collector = MelonSequenceCollector(bot, config, SPEC, buffer, journal,
                                       durable_log=log)
    collector.durable_log_path = log.path
    return rows, collector, bot, buffer, journal


def main():
    tmp = tempfile.mkdtemp(prefix="melon_collect_")
    try:
        # ── 정상 sequence 완주 ──
        rows, collector, bot, buffer, journal = setup(tmp)
        seq1 = [r for r in rows if r.sequence_id == 1]
        reports = collector.run_sequence(seq1)
        assert len(reports) == 8, len(reports)
        assert all(r.outcome.consumed and r.outcome.stored for r in reports)
        assert reports[-1].outcome.terminal and not any(r.outcome.terminal
                                                        for r in reports[:-1])
        assert len(buffer) == 8, len(buffer)
        assert journal.read() is None, "완료 후 pending 이 남았다"
        assert bot.drives == 8

        arrays = buffer.arrays()
        # 고정 behavior target 을 그대로 따랐다
        assert np.allclose(arrays["behavior_target_y"],
                           [s.behavior_target_y for s in seq1], atol=1e-6)
        # delta_y = target - pre_y
        assert np.allclose(arrays["policy_action_delta_y"].reshape(-1),
                           arrays["behavior_target_y"] - arrays["pre_y"], atol=1e-6)
        # x/mass delta 는 항상 0
        assert np.all(arrays["physical_delta_3d"][:, 0] == 0)
        assert np.all(arrays["physical_delta_3d"][:, 2] == 0)
        # carried offset 이 이어진다: post_y[k] == pre_y[k+1]
        assert np.allclose(arrays["post_y"][:-1], arrays["pre_y"][1:], atol=1e-9)
        assert abs(arrays["pre_y"][0]) < 1e-12
        # done 은 마지막만
        assert arrays["sequence_done"].tolist() == [False] * 7 + [True]
        # 실제 next_state 가 0 이 아니고, 중간 step 의 next offset_y 가 carried_y 다
        nxt = arrays["actual_next_policy_state"]
        assert np.allclose(nxt[:7, 2], arrays["post_y"][:7], atol=1e-6), \
            "다음 관측이 carried_y 재적용 뒤가 아니다"
        # 복귀 neutral 이 실제로 쓰였고 그 뒤 carried_y 가 복원됐다
        assert 0.0 in bot.applied
        # 참외 추가 프롬프트는 7회 (step 1~7)
        assert len(bot.prompts) == 7, bot.prompts
        assert [p[1] for p in bot.prompts] == list(range(1, 8))
        # true mass 는 metadata 에만
        assert all("logged_true_mass_kg" in r.metadata for r in buffer.rows)
        policy = arrays["selected_policy_state"]
        masses = np.array([r.metadata["logged_true_mass_kg"] for r in buffer.rows])
        for col in range(policy.shape[1]):
            assert not np.allclose(policy[:, col], masses)

        # ── (1) 새 offset 적용 후 전진 전에 정착을 기다린다 ──
        assert not bot.drove_unsettled, f"정착 없이 전진했다: {bot.drove_unsettled}"
        assert np.allclose(bot.drive_offsets, arrays["post_y"], atol=1e-9), \
            "전진 시점 offset 이 post_y 가 아니다"
        for post in arrays["post_y"]:                 # float32 저장이라 1e-6 허용
            assert any(abs(v - float(post)) < 1e-6 for v in bot.settled_at), \
                f"post_y {post:+.4f} 에 대한 정착 대기가 없다"

        # ── (4) 완성된 transition 이 파일로 즉시 남는다 (fsync) ──
        log_path = collector.durable_log_path
        assert os.path.exists(log_path), "영속 로그가 없다"
        lines = [l for l in open(log_path, encoding="utf-8").read().splitlines() if l]
        assert len(lines) == 8, len(lines)
        recovered = DurableTransitionLog(log_path).replay(SPEC.dim, "1" * 64)
        assert len(recovered) == 8
        ra = recovered.arrays()
        for key in ("post_y", "pre_y", "reward", "behavior_target_y"):
            assert np.allclose(ra[key], arrays[key], atol=1e-6), key
        assert ra["sequence_done"].tolist() == [False] * 7 + [True]
        # 중복 append 는 replay 에서 걸러진다
        DurableTransitionLog(log_path).append(recovered.rows[0])
        assert len(DurableTransitionLog(log_path).replay(SPEC.dim, "1" * 64)) == 8

        # ── (3) pending 완성은 운영자 확인 없이는 거부된다 ──
        from payload_rl.melon_pending import PendingJournalError
        probe_dir = tempfile.mkdtemp(dir=tmp)
        rowsP, collectorP, botP, bufferP, journalP = setup(probe_dir)
        seqP = [r for r in rowsP if r.sequence_id == 1]
        fsmP = MelonSequenceFsm(limits=LIMITS, schedule_sha256="1" * 64, sequence_id=1)
        fsmP.reset_sequence_start()
        # 도착 직후 pending 이 존재하는 상태를 만든다 (완성 단계에서 강제 실패)
        botP.fail_set_param_at = 2
        try:
            collectorP.run_step(fsmP, seqP[0], seqP[1])
            raise AssertionError("완성 실패가 발생하지 않았다")
        except PendingCompletionRequired:
            pass
        assert journalP.read() is not None and len(bufferP) == 0
        try:
            journalP.complete(operator_confirmed=False)
            raise AssertionError("확인 없이 pending 이 완성됐다")
        except PendingJournalError as exc:
            assert "운영자 확인" in str(exc), exc
        ok, why = collectorP.resume_guard(expected_sequence_id=1, expected_step_idx=0,
                                          carried_y=journalP.read().post_y)
        assert ok, why
        nxt_raw = np.zeros(35, np.float32)
        nxt_raw[OFFSET_Y_INDEX] = journalP.read().post_y
        try:
            collectorP.complete_pending(seqP[0], next_raw=nxt_raw,
                                        next_policy=SPEC.select(nxt_raw),
                                        sequence_done=False, operator_confirmed=False)
            raise AssertionError("확인 없이 재개 완성이 됐다")
        except PendingJournalError:
            pass
        assert len(bufferP) == 0, "확인이 거부됐는데 buffer 에 들어갔다"
        assert not os.path.exists(collectorP.durable_log_path) or not [
            l for l in open(collectorP.durable_log_path, encoding="utf-8"
                            ).read().splitlines() if l], \
            "확인이 거부됐는데 영속 로그에 남았다"
        collectorP.complete_pending(seqP[0], next_raw=nxt_raw,
                                    next_policy=SPEC.select(nxt_raw),
                                    sequence_done=False, operator_confirmed=True)
        assert journalP.read() is None
        assert len(bufferP) == 1, "확인 후에도 완성되지 않았다"
        assert len([l for l in open(collectorP.durable_log_path, encoding="utf-8"
                                    ).read().splitlines() if l]) == 1
        audit = open(os.path.join(probe_dir, "pending_audit.jsonl"),
                     encoding="utf-8").read()
        assert "pending_completed" in audit and "completion_failed" in audit

        # ── (2) 운영자가 확인하지 않으면 자동 재시도하지 않는다 ──
        botN = FakeRobot()
        botN.fail_measure_at = 1
        botN.confirm_reply = False
        _, collectorN, botN, bufferN, _ = setup(tempfile.mkdtemp(dir=tmp), botN)
        try:
            collectorN.run_sequence([r for r in rows if r.sequence_id == 1])
            raise AssertionError("확인 거부인데 자동 재시도했다")
        except OperatorConfirmationRequired as exc:
            assert "확인이 없다" in str(exc), exc
        assert len(bufferN) == 0
        botS = FakeRobot()
        botS.fail_set_param_at = 1
        botS.confirm_reply = False
        _, collectorS, botS, bufferS, _ = setup(tempfile.mkdtemp(dir=tmp), botS)
        try:
            collectorS.run_sequence([r for r in rows if r.sequence_id == 1])
            raise AssertionError("set_param 확인 거부인데 자동 재시도했다")
        except OperatorConfirmationRequired as exc:
            assert "자동 재시도하지 않는다" in str(exc), exc

        # ── 측정 실패: step 미소비, 재시도 후 정상 ──
        bot2 = FakeRobot()
        bot2.fail_measure_at = 3
        rows2, collector2, bot2, buffer2, journal2 = setup(
            tempfile.mkdtemp(dir=tmp), bot2)
        reports2 = collector2.run_sequence([r for r in rows2 if r.sequence_id == 1])
        assert len(reports2) == 8 and len(buffer2) == 8
        failed = [r for r in collector2.reports if not r.outcome.stored]
        assert len(failed) == 1 and "measurement_failed" in failed[0].outcome.reason
        assert failed[0].step_idx == 2, failed[0].step_idx
        # 재시도한 step 도 최종적으로 저장됐고 pre_y 가 복원됐다
        a2 = buffer2.arrays()
        assert np.allclose(a2["post_y"][:-1], a2["pre_y"][1:], atol=1e-9)
        assert a2["step_idx"].tolist() == list(range(8))

        # ── /set_param 실패 (commit 前): fail-closed, step 미소비, 재시도 후 정상 ──
        bot3 = FakeRobot()
        bot3.fail_set_param_at = 1          # post_y 적용 시점 = 도착 전
        _, collector3, bot3, buffer3, journal3 = setup(tempfile.mkdtemp(dir=tmp), bot3)
        rows3 = [r for r in rows if r.sequence_id == 1]
        reports3 = collector3.run_sequence(rows3)
        assert any("set_param" in r.outcome.reason for r in collector3.reports)
        assert any(r.outcome.requires_operator for r in collector3.reports)
        assert any("운영자 확인" in c for c in bot3.confirms), bot3.confirms
        failed3 = [r for r in collector3.reports if "set_param" in r.outcome.reason]
        assert all(not r.outcome.consumed and not r.outcome.stored for r in failed3)
        assert len(reports3) == 8 and len(buffer3) == 8, (len(reports3), len(buffer3))
        assert journal3.read() is None

        # ── pending 기록 後 실패: step 재시도 금지, pending 보존 ──
        bot3b = FakeRobot()
        bot3b.fail_set_param_at = 2         # 복귀 neutral 적용 = commit 뒤
        _, collector3b, bot3b, buffer3b, journal3b = setup(
            tempfile.mkdtemp(dir=tmp), bot3b)
        try:
            collector3b.run_sequence([r for r in rows if r.sequence_id == 1])
            raise AssertionError("commit 뒤 실패인데 그냥 진행했다")
        except PendingCompletionRequired as exc:
            assert "완성 실패" in str(exc), exc
        assert journal3b.read() is not None, "pending 이 지워졌다 — (s,a,r) 를 잃는다"
        assert journal3b.read().step_idx == 0
        assert len(buffer3b) == 0, "완성되지 않은 transition 이 저장됐다"
        assert any("다시 돌리지 않는다" in c for c in bot3b.confirms), bot3b.confirms
        # 재개 검사는 자동 소비하지 않는다
        ok, why = collector3b.resume_guard(expected_sequence_id=1, expected_step_idx=0,
                                           carried_y=journal3b.read().post_y)
        assert ok and "운영자 확인" in why, (ok, why)

        # ── 안전 초과: penalty 저장 + terminal, step 미소비 ──
        bot4 = FakeRobot()
        bot4.raise_safety_at = 2
        _, collector4, bot4, buffer4, _ = setup(tempfile.mkdtemp(dir=tmp), bot4)
        reports4 = collector4.run_sequence([r for r in rows if r.sequence_id == 1])
        last = reports4[-1]
        assert last.outcome.terminal and last.outcome.stored
        assert not last.outcome.consumed, "실패가 schedule step 을 소비했다"
        a4 = buffer4.arrays()
        assert a4["success"].tolist()[-1] is False or not bool(a4["success"][-1])
        assert a4["reward"][-1] == -50.0
        assert bool(a4["sequence_done"][-1])
        assert any("자동 재진행하지 않는다" in c for c in bot4.confirms)

        # ── 사용자 discard: 미저장·미소비, 같은 step 유지 ──
        bot5 = FakeRobot()
        bot5.raise_discard_at = 1
        _, collector5, bot5, buffer5, _ = setup(tempfile.mkdtemp(dir=tmp), bot5)
        first = [r for r in rows if r.sequence_id == 1][:1]
        fsm5 = MelonSequenceFsm(limits=LIMITS, schedule_sha256="1" * 64,
                                sequence_id=1)
        fsm5.reset_sequence_start()
        report5 = collector5.run_step(fsm5, first[0], None)
        assert not report5.outcome.consumed and not report5.outcome.stored
        assert len(buffer5) == 0 and fsm5.step_idx == 0

        # ── schedule 과 FSM 위치가 다르면 거부 ──
        _, collector6, _, _, _ = setup(tempfile.mkdtemp(dir=tmp))
        fsm6 = MelonSequenceFsm(limits=LIMITS, schedule_sha256="1" * 64, sequence_id=1)
        fsm6.reset_sequence_start()
        wrong = [r for r in rows if r.sequence_id == 2][3]
        try:
            collector6.run_step(fsm6, wrong, None)
            raise AssertionError("위치가 다른 schedule 행이 통과했다")
        except OperatorConfirmationRequired as exc:
            assert "위치가 다르다" in str(exc), exc

        # ── 온라인 정책 금지가 문서화되어 있다 ──
        from payload_rl.melon_collect_v2 import ONLINE_POLICY_FORBIDDEN
        assert "online SAC" in ONLINE_POLICY_FORBIDDEN
        assert "warmup" in ONLINE_POLICY_FORBIDDEN

        print("PASS: melon sequence-v2 수집 런너 (하드웨어 없음)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
