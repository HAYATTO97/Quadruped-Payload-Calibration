#!/usr/bin/env python3
"""pending journal: atomic write, crash 후 자동 소비 금지, 마지막 step terminal 저장."""

import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_pending import (PENDING_NAME, PendingJournal,        # noqa: E402
                                      PendingJournalError, PendingRecord)

HASH = "c" * 64


def record(step_idx=3, post_y=0.05, sequence_id=7):
    return PendingRecord(
        sequence_id=sequence_id, step_idx=step_idx, schedule_sha256=HASH,
        pre_y=0.02, post_y=post_y, behavior_target_y=post_y,
        policy_action_delta_y=post_y - 0.02, reward=-0.11, raw_reward=-0.11,
        d_lateral=0.031, raw_state=[0.0] * 35, selected_policy_state=[0.1, 0.2, 0.02],
        physical_delta_3d=[0.0, post_y - 0.02, 0.0], trial_uid=42)


def main():
    tmp = tempfile.mkdtemp(prefix="melon_pending_")
    try:
        journal = PendingJournal(tmp)
        assert journal.read() is None, "빈 폴더에 pending 이 있다고 나왔다"

        # ── atomic write: 임시 파일이 남지 않고 내용이 온전하다 ──
        journal.write(record())
        assert os.path.exists(os.path.join(tmp, PENDING_NAME))
        leftovers = [f for f in os.listdir(tmp) if f.startswith(".pending_")]
        assert not leftovers, f"임시 파일이 남았다: {leftovers}"
        loaded = journal.read()
        assert loaded.step_idx == 3 and abs(loaded.post_y - 0.05) < 1e-12
        assert loaded.physical_delta_3d[0] == 0.0 and loaded.physical_delta_3d[2] == 0.0

        # ── 중첩 pending 거부 ──
        try:
            journal.write(record(step_idx=4))
            raise AssertionError("pending 이 있는데 새 pending 을 썼다")
        except PendingJournalError as exc:
            assert "이미 pending" in str(exc), exc

        # ── crash 후 재개: 검증 통과해도 자동 소비하지 않는다 ──
        resumed = PendingJournal(tmp)
        ok, why = resumed.inspect_for_resume(
            schedule_sha256=HASH, expected_sequence_id=7, expected_step_idx=3,
            carried_y=0.05)
        assert ok, why
        assert "운영자 확인" in why and "자동 진행 금지" in why, why
        assert resumed.read() is not None, "검사가 pending 을 지웠다"

        # ── hash/위치/carried_y 불일치는 invalid ──
        for kwargs, needle in (
                (dict(schedule_sha256="d" * 64, expected_sequence_id=7,
                      expected_step_idx=3, carried_y=0.05), "schedule hash"),
                (dict(schedule_sha256=HASH, expected_sequence_id=8,
                      expected_step_idx=3, carried_y=0.05), "sequence_id"),
                (dict(schedule_sha256=HASH, expected_sequence_id=7,
                      expected_step_idx=4, carried_y=0.05), "step_idx"),
                (dict(schedule_sha256=HASH, expected_sequence_id=7,
                      expected_step_idx=3, carried_y=0.0), "post_y")):
            ok, why = resumed.inspect_for_resume(**kwargs)
            assert not ok and needle in why, (needle, ok, why)

        # audit 에 invalid 가 남았다
        audit_lines = open(os.path.join(tmp, "pending_audit.jsonl"),
                           encoding="utf-8").read().strip().splitlines()
        assert len(audit_lines) == 4, len(audit_lines)
        assert all(json.loads(l)["event"] == "pending_invalid" for l in audit_lines)

        # ── 복구 불가 → invalid 로 남기고 같은 step 재시도 ──
        resumed.discard_invalid("carried_y 를 신뢰할 수 없다")
        assert resumed.read() is None
        last = json.loads(open(os.path.join(tmp, "pending_audit.jsonl"),
                               encoding="utf-8").read().strip().splitlines()[-1])
        assert last["event"] == "pending_discarded" and last["retry_same_step"] is True
        assert last["step_idx"] == 3

        # ── 정상 완성 흐름: 다음 상태 관측 후 clear ──
        journal2 = PendingJournal(tmp)
        journal2.write(record(step_idx=6))
        journal2.clear()
        assert journal2.read() is None
        journal2.write(record(step_idx=7, post_y=0.03))   # 마지막 step
        final = journal2.read()
        assert final.step_idx == 7
        journal2.clear()

        # ── 다른 결과 폴더는 서로 간섭하지 않는다 ──
        other = tempfile.mkdtemp(prefix="melon_pending_b_", dir=tmp)
        assert PendingJournal(other).read() is None
        print("PASS: melon pending journal")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
