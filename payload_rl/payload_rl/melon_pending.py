#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""중간 step 의 crash-safe pending transition journal.

중간 step 은 도착 직후에는 `next_state` 가 아직 없다 — 다음 참외를 얹고 carried_y 를
재적용·정착시킨 뒤에야 `s_(k+1)` 을 관측할 수 있다. 그 사이에 프로세스가 죽으면
`(s,a,r)` 이 사라지므로, 도착 즉시 journal 에 **atomic write** 로 남긴다.

복구 규칙 (worklog 2026-08-20 14:53):
  - 남아 있는 pending 을 **자동으로 성공 처리하지 않는다**
  - schedule hash / sequence_id / step_idx / pre_y / post_y 를 검증한다
  - 운영자 확인 없이 다음 step 으로 넘어가지 않는다
  - 복구 불가능하면 audit log 에 invalid 로 남기고 **같은 step 을 재시도**한다

atomic write 는 같은 디렉터리에 임시 파일을 쓴 뒤 `os.replace` 로 바꾸고 fsync 한다.
같은 파일시스템 안의 rename 이라 부분 기록된 journal 이 보이지 않는다.
"""

from dataclasses import dataclass, asdict
import json
import os
import tempfile
from typing import Dict, List, Optional, Tuple

SCHEMA = "payload_rl.melon_pending_transition.v2"
PENDING_NAME = "pending_transition.json"
AUDIT_NAME = "pending_audit.jsonl"


class PendingJournalError(RuntimeError):
    pass


@dataclass(frozen=True)
class PendingRecord:
    sequence_id: int
    step_idx: int
    schedule_sha256: str
    pre_y: float
    post_y: float
    behavior_target_y: float
    policy_action_delta_y: float
    reward: float
    raw_reward: float
    d_lateral: float
    raw_state: List[float]
    selected_policy_state: List[float]
    physical_delta_3d: List[float]
    trial_uid: int
    reason: str = "arrived"
    metadata: Dict[str, object] = None

    def to_json(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["schema"] = SCHEMA
        if payload.get("metadata") is None:
            payload["metadata"] = {}
        return payload


class PendingJournal:
    """결과 폴더 하나에 하나씩 존재하는 pending 파일을 관리한다."""

    def __init__(self, result_dir: str):
        self.result_dir = result_dir
        self.path = os.path.join(result_dir, PENDING_NAME)
        self.audit_path = os.path.join(result_dir, AUDIT_NAME)

    # ── 기록 ─────────────────────────────────────────────────────────────
    def write(self, record: PendingRecord) -> str:
        """atomic write. 이미 pending 이 있으면 거부한다 (중첩은 계약 위반)."""
        if os.path.exists(self.path):
            raise PendingJournalError(
                f"이미 pending 이 있다: {self.path}. 앞 step 이 완성되지 않았으므로 "
                "새 pending 을 쓰지 않는다")
        os.makedirs(self.result_dir, exist_ok=True)
        payload = json.dumps(record.to_json(), ensure_ascii=False, sort_keys=True,
                             indent=1)
        fd, tmp = tempfile.mkstemp(dir=self.result_dir, prefix=".pending_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        self._sync_dir()
        return self.path

    def _sync_dir(self) -> None:
        fd = os.open(self.result_dir, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    # ── 읽기/완성 ────────────────────────────────────────────────────────
    def read(self) -> Optional[PendingRecord]:
        if not os.path.exists(self.path):
            return None
        with open(self.path, encoding="utf-8") as stream:
            raw = json.load(stream)
        if raw.get("schema") != SCHEMA:
            raise PendingJournalError(f"pending schema 가 {raw.get('schema')} 다")
        raw.pop("schema")
        return PendingRecord(**raw)

    def complete(self, *, operator_confirmed: bool = False,
                 reason: str = "") -> PendingRecord:
        """pending 을 **완성 처리**하고 지운다. 반환값이 완성할 transition 이다.

        `operator_confirmed` 는 재개 경로에서 필수다. 자동 성공 처리를 막는 유일한 관문이라
        기본값을 False 로 두고, 확인 없이 부르면 거부한다.
        정상 진행 중(같은 프로세스에서 도착→완성)에는 호출부가 True 를 준다.
        """
        record = self.read()
        if record is None:
            raise PendingJournalError("완성할 pending 이 없다")
        if not operator_confirmed:
            raise PendingJournalError(
                "pending 완성은 운영자 확인이 필요하다 — 자동으로 성공 처리하지 않는다")
        self.audit("pending_completed", {
            "sequence_id": record.sequence_id, "step_idx": record.step_idx,
            "reason": reason or "completed"})
        self.clear()
        return record

    def clear(self) -> None:
        if os.path.exists(self.path):
            os.unlink(self.path)
            self._sync_dir()

    def audit(self, event: str, detail: Dict[str, object]) -> None:
        os.makedirs(self.result_dir, exist_ok=True)
        line = json.dumps({"event": event, **detail}, ensure_ascii=False,
                          sort_keys=True)
        with open(self.audit_path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    # ── 복구 ─────────────────────────────────────────────────────────────
    def inspect_for_resume(self, *, schedule_sha256: str,
                           expected_sequence_id: int,
                           expected_step_idx: int,
                           carried_y: float,
                           tolerance: float = 1e-6) -> Tuple[bool, str]:
        """재개 시 pending 이 쓸 수 있는지 판단한다. 절대 자동 소비하지 않는다.

        Returns (recoverable, 사유). recoverable=True 라도 **운영자 확인 후에만**
        complete() 를 불러야 한다.
        """
        record = self.read()
        if record is None:
            return False, "pending 없음"
        problems = []
        if record.schedule_sha256 != schedule_sha256:
            problems.append(
                f"schedule hash 불일치 ({record.schedule_sha256[:12]} vs "
                f"{schedule_sha256[:12]})")
        if record.sequence_id != expected_sequence_id:
            problems.append(f"sequence_id {record.sequence_id} != {expected_sequence_id}")
        if record.step_idx != expected_step_idx:
            problems.append(f"step_idx {record.step_idx} != {expected_step_idx}")
        if abs(record.post_y - carried_y) > tolerance:
            problems.append(
                f"post_y {record.post_y:+.6f} 가 현재 carried_y {carried_y:+.6f} 와 다르다")
        if problems:
            reason = "; ".join(problems)
            self.audit("pending_invalid", {
                "sequence_id": record.sequence_id, "step_idx": record.step_idx,
                "reason": reason})
            return False, reason
        return True, ("검증 통과 — 운영자 확인 후에만 완성할 수 있다 "
                      "(자동 진행 금지)")

    def discard_invalid(self, reason: str) -> None:
        """복구 불가한 pending 을 audit 에 invalid 로 남기고 지운다. 같은 step 재시도."""
        record = self.read()
        self.audit("pending_discarded", {
            "reason": reason,
            "sequence_id": getattr(record, "sequence_id", None),
            "step_idx": getattr(record, "step_idx", None),
            "retry_same_step": True})
        self.clear()
