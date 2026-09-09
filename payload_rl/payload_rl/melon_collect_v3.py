#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 sequence-v3 수집/평가 실행기 — carried-y FSM, append-only 이벤트 원장, 실패 회계, B/C chain 분리.

계약 §3·§4·§5·§7. v2 의 FSM/pending/buffer 를 **wrapper 로 재사용**하고 v2 동작은 바꾸지 않는다.

  step 순서: carried_y 적용 → 정착 → **fresh** 관측 → (behavior target | Fixed-B | policy) delta 제안
           → 범위 검사(clip 금지, 위반 = 거부 이벤트·step 미소비) → 적용 → 정착 → IMU 게이트 → 전진
           → 도착 reward → pending → (복귀 neutral 허용) → 다음 참외 → carried 재적용·정착 → s' 관측 → 완성

  회계: action-induced safety terminal = penalty 저장 + episode 실패(censor 아님).
        Marker/기록 실패·operator discard·적용 전 set-param 실패 = 외생(exogenous), step 미소비.

  원장(`melon_events_v3.jsonl`)이 정본이다. 모니터는 원장을 읽기만 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import os
import time
import uuid
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from payload_rl.melon_buffer import DurableTransitionLog, MelonReplayBufferV2, MelonTransition
from payload_rl.melon_config_v3 import LOAD_ACK_L0_CODE, load_ack_code
from payload_rl.melon_collect_v2 import (MeasurementFailure, OperatorDiscard,        # noqa: F401
                                         PendingCompletionRequired, SafetyLimitExceeded,
                                         SetParamFailure)
from payload_rl.melon_features_v3 import FeatureSpecV3, assert_policy_input_clean
from payload_rl.melon_marker_source_v3 import LateralDepartureExceeded
from payload_rl.melon_pending import PendingJournal, PendingJournalError, PendingRecord
from payload_rl.melon_sequence_fsm import (FsmContractError, MelonSequenceFsm,
                                           OperatorConfirmationRequired, Phase, StepOutcome)
from payload_rl.melon_sequence_v3 import ResidualBoundsV3, SequenceStepV3

LEDGER_SCHEMA = "payload_rl.melon_events.v3"
LEDGER_NAME = "melon_events_v3.jsonl"
BUFFER_SCHEMA_V3 = "payload_rl.melon_replay_buffer.v3"     # v2 배열 + v3 manifest 표식
CONDITIONS = ("BEHAVIOR", "B", "G", "C")          # G = 모델 기반 기준선(GP 탐욕), 사용자 결정 2026-09-08 (a)
POLICY_SOURCE = {"C": "policy", "G": "model_based"}
ACTION_SOURCES = ("behavior_grid", "fixed_b", "policy")


class ActionRejected(RuntimeError):
    """범위 밖 제안 — clip 하지 않고 거부. step 미소비. raw 제안과 사유를 원장에 남긴다."""


# ── reward 식 (사용자 결정 — 기본값 없음; Codex 15:48 HOLD) ─────────────────────────────
REWARD_KINDS = ("bias_abs", "rms2", "legacy")
PENDING_SCHEMA_V3 = "payload_rl.melon_pending_transition.v3"


@dataclass(frozen=True)
class RewardSpec:
    """도착 reward 식. kind 는 config `design.reward.kind` 에서 오며 코드가 고르지 않는다.

      bias_abs : R = -|signed_bias|
      rms2     : R = -RMS^2
      legacy   : R = -alpha*RMS^2 - beta*|delta_y| - boundary_coeff*max(0, RMS - soft_rms_m)^2   (고정무게 C 식형)
    ※ A3/Fixed-B 는 고정무게 reward 의 최적점이 아니라 bias=0 root 다 — "같은 목적" 이라 쓰지 않는다.
    """
    kind: str
    alpha: Optional[float] = None
    beta: Optional[float] = None
    soft_rms_m: Optional[float] = None
    boundary_coeff: Optional[float] = None

    def __post_init__(self):
        if self.kind not in REWARD_KINDS:
            raise ValueError(f"reward kind {self.kind!r} — {REWARD_KINDS} 중 하나여야 한다 (기본값 없음)")
        if self.kind == "legacy" and any(v is None for v in (self.alpha, self.beta, self.soft_rms_m, self.boundary_coeff)):
            raise ValueError("legacy reward 는 alpha/beta/soft_rms_m/boundary_coeff 4개 계수가 모두 승인돼야 한다")

    @classmethod
    def from_config_dict(cls, d: Mapping[str, object]) -> "RewardSpec":
        return cls(kind=str(d.get("kind")), alpha=d.get("alpha"), beta=d.get("beta"),
                   soft_rms_m=d.get("soft_rms_m"), boundary_coeff=d.get("boundary_coeff"))

    def compute(self, rms_m: float, signed_bias_m: float, delta_y: float) -> float:
        if not (np.isfinite(rms_m) and np.isfinite(signed_bias_m)):
            raise ValueError("reward 계산 입력이 비유한 — 측정 실패로 처리해야 하며 대체값을 쓰지 않는다")
        if self.kind == "bias_abs":
            return -abs(float(signed_bias_m))
        if self.kind == "rms2":
            return -float(rms_m) ** 2
        excess = max(0.0, float(rms_m) - float(self.soft_rms_m))
        return (-float(self.alpha) * float(rms_m) ** 2 - float(self.beta) * abs(float(delta_y))
                - float(self.boundary_coeff) * excess ** 2)

    def manifest(self) -> Dict[str, object]:
        return {"kind": self.kind, "alpha": self.alpha, "beta": self.beta, "soft_rms_m": self.soft_rms_m,
                "boundary_coeff": self.boundary_coeff,
                "formula": {"bias_abs": "-|signed_bias|", "rms2": "-RMS^2",
                            "legacy": "-alpha*RMS^2 - beta*|delta_y| - boundary_coeff*max(0,RMS-soft_rms_m)^2"}[self.kind],
                "note": "A3/Fixed-B is a bias=0 root of the R120 quadratic response model, not an optimum of this reward"}


class PendingJournalV3(PendingJournal):
    """v2 journal 의 atomic write/audit 를 그대로 쓰고 schema 만 v3 로 구분한다(v2 파일 거부, v2 코드 무수정)."""

    def write(self, record: PendingRecord) -> str:
        """단일 atomic write (v2 절차 복제: mkstemp → fsync → os.replace → dir fsync). 중간 v2-schema 상태가 없다."""
        import tempfile
        if os.path.exists(self.path):
            raise PendingJournalError(f"이미 pending 이 있다: {self.path}. 앞 step 이 완성되지 않았으므로 새 pending 을 쓰지 않는다")
        os.makedirs(self.result_dir, exist_ok=True)
        raw = record.to_json()
        raw["schema"] = PENDING_SCHEMA_V3
        payload = json.dumps(raw, ensure_ascii=False, sort_keys=True, indent=1)
        fd, tmp = tempfile.mkstemp(dir=self.result_dir, prefix=".pending_v3_", suffix=".tmp")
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

    def read(self) -> Optional[PendingRecord]:
        if not os.path.exists(self.path):
            return None
        with open(self.path, encoding="utf-8") as fh:
            raw = json.load(fh)
        if raw.get("schema") != PENDING_SCHEMA_V3:
            raise PendingJournalError(f"pending schema {raw.get('schema')!r} — v3 ({PENDING_SCHEMA_V3}) 만 받는다. "
                                      "v2 pending 파일은 v3 재개 경로에서 거부한다")
        raw.pop("schema")
        return PendingRecord(**raw)


class LedgerError(RuntimeError):
    pass


# ── FSM v3: 비대칭 절대 범위 ─────────────────────────────────────────────────────
@dataclass
class MelonSequenceFsmV3(MelonSequenceFsm):
    """v2 FSM 의 전이 계약을 그대로 쓰고 행동 범위만 v3 bounds 로 바꾼다."""
    bounds: Optional[ResidualBoundsV3] = None

    def apply_policy_delta(self, delta_y: float) -> Tuple[float, Tuple[float, float, float]]:
        if self.phase is not Phase.OBSERVE:
            raise FsmContractError(f"행동은 OBSERVE 에서만 적용한다 (현재 {self.phase.value})")
        if self.bounds is None:
            raise FsmContractError("v3 FSM 에 bounds 가 없다")
        ok, why, post = self.bounds.check(self.carried_y, float(delta_y))
        if not ok:
            raise ActionRejected(why)
        self.carried_y = post
        self._applied_y = post
        self.phase = Phase.DRIVE
        self._log("apply_policy_delta", delta_y=float(delta_y), post_y=post)
        return post, (0.0, float(delta_y), 0.0)


# ── 이벤트 원장 ───────────────────────────────────────────────────────────────────
class EventLedgerV3:
    """append-only + fsync. event_seq 연속. 재생으로 요약을 만든다."""

    KINDS = ("session_header", "sequence_open", "step_open", "action_proposed", "action_rejected",
             "action_applied", "imu_gate", "trial_open", "trial_result", "step_final", "safety_terminal", "evidence_flush_failed",
             "exogenous_censor", "pending_written", "pending_completed", "pair_stage", "sequence_end", "session_end",
             "melon_load_ack", "melon_load_ack_failed", "runner_lock_replaced_stale", "safety_terminal_detected", "attempt_abandoned")

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._seq = self._last_seq()

    def _last_seq(self) -> int:
        if not os.path.exists(self.path):
            return 0
        last = 0
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = int(json.loads(line)["event_seq"])
        return last

    def append(self, kind: str, **fields) -> Dict[str, object]:
        if kind not in self.KINDS:
            raise LedgerError(f"알 수 없는 이벤트 종류: {kind}")
        self._seq += 1
        rec = {"schema": LEDGER_SCHEMA, "event_seq": self._seq, "kind": kind, "ts": time.time(), **fields}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True, default=float) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    @staticmethod
    def replay(path: str) -> List[Dict[str, object]]:
        recs: List[Dict[str, object]] = []
        if not os.path.exists(path):
            return recs
        with open(path, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("schema") != LEDGER_SCHEMA:
                    raise LedgerError(f"{path}:{lineno} schema 불일치")
                if rec.get("event_seq") != len(recs) + 1:
                    raise LedgerError(f"{path}:{lineno} event_seq 불연속 ({rec.get('event_seq')} vs {len(recs)+1})")
                if rec.get("kind") not in EventLedgerV3.KINDS:
                    raise LedgerError(f"{path}:{lineno} 알 수 없는 kind")
                recs.append(rec)
        return recs

    @staticmethod
    def summary(recs: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        """모니터/재개용 요약 — 마지막 step 위치, carried, 마지막 제안/적용, 회계 카운트."""
        out: Dict[str, object] = {"n_events": len(recs), "header": None, "ended": False,
                                  "stored_steps": 0, "safety_terminals": 0, "exogenous_censors": 0,
                                  "rejected_actions": 0, "last_step": None, "last_action": None,
                                  "prev_action": None, "chains": {}, "current_sequence": None,
                                  "last_load_ack": None, "last_load_ack_failed": None, "n_load_acks": 0, "n_load_ack_failed": 0,
                                  "last_pair_stage": None, "n_pair_stages": 0, "arms_failed": [], "lock_takeovers": 0,
                                  "posture_safety_terminals": 0, "lateral_performance_terminals": 0, "terminals_detected_uncommitted": 0}
        for r in recs:
            k = r["kind"]
            if k == "session_header":
                out["header"] = r
            elif k == "melon_load_ack":
                out["last_load_ack"] = r
                out["n_load_acks"] += 1
            elif k == "melon_load_ack_failed":
                out["last_load_ack_failed"] = r
                out["n_load_ack_failed"] += 1
            elif k == "sequence_open":
                out["current_sequence"] = {kk: r.get(kk) for kk in ("role", "sequence_id", "condition", "pair_order",
                                                                    "arms", "n_steps", "order_ids")}
            elif k == "pair_stage":
                out["last_pair_stage"] = r
                out["n_pair_stages"] += 1
            elif k == "sequence_end":
                out["arms_failed"] = list(r.get("arms_failed") or [])
            elif k == "runner_lock_replaced_stale":
                out["lock_takeovers"] += 1
            elif k == "step_open":
                out["last_step"] = r
            elif k == "action_applied":
                out["prev_action"], out["last_action"] = out["last_action"], r
                out["chains"][r.get("condition", "")] = r.get("post_y")
            elif k == "action_rejected":
                out["rejected_actions"] += 1
            elif k == "step_final":
                out["stored_steps"] += 1 if r.get("stored") else 0
            elif k == "safety_terminal":
                out["safety_terminals"] += 1                       # 하위 호환 total(action-induced terminal 전체)
                kind = r.get("terminal_kind", "posture")
                out["lateral_performance_terminals" if kind == "lateral_departure" else "posture_safety_terminals"] += 1
                out["terminals_detected_uncommitted"] = max(0, out["terminals_detected_uncommitted"] - 1)
            elif k == "safety_terminal_detected":
                out["terminals_detected_uncommitted"] += 1
            elif k == "exogenous_censor":
                out["exogenous_censors"] += 1
            elif k == "session_end":
                out["ended"] = True
        return out

    @staticmethod
    def last_load_ack(recs: Sequence[Mapping[str, object]]) -> Optional[Mapping[str, object]]:
        """재개용: 원장의 마지막 melon_load_ack (없으면 None). 재개 시 새 request_id 로 재확인해야 한다(amendment §7)."""
        last = None
        for r in recs:
            if r.get("kind") == "melon_load_ack":
                last = r
        return last


# ── 적재 확인(load-ack) — amendment 2026-09-08 §7 ────────────────────────────────
LOAD_ACK_KINDS = ("l0", "load", "resume")
LOAD_ACK_NOTE = ("운영자의 적재 사실 확인이다 — 주행 승인이 아니며, 번호 입력은 라벨 일치 확인이고 실물 개체·질량의 센서 검증이 아니다. "
                 "adopted_mass_g 는 registry 사전 채택값(투입 순간 재측정 아님)")


@dataclass(frozen=True)
class LoadAckRequest:
    """collector 가 만들어 adapter(운영 터미널) 에 넘기는 적재 확인 요청. adapter 는 표시하고 입력 문자열만 돌려준다."""
    request_id: str
    ack_kind: str                    # l0 | load | resume
    sequence_id: int
    step_idx: int                    # 적재 후 도달 step
    melon_id: str                    # L0 는 ""
    expected_code: str               # "07" / L0 "00"
    cumulative_melon_ids: Tuple[str, ...]
    adopted_mass_g: float
    cumulative_added_mass_g: float
    logged_total_mass_kg: float
    resumes_request_id: Optional[str] = None
    display_lines: Tuple[str, ...] = ()


def format_load_request(req: "LoadAckRequest") -> List[str]:
    """운영 터미널(collector 터미널) 에 표시할 블록 — 모니터의 render 와 같은 정보(지금 바구니·넣을 라벨·질량·step)."""
    lines = ["┌─ 적재 확인 (amendment §7) ─────────────────────────────"]
    basket = f"{len(req.cumulative_melon_ids)}개 {'+'.join(req.cumulative_melon_ids) if req.cumulative_melon_ids else '(빈 바구니)'}"
    if req.ack_kind == "resume":
        lines.append(f"│ 재개 재확인 — sequence {req.sequence_id} step {req.step_idx}: **이미 적재된 전체 목록을 재확인** (추가 투입 아님)")
        lines.append(f"│ 지금 바구니에 있어야 하는 것: {basket}  누적 {req.cumulative_added_mass_g:.1f} g  기록 총질량 {req.logged_total_mass_kg:.3f} kg")
        lines.append(f"│ 이전 ACK {req.resumes_request_id} 참조 → 새 request_id {req.request_id}. "
                     f"마지막 투입 개체 {req.melon_id or '(없음)'} 의 두 자리 번호로 재확인")
    else:
        if req.ack_kind == "l0":
            lines.append(f"│ sequence {req.sequence_id} 시작 — 빈 바구니 확인: {LOAD_ACK_L0_CODE} 입력")
        else:
            lines.append(f"│ sequence {req.sequence_id} step {req.step_idx}: 지금 넣을 라벨 ▶ {req.melon_id} ({req.adopted_mass_g:.1f} g, registry 채택값)")
        lines.append(f"│ 넣은 뒤 바구니: {basket}  누적 {req.cumulative_added_mass_g:.1f} g  기록 총질량 {req.logged_total_mass_kg:.3f} kg")
    lines.append(f"│ 두 자리 번호를 입력하세요 (기대 {req.expected_code}; 빈 입력·불일치·EOF 는 확인이 아니다)  req={req.request_id[:8]}")
    lines.append("└──────────────────────────────────────────────────────")
    return lines


def _is_sha256(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def load_ack_valid_for(rec: Mapping[str, object], *, run_id: str, schedule_sha256: str, sequence_id: int, step_idx: int,
                       registry_sha256: Optional[str] = None, seen_request_ids: Optional[set] = None) -> bool:
    """원장 ACK 가 이 세션·schedule·registry·단계에 유효한지. 다른 세션·이전 단계·registry 불일치·중복 request_id 는 무효."""
    if rec is None or rec.get("kind") != "melon_load_ack":
        return False
    if rec.get("run_id") != run_id or rec.get("schedule_sha256") != schedule_sha256:
        return False
    if registry_sha256 is not None and (not _is_sha256(rec.get("registry_sha256")) or rec.get("registry_sha256") != registry_sha256):
        return False
    if int(rec.get("sequence_id", -1)) != int(sequence_id) or int(rec.get("step_idx", -1)) != int(step_idx):
        return False
    if seen_request_ids is not None and rec.get("request_id") in seen_request_ids:
        return False
    return True


# ── 하드웨어 경계 ────────────────────────────────────────────────────────────────
class RobotAdapterV3(Protocol):
    def set_offset(self, offset_x: float, offset_y: float, declared_mass_kg: float) -> None: ...
    def wait_settled(self) -> None: ...
    def observe_raw_state(self) -> np.ndarray: ...                 # (35,)
    def observation_stamp(self) -> float: ...                     # 마지막 관측 시각(monotonic)
    def imu_snapshot(self) -> Tuple[float, float, float]: ...      # (roll_deg, pitch_deg, age_s)
    def drive_forward(self) -> None: ...
    def measure_reward(self) -> Tuple[float, float, int]: ...      # (rms_m, signed_bias_m, n_used) — reward 는 collector 가 RewardSpec 로 계산
    # trial lifecycle — collector 가 순서를 소유한다: begin_trial(기준선 시작) → drive_forward → measure_reward → finish_trial / abort_trial(멱등)
    def begin_trial(self, sequence_id: int, step_idx: int, condition: str, trial_uid: int) -> None: ...
    def abort_trial(self, reason: str = "") -> None: ...
    def finish_trial(self) -> None: ...
    def manifest(self) -> Mapping[str, object]: ...                # 런타임 문턱·marker 설정 (config 와 대조된다)
    def prompt_load_input(self, request: "LoadAckRequest") -> str: ...   # 운영 터미널: 요청을 표시하고 입력 문자열을 그대로 반환(EOF 는 "")
    def confirm(self, message: str) -> bool: ...
    def now(self) -> float: ...


@dataclass(frozen=True)
class CollectionConfigV3:
    bounds: ResidualBoundsV3
    anchor_y: float
    fixed_offset_x: float
    fixed_declared_mass_kg: float
    safe_return_neutral_y: float
    schedule_sha256: str
    hard_abort_roll_deg: float
    hard_abort_pitch_deg: float
    imu_stale_s: float
    min_marker_frames_forward: int = 0                            # 승인값 (0 = 미승인 → __post_init__ 거부)
    marker_stale_s: float = 0.0                                   # 승인값 (0 = 미승인 → 거부). provider 게이트와 같은 값
    safety_penalty_reward: float = -50.0
    use_neutral_on_return: bool = True
    provenance: Mapping[str, str] = field(default_factory=dict)   # config/registry/split/commissioning sha
    max_d_lateral_m: float = 0.0                                  # 승인값 (0 = 미기재 → adapter manifest 와 대조 불가면 거부)
    lateral_departure_consecutive_frames: int = 0                 # K (사용자 결정 09-09: 지속 이탈 = 행동 원인 terminal, 주행 후 판정)
    lateral_departure_min_duration_s: float = 0.0                 # T
    corridor_half_width_m: Optional[float] = None                 # 분석 보조 지표 기준(실 통로 반폭, 사용자 0.25) — 판정에 쓰지 않음

    def __post_init__(self):
        if not self.bounds.contains(self.anchor_y):
            raise ValueError(f"anchor_y {self.anchor_y:+.4f} 가 절대 범위 밖이다")
        if not self.bounds.contains(self.safe_return_neutral_y):
            raise ValueError(f"복귀 neutral {self.safe_return_neutral_y:+.4f} 가 절대 범위 밖이다 — 복귀값도 계약 안이어야 한다")
        for k in ("hard_abort_roll_deg", "hard_abort_pitch_deg", "imu_stale_s", "min_marker_frames_forward", "marker_stale_s"):
            if not float(getattr(self, k)) > 0:
                raise ValueError(f"{k} 는 양수여야 한다 (TBD 상태로 실행 불가)")
        if self.fixed_declared_mass_kg != 8.0 or self.fixed_offset_x != 0.0:
            raise ValueError("v3 는 x=0 · 선언 mass 8.0 고정이다")


@dataclass
class StepReportV3:
    role: str
    sequence_id: int
    step_idx: int
    condition: str
    outcome: StepOutcome
    pre_y: float
    post_y: float
    delta_y: float
    reward: Optional[float] = None
    signed_bias: Optional[float] = None
    classification: str = ""      # stored | exogenous_censor | action_rejected | safety_terminal
    rms: Optional[float] = None


class MelonCollectorV3:
    """schedule 을 따라 sequence 를 수집/평가한다. 정책은 `policy` 콜러블로 주입(C 조건)."""

    def __init__(self, adapter: RobotAdapterV3, config: CollectionConfigV3, spec: FeatureSpecV3,
                 buffer: MelonReplayBufferV2, journal: PendingJournal, ledger: EventLedgerV3,
                 durable_log: Optional[DurableTransitionLog] = None,
                 policy: Optional[Callable[[np.ndarray], float]] = None,
                 reward_spec: Optional[RewardSpec] = None,
                 policies: Optional[Mapping[str, Callable[[np.ndarray], float]]] = None):
        if reward_spec is None:
            raise ValueError("reward_spec 이 없다 — reward 식은 config design.reward.kind 의 사용자 결정이며 코드가 기본값을 고르지 않는다")
        if not isinstance(journal, PendingJournalV3):
            raise ValueError("v3 collector 는 PendingJournalV3 만 받는다 (v2 schema pending 과 섞이지 않게)")
        for meth in ("begin_trial", "abort_trial", "finish_trial"):
            if not callable(getattr(adapter, meth, None)):
                raise ValueError(f"adapter 에 trial lifecycle 메서드 {meth} 가 없다 — 기준선 수집을 시작할 수 없다")
        self.reward_spec = reward_spec
        self.adapter, self.config, self.spec = adapter, config, spec
        self.adapter_manifest = self._bind_adapter_thresholds(adapter, config)
        self.buffer, self.journal, self.ledger, self.durable_log = buffer, journal, ledger, durable_log
        # 조건별 행동 콜러블: C(학습 정책)·G(모델 기반 기준선). `policy` 는 C 의 하위 호환 별칭.
        self.policies: Dict[str, Callable[[np.ndarray], float]] = dict(policies or {})
        if policy is not None:
            self.policies.setdefault("C", policy)
        bad = set(self.policies) - {"C", "G"}
        if bad:
            raise ValueError(f"policies 키는 C/G 만 허용 ({sorted(bad)})")
        self.reports: List[StepReportV3] = []
        self._trial_uid = 0
        self._apply_stamp: float = -1.0
        self._run_id: str = ""
        self.last_load_ack: Optional[Dict[str, object]] = None
        self._acks_by_step: Dict[Tuple[int, int], Dict[str, object]] = {}
        if not callable(getattr(adapter, "prompt_load_input", None)):
            raise ValueError("adapter 에 prompt_load_input 이 없다 — 적재 확인(load-ack) 없이 수집을 시작할 수 없다")
        reg_sha = (config.provenance or {}).get("registry_sha256")
        if not _is_sha256(reg_sha):
            raise ValueError("config.provenance.registry_sha256(검증된 registry 지문, 64 hex) 이 없다 — 적재 ACK 의 라벨·채택질량 근거를 "
                             "결합할 수 없어 수집을 시작하지 않는다 (amendment §7 R3)")
        self._registry_sha256 = str(reg_sha)

    @staticmethod
    def _bind_adapter_thresholds(adapter, config: "CollectionConfigV3") -> Optional[Dict[str, object]]:
        """adapter.manifest() 의 런타임 문턱이 config(승인값) 와 **한 필드라도** 다르면 fail-closed. manifest 가 없으면(합성 어댑터) None."""
        if not callable(getattr(adapter, "manifest", None)):
            return None
        m = dict(adapter.manifest())
        st = m.get("safety_thresholds") or {}
        ms = (m.get("marker_source") or {}).get("thresholds") or {}
        expected = {"hard_abort_roll_deg": (st.get("hard_abort_roll_deg"), config.hard_abort_roll_deg),
                    "hard_abort_pitch_deg": (st.get("hard_abort_pitch_deg"), config.hard_abort_pitch_deg),
                    "imu_stale_s": (st.get("imu_stale_s"), config.imu_stale_s),
                    "marker_stale_s": (ms.get("marker_stale_s"), config.marker_stale_s),
                    "min_marker_frames_forward": (m.get("min_marker_frames_forward"), config.min_marker_frames_forward)}
        if "max_d_lateral_m" in m or "lateral_departure" in m:              # 실제 어댑터는 측방 이탈 계약도 config 와 일치해야 한다
            ld = m.get("lateral_departure") or {}
            expected.update({"max_d_lateral_m": (m.get("max_d_lateral_m"), config.max_d_lateral_m),
                             "lateral_departure_consecutive_frames": (ld.get("consecutive_frames"), config.lateral_departure_consecutive_frames),
                             "lateral_departure_min_duration_s": (ld.get("min_duration_s"), config.lateral_departure_min_duration_s)})
        bad = {k: v for k, v in expected.items() if v[0] is None or abs(float(v[0]) - float(v[1])) > 1e-12}
        if bad:
            raise ValueError(f"adapter 런타임 문턱이 config(승인값) 와 다르다 — fail-closed: {bad}")
        return m

    # ── 세션/시퀀스 경계 ─────────────────────────────────────────────────
    def open_session(self, *, run_id: str, role: str, n_rows: int, adapter_manifest: Optional[Mapping[str, object]] = None) -> None:
        if adapter_manifest is None:
            adapter_manifest = self.adapter_manifest
        if self._run_id and str(run_id) != self._run_id:
            self._acks_by_step = {}                       # 이전 세션의 ACK 캐시는 새 run 에 유효하지 않다 (재개는 resume ACK 로)
        self._run_id = str(run_id)
        self.ledger.append("session_header", run_id=run_id, role=role, n_rows=n_rows,
                           adapter=dict(adapter_manifest) if adapter_manifest else None,
                           schedule_sha256=self.config.schedule_sha256, features=self.spec.meta(),
                           bounds=self.config.bounds.as_dict(), anchor_y=self.config.anchor_y, corridor_half_width_m=self.config.corridor_half_width_m,
                           thresholds={"hard_abort_roll_deg": self.config.hard_abort_roll_deg,
                                       "hard_abort_pitch_deg": self.config.hard_abort_pitch_deg,
                                       "imu_stale_s": self.config.imu_stale_s,
                                       "min_marker_frames_forward": self.config.min_marker_frames_forward,
                                       "marker_stale_s": self.config.marker_stale_s},
                           reward=self.reward_spec.manifest(), pending_schema=PENDING_SCHEMA_V3,
                           provenance=dict(self.config.provenance))

    def new_fsm(self, sequence_id: int, n_steps: int, *, condition: str) -> MelonSequenceFsmV3:
        if condition not in CONDITIONS:
            raise ValueError(f"condition 은 {CONDITIONS} 중 하나")
        # v2 FSM 은 대칭 limits 객체를 요구하므로 절대 범위 폭으로 채운 dummy 를 넘기고, 실제 검사는 v3 bounds 로 한다
        from payload_rl.melon_action import ResidualYLimits
        width = self.config.bounds.absolute_y_max - self.config.bounds.absolute_y_min
        dummy = ResidualYLimits(delta_y_limit=self.config.bounds.delta_y_limit,
                                cumulative_y_limit=max(abs(self.config.bounds.absolute_y_min),
                                                       abs(self.config.bounds.absolute_y_max), width))
        fsm = MelonSequenceFsmV3(limits=dummy, schedule_sha256=self.config.schedule_sha256,
                                 sequence_id=sequence_id, sequence_start_y=self.config.anchor_y,
                                 neutral_y=self.config.safe_return_neutral_y, steps_per_sequence=n_steps,
                                 bounds=self.config.bounds)
        fsm.reset_sequence_start()
        return fsm

    # ── 물리 적용 (외생 실패 = fail-closed, 미소비) ─────────────────────────
    def _set_offset(self, fsm: MelonSequenceFsmV3, value: float, *, restore_to: float, step: SequenceStepV3,
                    condition: str) -> None:
        if not self.config.bounds.contains(value):
            self.ledger.append("action_rejected", role=step.role, sequence_id=step.sequence_id,
                               step_idx=step.step_idx, condition=condition, raw_target_y=value,
                               reason="absolute target outside bounds (pre-apply guard)")
            raise ActionRejected(f"절대 target {value:+.4f} 이 범위 밖이다")
        try:
            self.adapter.set_offset(self.config.fixed_offset_x, value, self.config.fixed_declared_mass_kg)
            self._apply_stamp = self.adapter.now()
        except Exception as exc:                        # noqa: BLE001
            outcome = fsm.fail_set_param(str(exc), restore_to=restore_to)
            try:
                self.adapter.set_offset(self.config.fixed_offset_x, restore_to, self.config.fixed_declared_mass_kg)
            except Exception:                           # noqa: BLE001
                pass
            self.ledger.append("exogenous_censor", role=step.role, sequence_id=step.sequence_id,
                               step_idx=step.step_idx, condition=condition, reason=f"set_param_failed:{exc}",
                               consumed=False, restored_y=restore_to)
            self.reports.append(StepReportV3(step.role, step.sequence_id, step.step_idx, condition, outcome,
                                             restore_to, fsm.carried_y, 0.0, classification="exogenous_censor"))
            if not bool(self.adapter.confirm(f"/set_param 실패({exc}) — 복원 {restore_to:+.4f}. 운영자 확인")):
                raise OperatorConfirmationRequired("set_param 실패 확인 없음 — 자동 재시도하지 않는다")
            raise SetParamFailure(str(exc)) from exc

    def _apply_and_settle(self, fsm, value, *, step, condition):
        self._set_offset(fsm, value, restore_to=fsm.carried_y, step=step, condition=condition)
        fsm.apply_carried()
        self.adapter.wait_settled()
        fsm.mark_settled()

    def _fresh_observation(self, fsm: MelonSequenceFsmV3) -> np.ndarray:
        """carried 재적용·정착 뒤의 **새** 관측만 허용. 적용 이전 stamp 의 관측은 거부."""
        ok, why = fsm.can_observe()
        if not ok:
            raise FsmContractError(f"관측 불가: {why}")
        raw = np.asarray(self.adapter.observe_raw_state(), dtype=np.float32)
        stamp = float(self.adapter.observation_stamp())
        if stamp < self._apply_stamp:
            raise FsmContractError(f"stale observation: obs stamp {stamp:.3f} < apply stamp {self._apply_stamp:.3f} — "
                                   "carried 재적용 뒤 fresh 관측이 필요하다")
        if raw.shape != (35,):
            raise FsmContractError(f"raw 관측 차원 {raw.shape} — (35,) 이어야 한다")
        fsm.observe()
        return raw

    def _imu_gate(self, step, condition) -> None:
        """센서 결손(stale/non-finite) = 외생 측정 실패(RuntimeError). 자세 문턱 초과 = 행동 원인 안전 terminal(SafetyLimitExceeded)."""
        roll, pitch, age = self.adapter.imu_snapshot()
        reason, kind = None, None
        if not (np.isfinite(roll) and np.isfinite(pitch)):
            reason, kind = "imu_non_finite", "exogenous"
        elif age > self.config.imu_stale_s:
            reason, kind = f"imu_stale:{age:.2f}s>{self.config.imu_stale_s}s", "exogenous"
        elif abs(roll) > self.config.hard_abort_roll_deg:
            reason, kind = f"roll_abort:{roll:+.2f}>{self.config.hard_abort_roll_deg}", "safety"
        elif abs(pitch) > self.config.hard_abort_pitch_deg:
            reason, kind = f"pitch_abort:{pitch:+.2f}>{self.config.hard_abort_pitch_deg}", "safety"
        self.ledger.append("imu_gate", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, roll_deg=roll, pitch_deg=pitch, age_s=age, passed=reason is None,
                           reason=reason or "ok", gate_kind=kind or "ok")
        if kind == "exogenous":
            raise RuntimeError(reason)
        if kind == "safety":
            raise SafetyLimitExceeded(reason)

    # ── 적재 확인 (amendment §7) ─────────────────────────────────────────
    @property
    def run_id(self) -> str:
        return self._run_id

    def request_load_ack(self, step: SequenceStepV3, *, kind: str = "load",
                         resumes_request_id: Optional[str] = None) -> Dict[str, object]:
        """`step` 상태(step.cumulative_melon_ids) 가 되도록 적재됐음을 운영자가 확인한다. step 0 은 kind="l0"(빈 바구니, 입력 00).
        성공 시 원장 melon_load_ack 를 **먼저** 기록하고 그 기록을 돌려준다 — 호출자는 기록 성공 뒤에만 전이한다.
        빈 입력·불일치·EOF 는 melon_load_ack_failed 후 OperatorConfirmationRequired; KeyboardInterrupt 는 기록 후 그대로 올린다."""
        if kind not in LOAD_ACK_KINDS:
            raise ValueError(f"load-ack kind 는 {LOAD_ACK_KINDS} 중 하나 ({kind!r})")
        if not self._run_id:
            raise ValueError("open_session(run_id) 전에는 적재 확인을 받을 수 없다 — ACK 는 run_id 에 결합된다")
        # 새 확인 요청이 **시작**되면 같은 step 의 이전 성공 ACK 는 실행 자격을 잃는다(Codex 16:29 R4).
        # 이후 빈 입력·오입력·EOF·인터럽트·참조 불일치·원장 기록 실패 어느 경로로 끝나도 새 성공 ACK 전까지 run_step 은 거부된다.
        self._acks_by_step.pop((step.sequence_id, step.step_idx), None)
        if self.last_load_ack and (self.last_load_ack.get("sequence_id"), self.last_load_ack.get("step_idx")) == (step.sequence_id, step.step_idx):
            self.last_load_ack = None
        if kind == "resume" and not resumes_request_id:
            raise ValueError("resume ACK 는 이전 request_id 참조가 필요하다")
        if kind == "l0" and step.step_idx != 0:
            raise ValueError("l0 ACK 는 step 0(빈 바구니) 에만")
        if kind == "load" and step.step_idx == 0:
            kind = "l0"
        expected = load_ack_code(step.added_melon_id) if step.step_idx > 0 else LOAD_ACK_L0_CODE
        if kind == "resume":
            ref = self._find_ack_record(resumes_request_id)
            bad = (ref is None or ref.get("schedule_sha256") != self.config.schedule_sha256
                   or ref.get("registry_sha256") != self._registry_sha256
                   or int(ref.get("sequence_id", -1)) != step.sequence_id or int(ref.get("step_idx", -1)) != step.step_idx
                   or list(ref.get("cumulative_melon_ids") or []) != list(step.cumulative_melon_ids))
            if bad:
                self.ledger.append("melon_load_ack_failed", reason="invalid_resume_reference", operator_input="",
                                   role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx, request_id="",
                                   ack_kind=kind, melon_id=step.added_melon_id, expected_code=expected,
                                   resumes_request_id=resumes_request_id)
                raise OperatorConfirmationRequired(
                    f"재개 참조 {resumes_request_id!r} 가 원장에 없거나 같은 schedule/registry/단계/적재 구성에 대응하지 않는다 — 입력을 요청하지 않는다")
        req = LoadAckRequest(request_id=uuid.uuid4().hex, ack_kind=kind, sequence_id=step.sequence_id, step_idx=step.step_idx,
                             melon_id=step.added_melon_id, expected_code=expected,
                             cumulative_melon_ids=tuple(step.cumulative_melon_ids), adopted_mass_g=float(step.added_mass_g),
                             cumulative_added_mass_g=float(step.cumulative_added_mass_g),
                             logged_total_mass_kg=float(step.logged_total_mass_kg), resumes_request_id=resumes_request_id)
        req = LoadAckRequest(**{**req.__dict__, "display_lines": tuple(format_load_request(req))})
        common = dict(role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx, request_id=req.request_id,
                      ack_kind=kind, melon_id=step.added_melon_id, expected_code=expected, resumes_request_id=resumes_request_id)
        try:
            raw = self.adapter.prompt_load_input(req)
        except EOFError:
            raw, reason = "", "eof"
        except KeyboardInterrupt:
            self.ledger.append("melon_load_ack_failed", reason="interrupted", operator_input="", **common)
            raise
        else:
            reason = None
        text = "" if raw is None else str(raw).strip()
        if reason is None:
            reason = "empty" if not text else ("mismatch" if text != expected else None)
        if reason is not None:
            self.ledger.append("melon_load_ack_failed", reason=reason, operator_input=text, **common)
            raise OperatorConfirmationRequired(
                f"참외 적재 확인 실패({reason}): sequence {step.sequence_id} step {step.step_idx} "
                f"{step.added_melon_id or '빈 바구니'} — 기대 입력 {expected!r}, 받은 입력 {text!r}")
        rec = self.ledger.append("melon_load_ack", run_id=self._run_id, schedule_sha256=self.config.schedule_sha256,
                                 registry_sha256=self._registry_sha256,
                                 adopted_mass_g=float(step.added_mass_g), cumulative_melon_ids=list(step.cumulative_melon_ids),
                                 cumulative_added_mass_g=float(step.cumulative_added_mass_g),
                                 logged_total_mass_kg=float(step.logged_total_mass_kg),
                                 ack_wall_kst=datetime.now().astimezone().isoformat(timespec="seconds"),
                                 ack_monotonic=float(self.adapter.now()), operator_input=text, note=LOAD_ACK_NOTE, **common)
        self.last_load_ack = dict(rec)
        self._acks_by_step[(step.sequence_id, step.step_idx)] = dict(rec)
        return dict(rec)

    def _find_ack_record(self, request_id: Optional[str]) -> Optional[Mapping[str, object]]:
        """보존 원장에서 request_id 의 melon_load_ack 를 찾는다(재개는 다른 run_id 여도 같은 원장 파일이면 참조 가능)."""
        if not request_id:
            return None
        for r in EventLedgerV3.replay(self.ledger.path):
            if r.get("kind") == "melon_load_ack" and r.get("request_id") == request_id:
                return r
        return None

    def _require_valid_ack(self, step: SequenceStepV3, condition: str) -> Dict[str, object]:
        """실행 진입 게이트(R1): 이 run·schedule·registry·sequence·step 에 유효한 ACK 가 없으면 set_offset/begin_trial/drive 이전에 거부."""
        rec = self._acks_by_step.get((step.sequence_id, step.step_idx))
        if not load_ack_valid_for(rec, run_id=self._run_id, schedule_sha256=self.config.schedule_sha256,
                                  sequence_id=step.sequence_id, step_idx=step.step_idx, registry_sha256=self._registry_sha256) \
                or list(rec.get("cumulative_melon_ids") or []) != list(step.cumulative_melon_ids):
            self.ledger.append("melon_load_ack_failed", reason="no_valid_ack_at_step_entry", operator_input="",
                               role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx, request_id="",
                               ack_kind="entry_gate", melon_id=step.added_melon_id, condition=condition,
                               expected_code=(load_ack_code(step.added_melon_id) if step.step_idx > 0 else LOAD_ACK_L0_CODE),
                               resumes_request_id=None)
            raise OperatorConfirmationRequired(
                f"sequence {step.sequence_id} step {step.step_idx} 에 유효한 적재 확인(ACK) 이 없다 — "
                "request_load_ack(L0 는 kind='l0') 뒤에만 실행할 수 있다")
        return rec

    def _load_ack_meta(self, step: SequenceStepV3) -> Optional[Dict[str, object]]:
        rec = self._acks_by_step.get((step.sequence_id, step.step_idx))
        if rec is None:
            return None
        return {"request_id": rec["request_id"], "ack_kind": rec["ack_kind"], "ack_wall_kst": rec["ack_wall_kst"],
                "operator_input": rec["operator_input"], "resumes_request_id": rec.get("resumes_request_id")}

    # ── 행동 제안 ────────────────────────────────────────────────────────
    def _propose(self, step: SequenceStepV3, condition: str, policy_state: np.ndarray, pre_y: float
                 ) -> Tuple[float, str]:
        if condition == "BEHAVIOR":
            if step.behavior_target_y is None:
                raise ValueError("behavior 수집 step 에 target 이 없다")
            return float(step.behavior_target_y) - pre_y, "behavior_grid"
        if condition == "B":
            return float(self.config.anchor_y) - pre_y, "fixed_b"      # B 는 anchor 유지 (delta 0)
        fn = self.policies.get(condition)
        if fn is None:
            raise ValueError(f"{condition} 조건에는 행동 콜러블(policies[{condition!r}]) 이 필요하다")
        return float(fn(policy_state)), POLICY_SOURCE.get(condition, "policy")

    @property
    def policy(self):
        return self.policies.get("C")

    @policy.setter
    def policy(self, fn):
        if fn is None:
            self.policies.pop("C", None)
        else:
            self.policies["C"] = fn

    # ── 한 step ──────────────────────────────────────────────────────────
    def run_step(self, fsm: MelonSequenceFsmV3, step: SequenceStepV3, next_step: Optional[SequenceStepV3], *,
                 condition: str = "BEHAVIOR", store: bool = True, advance: bool = True) -> StepReportV3:
        """advance=False (짝 평가): 도착·commit 뒤 참외 투입/다음 step 진입을 하지 않고 ADD_MELON 에서 멈춘다.
        같은 적재 상태에서 다른 조건을 먼저 실행해야 하기 때문이다. 평가기가 `advance_chain()` 으로 이어간다."""
        if step.step_idx != fsm.step_idx or step.sequence_id != fsm.sequence_id:
            raise OperatorConfirmationRequired(f"schedule({step.sequence_id}/{step.step_idx}) 와 FSM"
                                               f"({fsm.sequence_id}/{fsm.step_idx}) 위치가 다르다")
        ack = self._require_valid_ack(step, condition)         # R1: 유효 ACK 없이는 어떤 장치 호출도 하지 않는다
        pre_y = fsm.carried_y
        self.ledger.append("step_open", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, carried_y=pre_y, required_melons=list(step.cumulative_melon_ids),
                           load_ack_request_id=ack["request_id"],
                           n_required=len(step.cumulative_melon_ids), added_melon_id=step.added_melon_id,
                           logged_total_mass_kg=step.logged_total_mass_kg)
        if fsm.phase is Phase.APPLY_CARRIED:
            self._apply_and_settle(fsm, pre_y, step=step, condition=condition)
        raw_state = self._fresh_observation(fsm)
        policy_state = self.spec.select(raw_state)

        delta_y, source = self._propose(step, condition, policy_state, pre_y)
        ok, why, post_pred = self.config.bounds.check(pre_y, delta_y)
        diag = getattr(self.policies.get(condition), "last_choice", None) if condition in self.policies else None
        self.ledger.append("action_proposed", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, source=source, carried_y=pre_y, raw_delta_y=delta_y,
                           raw_target_y=pre_y + delta_y, accepted=ok, reason=why,
                           policy_diagnostics=(dict(diag) if isinstance(diag, dict) else None))
        if not ok:
            self.ledger.append("action_rejected", role=step.role, sequence_id=step.sequence_id,
                               step_idx=step.step_idx, condition=condition, raw_delta_y=delta_y,
                               raw_target_y=pre_y + delta_y, reason=why, clipped=False)
            self.reports.append(StepReportV3(step.role, step.sequence_id, step.step_idx, condition,
                                             StepOutcome(False, False, False, f"action_rejected:{why}"),
                                             pre_y, pre_y, delta_y, classification="action_rejected"))
            raise ActionRejected(why)
        post_y, physical = fsm.apply_policy_delta(delta_y)
        self._set_offset(fsm, post_y, restore_to=pre_y, step=step, condition=condition)
        self.adapter.wait_settled()
        self.ledger.append("action_applied", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, source=source, pre_y=pre_y, delta_y=delta_y, post_y=post_y,
                           physical=[float(v) for v in physical])
        self._trial_uid += 1

        # ── trial lifecycle (collector 소유): IMU 게이트 → begin_trial(기준선 시작) → drive(기준선 확정·게이트·forward) → measure → finish.
        #    어떤 실패 경로에서도 abort_trial(멱등) 로 context 를 남기지 않는다.
        trial_open = False
        try:
            self._imu_gate(step, condition)
            self.adapter.begin_trial(step.sequence_id, step.step_idx, condition, self._trial_uid)
            trial_open = True
            self.ledger.append("trial_open", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                               condition=condition, trial_uid=self._trial_uid)
            self.adapter.drive_forward()
            rms_m, signed_bias, n_used = self.adapter.measure_reward()
            # Marker 측정 유효성: 비유한/프레임 부족은 **외생 측정 실패**(step 미소비). 대체 reward 없음.
            if not (np.isfinite(rms_m) and np.isfinite(signed_bias)):
                raise RuntimeError(f"marker metrics non-finite (rms={rms_m}, bias={signed_bias})")
            if int(n_used) < int(self.config.min_marker_frames_forward):
                raise RuntimeError(f"marker frames {int(n_used)} < min_marker_frames_forward {self.config.min_marker_frames_forward}")
            reward = self.reward_spec.compute(float(rms_m), float(signed_bias), float(delta_y))
            self.adapter.finish_trial()
            trial_open = False
        except LateralDepartureExceeded as exc:          # 지속 측방 이탈 = 행동 원인 performance terminal(−50), 주행 후 판정 (사용자 결정 09-09)
            self._abort_trial_keep_cause(step, condition, f"lateral_departure:{exc}")
            return self._store_safety_terminal(fsm, step, condition, raw_state, policy_state, pre_y, post_y,
                                               delta_y, physical, exc, store=store, terminal_kind="lateral_departure",
                                               departure_stats=dict(getattr(exc, "stats", {}) or {}))
        except SafetyLimitExceeded as exc:
            self._abort_trial_keep_cause(step, condition, f"safety:{exc}")
            return self._store_safety_terminal(fsm, step, condition, raw_state, policy_state, pre_y, post_y,
                                               delta_y, physical, exc, store=store, terminal_kind="posture")
        except OperatorDiscard as exc:
            self._abort_trial_keep_cause(step, condition, f"discard:{exc}")
            return self._exogenous(fsm, step, condition, pre_y, delta_y, f"operator_discard:{exc}",
                                   fsm.user_discard(str(exc)))
        except Exception as exc:                        # noqa: BLE001
            self._abort_trial_keep_cause(step, condition, f"measurement_failed:{exc}")
            report = self._exogenous(fsm, step, condition, pre_y, delta_y, f"measurement_failed:{exc}",
                                     fsm.fail_measurement(str(exc)))
            if not bool(self.adapter.confirm(f"측정 실패({exc}) — 같은 step 재시도?")):
                raise OperatorConfirmationRequired("측정 실패 재시도 확인 없음") from exc
            raise MeasurementFailure(str(exc)) from exc
        except BaseException as exc:                    # KeyboardInterrupt/SystemExit — 정리만 하고 원인을 그대로 올린다
            self._abort_trial_keep_cause(step, condition, f"interrupted:{type(exc).__name__}")
            # 측정되지 않은 trial: FSM 을 pre-step 으로 되돌려(미소비) 재개 시 같은 step 을 다시 돌릴 수 있게 한다
            outcome = fsm.fail_measurement(f"interrupted:{type(exc).__name__}")
            self._exogenous(fsm, step, condition, pre_y, delta_y, f"interrupted:{type(exc).__name__}", outcome)
            raise

        fsm.arrive()
        dstats = getattr(self.adapter, "last_departure_stats", None)
        max_abs = float(dstats["max_abs_d_lateral_m"]) if isinstance(dstats, dict) and dstats.get("max_abs_d_lateral_m") is not None else None
        self.ledger.append("trial_result", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, trial_uid=self._trial_uid, reward=float(reward),
                           reward_kind=self.reward_spec.kind, signed_bias_m=float(signed_bias),
                           d_lat_rms_m=float(rms_m), n_used=int(n_used), success=True,
                           max_abs_d_lateral_m=max_abs,                                 # 보조 지표: 통로 반폭 초과율(판정 아님)
                           corridor_exceeded=(None if max_abs is None or self.config.corridor_half_width_m is None else bool(max_abs > self.config.corridor_half_width_m)))
        record = PendingRecord(
            sequence_id=step.sequence_id, step_idx=step.step_idx, schedule_sha256=self.config.schedule_sha256,
            pre_y=pre_y, post_y=post_y, behavior_target_y=(step.behavior_target_y if step.behavior_target_y is not None
                                                          else post_y),
            policy_action_delta_y=delta_y, reward=float(reward), raw_reward=float(reward), d_lateral=float(signed_bias),
            raw_state=[float(v) for v in raw_state], selected_policy_state=[float(v) for v in policy_state],
            physical_delta_3d=[float(v) for v in physical], trial_uid=self._trial_uid,
            metadata=self._metadata(step, condition, source))
        if store:
            self.journal.write(record)
            self.ledger.append("pending_written", sequence_id=step.sequence_id, step_idx=step.step_idx, condition=condition)
        outcome = fsm.commit_step()
        self.ledger.append("step_final", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, consumed=True, stored=store, terminal=outcome.terminal,
                           transition="advance" if not outcome.terminal else "sequence_done")
        try:
            if outcome.terminal:
                if store:
                    self._push(record, next_raw=raw_state, next_policy=policy_state, sequence_done=True,
                               step=step, condition=condition, source=source)
            elif not advance:
                if self.config.use_neutral_on_return:
                    fsm.safe_return_neutral()
                    self.adapter.set_offset(self.config.fixed_offset_x, self.config.safe_return_neutral_y,
                                            self.config.fixed_declared_mass_kg)
                fsm.add_melon()                      # ADD_MELON 에서 대기 — 평가기가 advance_chain 으로 진행
            else:
                if self.config.use_neutral_on_return:
                    fsm.safe_return_neutral()
                    self.adapter.set_offset(self.config.fixed_offset_x, self.config.safe_return_neutral_y,
                                            self.config.fixed_declared_mass_kg)
                fsm.add_melon()
                if next_step is not None:
                    self.request_load_ack(next_step)             # 원장 기록 성공 뒤에만 아래 전이 (실패는 예외로 위 except 로)
                fsm.begin_next_step()
                self.adapter.set_offset(self.config.fixed_offset_x, fsm.carried_y, self.config.fixed_declared_mass_kg)
                self._apply_stamp = self.adapter.now()
                fsm.apply_carried()
                self.adapter.wait_settled()
                fsm.mark_settled()
                if store:
                    next_raw = self._fresh_observation(fsm)
                    fsm.phase = Phase.OBSERVE           # observe() 는 pre_step_y 만 갱신 — 다음 run_step 이 다시 관측
                    self._push(record, next_raw=next_raw, next_policy=self.spec.select(next_raw),
                               sequence_done=False, step=step, condition=condition, source=source)
        except Exception as exc:                        # noqa: BLE001
            self.journal.audit("completion_failed", {"sequence_id": step.sequence_id, "step_idx": step.step_idx,
                                                     "reason": str(exc), "retry_same_step": False})
            self.adapter.confirm(f"step {step.step_idx} 도착·측정은 끝났고 pending 에 남았으나 완성 실패({exc}). "
                                 "같은 step 을 다시 돌리지 않는다")
            raise PendingCompletionRequired(f"step {step.step_idx} 완성 실패: {exc}") from exc
        if store:
            self.journal.complete(operator_confirmed=True, reason="inline_completion")
            self.ledger.append("pending_completed", sequence_id=step.sequence_id, step_idx=step.step_idx, condition=condition)
        report = StepReportV3(step.role, step.sequence_id, step.step_idx, condition, outcome, pre_y, post_y, delta_y,
                              float(reward), float(signed_bias), classification="stored" if store else "evaluated",
                              rms=float(rms_m))
        self.reports.append(report)
        return report

    def advance_chain(self, fsm: MelonSequenceFsmV3) -> int:
        """짝 평가에서 참외 투입 확인 뒤 chain 을 다음 step 으로. carried 재적용은 다음 run_step 이 한다."""
        if fsm.phase is not Phase.ADD_MELON:
            raise FsmContractError(f"advance_chain 은 ADD_MELON 에서만 (현재 {fsm.phase.value})")
        return fsm.begin_next_step()

    def _abort_trial_keep_cause(self, step, condition, reason: str) -> None:
        """멱등 abort. flush 오류는 원장에 별도 이벤트로 남기되 **원래 실패 분류를 바꾸지 않는다**. abort 자체의 예외도 삼킨다(원인 보존)."""
        try:
            errors = self.adapter.abort_trial(reason) or []
        except Exception as exc:                        # noqa: BLE001
            errors = [f"abort_trial_raised:{exc}"]
        if errors:
            self.ledger.append("evidence_flush_failed", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                               condition=condition, during=reason, errors=[str(e) for e in errors],
                               note="원래 실패 회계는 유지된다; 증거 파일 결손은 별도 검토 대상")

    def _exogenous(self, fsm, step, condition, pre_y, delta_y, reason, outcome) -> StepReportV3:
        self.ledger.append("exogenous_censor", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, reason=reason, consumed=False, restored_y=fsm.carried_y)
        report = StepReportV3(step.role, step.sequence_id, step.step_idx, condition, outcome, pre_y, fsm.carried_y,
                              delta_y, classification="exogenous_censor")
        self.reports.append(report)
        return report

    def _store_safety_terminal(self, fsm, step, condition, raw_state, policy_state, pre_y, post_y, delta_y,
                               physical, exc, *, store: bool, terminal_kind: str = "posture",
                               departure_stats: Optional[Dict[str, object]] = None) -> StepReportV3:
        """행동 원인 terminal(posture = 자세 전도 / lateral_departure = 지속 측방 이탈) — penalty 저장 + episode 실패. **censor 가 아니다.** 자동 재진행 금지."""
        outcome = fsm.safety_terminal(f"{terminal_kind}:{exc}")
        # 2-phase(Codex 14:01 R4): (1) detected/intent 원장 → (2) durable 행 → (3) committed 원장(stored=True).
        # 어느 사이에서 죽어도 runner 는 detected 만 있는 terminal 을 보고 자동 재실행하지 않고, durable (run_id, trial_uid) 대조로 commit 을 복구하거나 차단한다.
        self.ledger.append("safety_terminal_detected", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, reason=str(exc), terminal_kind=terminal_kind, trial_uid=self._trial_uid, store=bool(store),
                           penalty=self.config.safety_penalty_reward, departure_stats=departure_stats)
        if store:
            self._push_transition(MelonTransition(
                raw_state=raw_state, selected_policy_state=policy_state, policy_action_delta_y=delta_y,
                physical_delta_3d=tuple(physical), reward=self.config.safety_penalty_reward,
                raw_reward=self.config.safety_penalty_reward, actual_next_raw_state=raw_state,
                actual_next_policy_state=policy_state, sequence_done=True, sequence_id=step.sequence_id,
                step_idx=step.step_idx, trial_uid=self._trial_uid, pre_y=pre_y, post_y=post_y,
                behavior_target_y=(step.behavior_target_y if step.behavior_target_y is not None else post_y),
                success=False, reason=f"safety_terminal:{terminal_kind}:{exc}", schedule_sha256=self.config.schedule_sha256,
                d_lateral=float("nan"), metadata=self._metadata(step, condition, "n/a")))
        self.ledger.append("safety_terminal", role=step.role, sequence_id=step.sequence_id, step_idx=step.step_idx,
                           condition=condition, reason=str(exc), terminal_kind=terminal_kind, departure_stats=departure_stats,
                           penalty=self.config.safety_penalty_reward, trial_uid=self._trial_uid, committed=True,
                           stored=bool(store), terminal=True, is_censor=False, remaining_steps_structurally_unavailable=True)
        self.adapter.confirm(f"행동 원인 terminal[{terminal_kind}]({exc}) — sequence {step.sequence_id} {condition} 실패. 자동 재진행 금지")
        report = StepReportV3(step.role, step.sequence_id, step.step_idx, condition, outcome, pre_y, post_y, delta_y,
                              self.config.safety_penalty_reward, None, classification="safety_terminal")
        self.reports.append(report)
        return report

    def _push_transition(self, tr: "MelonTransition") -> None:
        """durable log(정본) 먼저, 메모리 buffer 다음 — 안전 terminal −50 행도 같은 경로(Codex 2026-09-09 R2: 재구성 buffer 에서 소실되던 결함)."""
        if self.durable_log is not None:
            self.durable_log.append(tr)
        self.buffer.push(tr)

    def _push(self, record: PendingRecord, *, next_raw, next_policy, sequence_done, step, condition, source):
        tr = MelonTransition(
            raw_state=np.asarray(record.raw_state, dtype=np.float32),
            selected_policy_state=np.asarray(record.selected_policy_state, dtype=np.float32),
            policy_action_delta_y=record.policy_action_delta_y, physical_delta_3d=tuple(record.physical_delta_3d),
            reward=record.reward, raw_reward=record.raw_reward,
            actual_next_raw_state=np.asarray(next_raw, dtype=np.float32),
            actual_next_policy_state=np.asarray(next_policy, dtype=np.float32),
            sequence_done=sequence_done, sequence_id=record.sequence_id, step_idx=record.step_idx,
            trial_uid=record.trial_uid, pre_y=record.pre_y, post_y=record.post_y,
            behavior_target_y=record.behavior_target_y, success=True, reason="success",
            schedule_sha256=record.schedule_sha256, d_lateral=record.d_lateral,
            metadata=self._metadata(step, condition, source))
        self._push_transition(tr)

    def _metadata(self, step: SequenceStepV3, condition: str, source: str) -> Dict[str, object]:
        """참외 ID·질량·인덱스는 metadata 에만. 정책 입력에는 절대 넣지 않는다 (계약 테스트가 확인)."""
        md = {"schema_v3": BUFFER_SCHEMA_V3, "role": step.role, "condition": condition, "action_source": source,
              "added_melon_id": step.added_melon_id, "cumulative_melon_ids": "+".join(step.cumulative_melon_ids),
              "added_mass_g": step.added_mass_g, "cumulative_added_mass_g": step.cumulative_added_mass_g,
              "logged_total_mass_kg": step.logged_total_mass_kg, "panel_id": step.panel_id,
              "pair_order": step.pair_order, "mass_label": step.mass_label, "group_order": step.group_order,
              "load_ack": self._load_ack_meta(step), "run_id": self._run_id,
              "d_lateral_semantics": "signed_bias_m",
              "reward_kind": self.reward_spec.kind}
        return md

    # ── sequence 하나 (BEHAVIOR 수집) ─────────────────────────────────────
    def run_sequence(self, steps: Sequence[SequenceStepV3], *, condition: str = "BEHAVIOR",
                     max_retries: int = 3) -> List[StepReportV3]:
        steps = list(steps)
        fsm = self.new_fsm(steps[0].sequence_id, len(steps), condition=condition)
        self.ledger.append("sequence_open", role=steps[0].role, sequence_id=steps[0].sequence_id, condition=condition,
                           pair_order=steps[0].pair_order, n_steps=len(steps),
                           order_ids=list(steps[-1].cumulative_melon_ids), anchor_y=self.config.anchor_y)
        self.request_load_ack(steps[0], kind="l0")            # 빈 바구니 확인 (입력 00) — 실패 시 시작하지 않는다
        out: List[StepReportV3] = []
        index, retries = 0, 0
        while index < len(steps):
            step = steps[index]
            nxt = steps[index + 1] if index + 1 < len(steps) else None
            try:
                report = self.run_step(fsm, step, nxt, condition=condition)
            except PendingCompletionRequired:
                raise
            except ActionRejected:
                # 범위 밖 제안: 미소비. behavior grid 라면 schedule 자체가 틀린 것 → 운영자 확인
                raise OperatorConfirmationRequired(f"sequence {step.sequence_id} step {step.step_idx}: 제안 행동이 범위 밖 "
                                                   "— clip 하지 않고 중단한다")
            except (MeasurementFailure, SetParamFailure):
                retries += 1
                if retries > max_retries:
                    raise OperatorConfirmationRequired(f"step {step.step_idx} 재시도 {max_retries}회 초과")
                continue
            out.append(report)
            if report.outcome.terminal:
                break
            if report.outcome.consumed:
                retries = 0
                index += 1
        self.ledger.append("sequence_end", role=steps[0].role, sequence_id=steps[0].sequence_id, condition=condition,
                           stored_transitions=fsm.stored_transitions, failed=fsm.phase is Phase.SEQUENCE_FAILED)
        return out

    def close_session(self, *, complete: bool) -> None:
        self.ledger.append("session_end", complete=bool(complete), n_reports=len(self.reports),
                           n_buffer=len(self.buffer))

    # ── 재개 ─────────────────────────────────────────────────────────────
    def resume_guard(self, *, expected_sequence_id: int, expected_step_idx: int, carried_y: float):
        return self.journal.inspect_for_resume(schedule_sha256=self.config.schedule_sha256,
                                               expected_sequence_id=expected_sequence_id,
                                               expected_step_idx=expected_step_idx, carried_y=carried_y)
