"""탐색적 C 물리시험의 **동결 계약** 한 곳 (사전등록 v3).

정본: `results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md`
      sha256 `7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c`

왜 모듈인가 — FSM·스케줄 생성기·분석기가 같은 상수를 따로 들고 있으면 한쪽만 조용히 바뀐다.
그리고 상수만 들고 있으면 "사전등록이 실제로 그 내용인지" 는 아무도 확인하지 않는다
(Codex `20260901_124401` F4: `/tmp` 에서 실행해도 도구가 그냥 성공했다). 그래서 여기서
**실제 파일 bytes 를 해시해 대조**하는 것까지 제공한다.

계약을 바꾸려면 사전등록 버전을 올리고 이 파일의 상수를 함께 갱신해야 한다.
"""
from __future__ import annotations

import hashlib
import os
from typing import Sequence

# ── 팔과 행동 (사전등록 §2·§9) ────────────────────────────────────────────────
ARMS = ("A1", "A2", "A3")
FIXED_DELTA = {
    # K = median(clip(pi(P))) — P 블록 72 상태의 결정적 출력 중앙값
    "A2": (0.022964, -0.054261, -0.400786),
    # B 응답면의 zero-bias root (REC72-all)
    "A3": (0.0, -0.028326, 0.0),
}
# 정책을 호출하는 팔 = clip 을 허용된 기록 사건으로 다루는 팔
POLICY_ARMS = ("A1",)
from types import MappingProxyType as _MPT  # noqa: E402
FIXED_DELTA = _MPT(dict(FIXED_DELTA))       # 모듈 상수도 읽기 전용 (등록 후 변경 차단)

# ── 무작위화 (사전등록 §5) ───────────────────────────────────────────────────
SEED = 20260901
N_BLOCKS = 10
BLOCK_SIZE = len(ARMS)
N_CELLS = N_BLOCKS * BLOCK_SIZE
SEQUENCE = (
    "A3", "A2", "A1", "A1", "A2", "A3", "A3", "A2", "A1", "A2",
    "A3", "A1", "A3", "A2", "A1", "A3", "A2", "A1", "A3", "A2",
    "A1", "A1", "A2", "A3", "A3", "A1", "A2", "A2", "A1", "A3",
)
SEQUENCE_SHA256 = "cb7f8b1019ef7733e8ca6b7a9177dc7aa5de849e812bf5b912b68555cc0d05ff"

# ── 사전등록 문서 ────────────────────────────────────────────────────────────
PREREG_RELPATH = "results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md"
PREREG_SHA256 = "7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c"

# 검열 한 cell 을 몇 번까지 시도하는가 (사전등록 §7: 한 번만 재시도 = 2)
CELL_CENSOR_LIMIT = 2
# 동결 checkpoint (v3 §9) — A1 정책의 정체. 런처·노드·이벤트 header·analyzer 가 전부 이
# 값에 pin 된다. 초기 가중치(미로드 agent)로 A1 이 돌 수 있는 경로를 막는 근거다
# (Codex `20260902_141059` F1).
CKPT_RELPATH = ("results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/"
                "checkpoints/seed11_20260828_174215.pt")
CKPT_SHA256 = "3766bb7cd6f5196036f8b59f063031d1343a7f8fd1d6d11904c8fbfe5f30d823"
CKPT_TRAINING_MANIFEST_SHA256 = (
    "e6a0d011cba70397a283961f6d2f71166c4fc4c48039e1e5f3c11d07f0c381e0")


# ── 검열 사유 스키마 (실제 `_write_stats`/원장 outcome) ──────────────────────
# 광범위 prefix 를 쓰지 않는다 — 미등록 문자열까지 삼켜 "unknown 은 거부" 계약과 충돌한다.
CENSOR_REASONS_EXACT = (
    "user_discard", "melon_load_changed", "marker_lost", "marker_lost_skip",
    "low_frames_forward", "low_frames_reference", "apply_action_failed",
    "sensor_stall", "crash_unresolved", "other",
)
# FSM 이 만드는 동적 형태만 허용한다: `user_discard_<STATE>`, `user_abort_<STATE>`,
# `fall_<사유>`. suffix 가 비면 거부한다.
CENSOR_REASON_PREFIXES = ("user_discard_", "user_abort_", "fall_")
# 조건 결과로 **채택**하는 outcome. 이것만 스케줄 cell 을 소비한다.
ADOPTED_OUTCOMES = ("success", "d_lateral_limit", "marker_lost_drift")


def is_censor_reason(reason: str) -> bool:
    r = str(reason).strip()
    if r in CENSOR_REASONS_EXACT:
        return True
    return any(r.startswith(pref) and len(r) > len(pref)
               for pref in CENSOR_REASON_PREFIXES)


def strict_int(value, label: str) -> int:
    """정수만 받는다. **bool·float·소수 문자열을 거부**한다.

    `int(2.5)` 는 조용히 2 가 되고 `int(True)` 는 1 이 된다. 검증기가 그걸 통과시키면
    위조·손상된 값이 그대로 회계에 들어간다(Codex `20260901_133228`).
    반환은 값, 실패는 `ValueError`.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} 이 bool 이다: {value!r}")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        raise ValueError(f"{label} 이 float 이다: {value!r}")
    text = str(value).strip()
    if not text or (text.lstrip("+-").isdigit() is False):
        raise ValueError(f"{label} 이 정수 문자열이 아니다: {value!r}")
    return int(text)


def same_int(a, b) -> bool:
    """두 값이 **정수로서 정확히 같은가**. 변환 수용 없이 비교한다."""
    try:
        return strict_int(a, "a") == strict_int(b, "b")
    except ValueError:
        return False


def project_root() -> str:
    """저장소 root. 이 파일은 `<root>/payload_rl/payload_rl/exploratory_c.py` 다."""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def sequence_sha256(sequence: Sequence[str]) -> str:
    return hashlib.sha256(",".join(sequence).encode("utf-8")).hexdigest()


def verify_sequence(sequence: Sequence[str]) -> str:
    """동결 시퀀스와 **정확히** 같은지. 다르면 사유 문자열, 같으면 빈 문자열.

    부분집합·축약·순서 변경을 전부 거부한다 — `set(...) <= set(ARMS)` 로 보면
    `['A1']*30` 같은 스케줄이 통과한다(Codex `20260901_124401` F2).
    """
    seq = tuple(str(s).strip() for s in sequence)
    if len(seq) != N_CELLS:
        return f"cell 수가 {len(seq)} 다 (동결 {N_CELLS})"
    if seq != SEQUENCE:
        first = next((i for i, (a, b) in enumerate(zip(seq, SEQUENCE)) if a != b), None)
        return (f"동결 시퀀스와 다르다 (첫 불일치 index {first}: "
                f"{seq[first] if first is not None else '?'} != "
                f"{SEQUENCE[first] if first is not None else '?'})")
    got = sequence_sha256(seq)
    if got != SEQUENCE_SHA256:
        return f"시퀀스 sha256 불일치: {got} != {SEQUENCE_SHA256}"
    return ""


def is_frozen_schedule(sequence: Sequence[str]) -> bool:
    return verify_sequence(sequence) == ""


def cells(protocol=None) -> list[tuple[int, str]]:
    """동결 스케줄의 `(block, arm)` 목록. block 은 1-based."""
    pr = protocol or C_V3
    return [(i // pr.block_size + 1, arm) for i, arm in enumerate(pr.sequence)]


# ── 프로토콜 계약 객체 (A0 v2 §6-1: 별도 불변 계약 + protocol_id 단일 선택) ─────
# v3 는 위 모듈 상수가 정본이며 `C_V3` 가 그것을 그대로 묶는다. 다른 프로토콜(A0 등)은
# 별도 모듈이 `Protocol` 인스턴스를 정의한다. 런처·header·manifest·재생기·analyzer 는
# **하나의 protocol_id** 를 선택하고 모호성을 거부한다.
from dataclasses import dataclass  # noqa: E402
from types import MappingProxyType  # noqa: E402


@dataclass(frozen=True)
class Protocol:
    protocol_id: str
    arms: tuple
    fixed_delta: dict
    policy_arms: tuple
    seed: int
    n_blocks: int
    sequence: tuple
    sequence_sha256: str
    prereg_relpath: str
    prereg_sha256: str
    ckpt_relpath: str = CKPT_RELPATH
    ckpt_sha256: str = CKPT_SHA256
    ckpt_training_manifest_sha256: str = CKPT_TRAINING_MANIFEST_SHA256
    censor_limit: int = CELL_CENSOR_LIMIT
    adopted_outcomes: tuple = ADOPTED_OUTCOMES

    def __post_init__(self):
        # frozen dataclass 라도 안의 dict/list 는 바뀔 수 있다 — 등록 뒤 계약이 hash 정체를
        # 유지한 채 변하는 구멍(Codex `20260902_230148` F3). 값은 tuple, 매핑은 읽기 전용 proxy 로.
        object.__setattr__(self, "arms", tuple(str(a) for a in self.arms))
        object.__setattr__(self, "policy_arms", tuple(str(a) for a in self.policy_arms))
        object.__setattr__(self, "sequence", tuple(str(a) for a in self.sequence))
        object.__setattr__(self, "adopted_outcomes", tuple(self.adopted_outcomes))
        object.__setattr__(self, "fixed_delta", MappingProxyType(
            {str(k): tuple(float(x) for x in v) for k, v in dict(self.fixed_delta).items()}))
        if not self.protocol_id or not isinstance(self.protocol_id, str):
            raise ValueError("protocol_id 가 비었다")
        if set(self.fixed_delta) - set(self.arms):
            raise ValueError(f"fixed_delta 에 팔 목록 밖 키: {set(self.fixed_delta) - set(self.arms)}")
        if set(self.policy_arms) - set(self.arms):
            raise ValueError("policy_arms 가 팔 목록 밖이다")
        for arm in self.arms:
            if arm not in self.policy_arms and arm not in self.fixed_delta:
                raise ValueError(f"팔 {arm} 은 정책도 고정 delta 도 없다")

    @property
    def block_size(self) -> int:
        return len(self.arms)

    @property
    def n_cells(self) -> int:
        return self.n_blocks * self.block_size

    def verify_sequence(self, sequence: Sequence[str]) -> str:
        seq = tuple(str(s).strip() for s in sequence)
        if len(seq) != self.n_cells:
            return f"cell 수가 {len(seq)} 다 (동결 {self.n_cells})"
        if seq != tuple(self.sequence):
            first = next((i for i, (a, b) in enumerate(zip(seq, self.sequence)) if a != b), None)
            return (f"동결 시퀀스와 다르다 (첫 불일치 index {first}: "
                    f"{seq[first] if first is not None else '?'} != "
                    f"{self.sequence[first] if first is not None else '?'})")
        got = sequence_sha256(seq)
        if got != self.sequence_sha256:
            return f"시퀀스 sha256 불일치: {got} != {self.sequence_sha256}"
        return ""

    def verify_prereg(self, root: str | None = None) -> str:
        base = root or project_root()
        path = os.path.join(base, self.prereg_relpath)
        if not os.path.isfile(path):
            return f"사전등록 문서가 없다: {path}"
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        got = h.hexdigest()
        if got != self.prereg_sha256:
            return (f"사전등록 sha256 이 동결값과 다르다: {path}\n"
                    f"       기대 {self.prereg_sha256}\n       실제 {got}")
        return ""


C_V3 = Protocol(protocol_id="expc_c_v3", arms=ARMS, fixed_delta=dict(FIXED_DELTA),
                policy_arms=POLICY_ARMS, seed=SEED, n_blocks=N_BLOCKS, sequence=SEQUENCE,
                sequence_sha256=SEQUENCE_SHA256, prereg_relpath=PREREG_RELPATH,
                prereg_sha256=PREREG_SHA256)
_REGISTRY: dict = {C_V3.protocol_id: C_V3}


# 필수 프로토콜 모듈 — import 실패는 **삼키지 않는다**. 설치본에 모듈이 없으면 여기서 죽어야
# A0 스케줄이 legacy 정책 팔로 조용히 바뀌는 fail-open 을 막는다(Codex `20260902_230148` F2).
REQUIRED_PROTOCOL_MODULES = ("payload_rl.exploratory_a0",)


def _load_protocols() -> dict:
    """다른 프로토콜 모듈을 지연 import 해 등록한다 (순환 import 회피)."""
    import importlib
    for mod in REQUIRED_PROTOCOL_MODULES:
        importlib.import_module(mod)          # 실패 = ImportError 전파 (fail-closed)
    return _REGISTRY


def register_protocol(protocol: "Protocol") -> None:
    if protocol.protocol_id in _REGISTRY and _REGISTRY[protocol.protocol_id] is not protocol:
        raise ValueError(f"protocol_id 중복: {protocol.protocol_id}")
    _REGISTRY[protocol.protocol_id] = protocol


def protocol_ids() -> tuple:
    return tuple(sorted(_load_protocols()))


def get_protocol(protocol_id: str) -> "Protocol":
    reg = _load_protocols()
    if protocol_id not in reg:
        raise KeyError(f"알 수 없는 protocol_id: {protocol_id!r} (등록: {sorted(reg)})")
    return reg[protocol_id]


def protocol_for_schedule(sequence: Sequence[str]):
    """스케줄과 **정확히** 일치하는 프로토콜 하나. 없으면 None, 둘 이상이면 ValueError."""
    hits = [p for p in _load_protocols().values() if p.verify_sequence(sequence) == ""]
    if len(hits) > 1:
        raise ValueError("스케줄이 둘 이상의 프로토콜과 일치한다 — 계약 정의 오류")
    return hits[0] if hits else None


def verify_prereg(root: str | None = None) -> str:
    """사전등록 **실제 파일**을 해시해 동결값과 대조한다.

    상수만 들고 다니면 문서가 없어도·바뀌어도 도구가 그냥 성공한다. 빈 문자열이면 통과.
    """
    base = root or project_root()
    path = os.path.join(base, PREREG_RELPATH)
    if not os.path.isfile(path):
        return f"사전등록 문서가 없다: {path}"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != PREREG_SHA256:
        return (f"사전등록 sha256 이 동결값과 다르다: {path}\n"
                f"       기대 {PREREG_SHA256}\n       실제 {got}")
    return ""


# ── 단일 이벤트 권위 `expc_events.jsonl` ─────────────────────────────────────
# 설계: Codex `20260901_150813`(방향)·`153658`(run/segment·전역 seq·pre-append 재생)·
# `161252`(trial_open, phase, apply_ok/commanded 결속, 조기 complete 금지, hash 강제).
# 2-phase+open: trial_open(물리 trial 개시의 내구 증거) → action_pending(적용 **전**)
# → trial_final(정확히 1개) → session_end. runtime resume 과 분석기가 같은
# `replay_events()` 를 쓴다.
EVENT_SCHEMA = "expc_events_v1"
EVENT_KINDS = ("session_header", "trial_open", "action_pending",
               "trial_final", "session_end")
TRANSITIONS = ("stay", "advance_one", "abort_block", "end_incomplete")
# pending 없는 final 이 주장할 수 있는 위상 — 행동 적용 전 단계만.
# trial 시작 baseline set-param 실패는 정당한 pre-decide `apply_action_failed` 이므로
# reason 만으로는 위상을 가를 수 없다(Codex `161252`).
PRE_DECIDE_PHASES = ("trial_start", "standstill", "decide")
POST_ACTION_PHASE = "post_action"
END_INCOMPLETE_PREFIXES = ("fall_", "user_abort_")
# 내구 기록 실패로 세션을 끝낼 때의 **정확한** 사유 (Codex `162749` 1). `other` 로
# 뭉개고 계속 가지 않는다. 검열이 아니라 종결 사유이므로 v3 검열 목록과 무관하다 —
# "stats 실패는 세션을 멈춘다" 는 기존 보수적 결정의 이벤트 표현이다.
# FSM 이 실제로 durable 하게 만들 수 있는 사유만 둔다 — `integrity_event_append_failed`
# 는 불확실-append 설계에서 기록 자체가 모순이라 **제거**했다(Codex `173055` 3).
END_INCOMPLETE_INTEGRITY_EXACT = ("integrity_stats_write_failed",
                                  "integrity_state_write_failed")
# pending 없이는 물리적으로 나올 수 없는 **post-only** marker 사유 (Codex `162749` 3).
# 전진 관측이 있어야만 생긴다. 이중 위상 사유(apply_action_failed·sensor_stall·
# low_frames_reference·user_discard 등)는 과일반화하지 않고 그대로 둔다.
POST_ONLY_REASONS = ("low_frames_forward", "marker_lost", "marker_lost_skip")
# expected ↔ commanded 동결 허용오차 (T4 fail-closed 계약과 같은 의미의 수치 경계)
COMMANDED_ATOL = 1e-6


def _ev_err(i: int, msg: str) -> str:
    return f"event {i}: {msg}"


def _vec3(value, label: str):
    """3원소 유한 실수 리스트만 허용. None 은 호출자가 따로 다룬다."""
    if (not isinstance(value, (list, tuple)) or len(value) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)):
        raise ValueError(f"{label} 가 3원소 수 리스트가 아니다: {value!r}")
    import math as _math
    if any(not _math.isfinite(float(v)) for v in value):
        raise ValueError(f"{label} 에 비유한 값이 있다: {value!r}")
    return [float(v) for v in value]


def _hex64(value, label: str) -> str:
    s = str(value or "")
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"{label} 가 64자리 소문자 hex 가 아니다: {s[:20]!r}…")
    return s


def block_end(pos: int, n_cells: int = N_CELLS, block_size: int = BLOCK_SIZE) -> int:
    return min((pos // block_size) * block_size + block_size, n_cells)


def replay_events(records, *, manifest_sha256: str, protocol=None,
                  n_cells: int | None = None,
                  censor_limit: int | None = None,
                  block_size: int | None = None):
    """이벤트 흐름을 pos 0 부터 재생·검증한다. → `(state, error)`.

    error 가 비어 있지 않으면 state 는 **신뢰하지 말 것** (fail-closed).
    hash 검증은 선택이 아니다: prereg/sequence 는 이 모듈이 pin 하고,
    `manifest_sha256` 는 호출자가 반드시 준다(Codex `161252`).

    레코드 순서(한 trial): `trial_open` → (`action_pending`)? → `trial_final`.
    `trial_open` 이 물리 trial 개시(uid 소비)의 내구 증거다 — 이것 없이는 open 직후
    죽은 프로세스가 journal 을 깨끗해 보이게 만들어 같은 cell 을 조용히 재시도한다.
    `trial_final.stats_written` 은 F5 가 실제 stats 행을 대조하기 전까지 **주장**이다.
    """
    try:
        manifest_sha256 = _hex64(manifest_sha256, "manifest_sha256")
    except ValueError as e:
        return {}, f"호출자 오류: {e}"
    pr = protocol or C_V3
    n_cells = pr.n_cells if n_cells is None else n_cells
    censor_limit = pr.censor_limit if censor_limit is None else censor_limit
    block_size = pr.block_size if block_size is None else block_size
    st = {"pos": 0, "streak": 0, "last_uid": 0, "event_seq": 0, "ended": False,
          "incomplete": False, "run_id": None, "segment_id": None, "segment_seq": 0,
          "open_trial": None, "open_pending": None, "awaiting_end": False}
    seen_segments = set()

    for i, rec in enumerate(records, 1):
        if not isinstance(rec, dict):
            return st, _ev_err(i, "object 가 아니다")
        for key in ("schema", "kind", "run_id", "segment_id", "event_seq",
                    "segment_seq", "ts"):
            if key not in rec:
                return st, _ev_err(i, f"{key} 가 없다")
        if str(rec["schema"]) != EVENT_SCHEMA:
            return st, _ev_err(i, f"schema 가 다르다: {rec['schema']!r}")
        kind = str(rec["kind"])
        if kind not in EVENT_KINDS:
            return st, _ev_err(i, f"알 수 없는 kind: {kind!r}")
        try:
            eseq = strict_int(rec["event_seq"], "event_seq")
            sseq = strict_int(rec["segment_seq"], "segment_seq")
        except ValueError as e:
            return st, _ev_err(i, str(e))
        if eseq != st["event_seq"] + 1:
            return st, _ev_err(i, f"event_seq 가 전역 단조가 아니다: "
                                  f"{eseq} (기대 {st['event_seq'] + 1})")
        if st["ended"]:
            return st, _ev_err(i, "session_end 뒤에 레코드가 있다")
        if st["awaiting_end"] and kind != "session_end":
            return st, _ev_err(i, "end_incomplete 뒤에는 session_end 만 올 수 있다")
        run_id = str(rec["run_id"])
        if not run_id:
            return st, _ev_err(i, "run_id 가 비었다")
        if st["run_id"] is None:
            if kind != "session_header":
                return st, _ev_err(i, "첫 레코드가 session_header 가 아니다")
            st["run_id"] = run_id
        elif run_id != st["run_id"]:
            return st, _ev_err(i, f"run_id 가 갈라졌다: {run_id!r} vs {st['run_id']!r}")

        if kind == "session_header":
            if st["open_trial"] is not None:
                return st, _ev_err(i, "open trial 위에 header 를 얹었다 — 미해결 trial "
                                      "은 명시적 처분이 필요하다")
            seg = str(rec["segment_id"])
            if not seg or seg in seen_segments:
                return st, _ev_err(i, f"segment_id 재사용/공백: {seg!r}")
            resumes = rec.get("resumes_segment_id")
            if st["segment_id"] is None:
                if resumes is not None:
                    return st, _ev_err(i, "첫 header 의 resumes_segment_id 는 null "
                                          "이어야 한다")
            elif str(resumes) != st["segment_id"]:
                return st, _ev_err(i, f"segment 체인이 끊겼다: resumes={resumes!r} "
                                      f"(직전 {st['segment_id']!r})")
            if sseq != 1:
                return st, _ev_err(i, f"header 의 segment_seq 는 1 이어야 한다: {sseq}")
            # protocol_id: v3(legacy) header 는 없을 수 있다 — 그 외 프로토콜은 필수·일치
            hid = rec.get("protocol_id")
            if hid is None:
                if pr.protocol_id != C_V3.protocol_id:
                    return st, _ev_err(i, f"header 에 protocol_id 가 없다 (기대 {pr.protocol_id})")
            elif str(hid) != pr.protocol_id:
                return st, _ev_err(i, f"header protocol_id {hid!r} ≠ {pr.protocol_id!r}")
            try:
                if _hex64(rec.get("prereg_sha256"), "prereg_sha256") != pr.prereg_sha256:
                    return st, _ev_err(i, "prereg_sha256 이 동결값과 다르다")
                if (_hex64(rec.get("sequence_sha256"), "sequence_sha256")
                        != pr.sequence_sha256):
                    return st, _ev_err(i, "sequence_sha256 이 동결값과 다르다")
                if (_hex64(rec.get("contract_manifest_sha256"),
                           "contract_manifest_sha256") != manifest_sha256):
                    return st, _ev_err(i, "contract_manifest_sha256 이 호출자 pin 과 "
                                          "다르다")
                if (_hex64(rec.get("eval_ckpt_sha256"), "eval_ckpt_sha256")
                        != pr.ckpt_sha256):
                    # 노드가 실제로 로드한 checkpoint 의 sha — 동결값과 다르면 이 실행의
                    # A1 은 사전등록된 정책이 아니다.
                    return st, _ev_err(i, "eval_ckpt_sha256 이 동결 checkpoint 와 다르다")
            except ValueError as e:
                return st, _ev_err(i, str(e))
            seen_segments.add(seg)
            st["segment_id"] = seg
            st["segment_seq"] = 1
            st["event_seq"] = eseq
            continue

        if st["segment_id"] is None or str(rec["segment_id"]) != st["segment_id"]:
            return st, _ev_err(i, "레코드가 현재 segment 에 속하지 않는다")
        if sseq != st["segment_seq"] + 1:
            return st, _ev_err(i, f"segment_seq 단조 위반: {sseq} "
                                  f"(기대 {st['segment_seq'] + 1})")
        st["segment_seq"] = sseq
        st["event_seq"] = eseq

        if kind == "session_end":
            if st["open_trial"] is not None:
                return st, _ev_err(i, "open trial 인 채 session_end")
            if not isinstance(rec.get("incomplete"), bool):
                return st, _ev_err(i, "incomplete 가 bool 이 아니다")
            try:
                final_pos = strict_int(rec.get("final_pos"), "final_pos")
            except ValueError as e:
                return st, _ev_err(i, str(e))
            if final_pos != st["pos"]:
                return st, _ev_err(i, f"final_pos {final_pos} ≠ 재생 위치 {st['pos']}")
            if st["awaiting_end"] and not rec["incomplete"]:
                return st, _ev_err(i, "end_incomplete 뒤의 session_end 가 complete 를 "
                                      "주장한다")
            if not rec["incomplete"] and st["pos"] != n_cells:
                # 스케줄을 다 소비하지 않은 complete = 조기 완료 위조 (Codex 주입 1)
                return st, _ev_err(i, f"complete 인데 pos {st['pos']} ≠ {n_cells}")
            if rec["incomplete"] and not str(rec.get("verdict", "")).strip():
                return st, _ev_err(i, "incomplete 종결에 verdict 가 없다")
            st["ended"] = True
            st["incomplete"] = bool(rec["incomplete"])
            st["awaiting_end"] = False
            continue

        # trial_open / action_pending / trial_final 공통 identity
        try:
            pos = strict_int(rec.get("sched_pos"), "sched_pos")
            uid = strict_int(rec.get("trial_uid"), "trial_uid")
            blk = strict_int(rec.get("block"), "block")
            strict_int(rec.get("trial_idx"), "trial_idx")
        except ValueError as e:
            return st, _ev_err(i, str(e))
        if not (0 <= pos < n_cells):
            return st, _ev_err(i, f"sched_pos 범위 밖: {pos}")
        if pos != st["pos"]:
            return st, _ev_err(i, f"sched_pos {pos} ≠ 재생 위치 {st['pos']}")
        if blk != pos // block_size + 1:
            return st, _ev_err(i, f"block {blk} ≠ {pos // block_size + 1}")
        arm = str(rec.get("arm", ""))
        cond = str(rec.get("condition", ""))
        if arm != pr.sequence[pos] or cond != arm:
            return st, _ev_err(i, f"arm/condition 이 동결표와 다르다: arm={arm!r} "
                                  f"cond={cond!r} 기대 {pr.sequence[pos]!r}")

        if kind == "trial_open":
            if st["open_trial"] is not None:
                return st, _ev_err(i, "open trial 이 있는데 또 trial_open 이 왔다")
            if uid <= st["last_uid"]:
                return st, _ev_err(i, f"trial_uid 가 단조가 아니다: {uid} "
                                      f"(직전 {st['last_uid']}) — 한 물리 trial = 한 uid")
            st["open_trial"] = {"uid": uid, "pos": pos}
            st["open_pending"] = None
            st["last_uid"] = uid
            continue

        if st["open_trial"] is None:
            return st, _ev_err(i, f"trial_open 없이 {kind} 가 왔다")
        if uid != st["open_trial"]["uid"]:
            return st, _ev_err(i, f"{kind} 가 open trial 과 결속되지 않는다: "
                                  f"uid {uid} vs {st['open_trial']['uid']}")

        if kind == "action_pending":
            if st["open_pending"] is not None:
                return st, _ev_err(i, "pending 이 열려 있는데 또 pending 이 왔다")
            try:
                for lab in ("raw", "target"):
                    _vec3(rec.get(lab), lab)
                expected = _vec3(rec.get("expected"), "expected")
            except ValueError as e:
                return st, _ev_err(i, str(e))
            st["open_pending"] = {"uid": uid, "pos": pos, "expected": expected}
            continue

        # kind == "trial_final"
        transition = str(rec.get("transition", ""))
        if transition not in TRANSITIONS:
            return st, _ev_err(i, f"알 수 없는 transition: {transition!r}")
        adopted = rec.get("adopted")
        if not isinstance(adopted, bool):
            return st, _ev_err(i, "adopted 가 bool 이 아니다")
        if not isinstance(rec.get("stats_written"), bool):
            return st, _ev_err(i, "stats_written 이 bool 이 아니다 (F5 전까지도 주장은 "
                                  "bool 로 남긴다)")
        reason = str(rec.get("reason_or_outcome", ""))
        phase = str(rec.get("phase", ""))
        commanded = rec.get("commanded")
        apply_ok = rec.get("apply_ok")
        pending = st["open_pending"]
        if pending is not None:
            # 행동이 적용됐(을 수 있)다 — post_action 위상과 apply 결과 결속이 필수다.
            # 채택뿐 아니라 **모든** post-pending final 이 행동 provenance 를 보존한다
            # (Codex `162749` 2 — 검열이 commanded 를 버리는 구멍).
            if phase != POST_ACTION_PHASE:
                return st, _ev_err(i, f"pending 뒤 final 의 phase 는 "
                                      f"{POST_ACTION_PHASE!r} 여야 한다: {phase!r}")
            if not isinstance(apply_ok, bool):
                return st, _ev_err(i, "pending 뒤 final 에 boolean apply_ok 가 없다")
            if commanded is not None:
                try:
                    commanded = _vec3(commanded, "commanded")
                except ValueError as e:
                    return st, _ev_err(i, str(e))
            if apply_ok is False:
                # 적용 실패는 그 이름으로만 보고한다 — 물리/센서 outcome 으로 위장 금지
                if adopted or reason != "apply_action_failed":
                    return st, _ev_err(i, f"apply_ok=False 는 비채택 "
                                          f"apply_action_failed 여야 한다: {reason!r}")
            else:
                if commanded is None:
                    return st, _ev_err(i, "apply_ok=True 인데 commanded 가 없다 — "
                                          "post-action final 은 행동 provenance 를 "
                                          "보존해야 한다")
                mismatch = any(abs(c - e) > COMMANDED_ATOL
                               for c, e in zip(commanded, pending["expected"]))
                if mismatch and (adopted or reason != "apply_action_failed"):
                    return st, _ev_err(i, f"commanded 가 expected 와 다른데 "
                                          f"apply_action_failed 가 아니다 (허용 "
                                          f"{COMMANDED_ATOL}): {commanded} vs "
                                          f"{pending['expected']} reason={reason!r}")
            if adopted and apply_ok is not True:
                return st, _ev_err(i, "채택 outcome 인데 apply_ok 가 True 가 아니다")
        else:
            # pre-decide — 행동이 적용된 적 없다. 위상으로 이를 **주장**하게 하고
            # 검증한다 (reason 만으로는 못 가른다 — trial 시작 set-param 실패도
            # apply_action_failed 다).
            if adopted:
                return st, _ev_err(i, "pending 없는 final 이 채택을 주장한다")
            if phase not in PRE_DECIDE_PHASES:
                return st, _ev_err(i, f"pending 없는 final 의 phase 는 "
                                      f"{PRE_DECIDE_PHASES} 중 하나여야 한다: {phase!r}")
            if commanded is not None:
                return st, _ev_err(i, "pending 없는 final 에 commanded 가 있다")
            if apply_ok is not None:
                return st, _ev_err(i, "pending 없는 final 에 apply_ok 가 있다")
            if reason in POST_ONLY_REASONS:
                return st, _ev_err(i, f"post-only 사유 {reason!r} 가 pre-decide 위상을 "
                                      "주장한다 — 전진 관측 없이 나올 수 없는 사유다")
        try:
            next_pos = strict_int(rec.get("next_pos"), "next_pos")
            streak_after = strict_int(rec.get("censor_streak_after"),
                                      "censor_streak_after")
        except ValueError as e:
            return st, _ev_err(i, str(e))

        if (transition in ("advance_one", "stay", "abort_block")
                and rec["stats_written"] is not True):
            # 회계를 전이시키는 final 은 측정 증거(stats 행) 없이는 오지 못한다
            # (Codex `162749` 1). stats 실패는 integrity 사유의 end_incomplete 로만.
            return st, _ev_err(i, f"stats_written=False 인데 회계 전이 {transition} "
                                  "를 주장한다")

        if adopted:
            if reason not in pr.adopted_outcomes:
                return st, _ev_err(i, f"채택 outcome 이 아니다: {reason!r}")
            if transition != "advance_one" or next_pos != pos + 1:
                return st, _ev_err(i, f"채택은 advance_one(pos+1) 이어야 한다: "
                                      f"{transition} next={next_pos}")
            if streak_after != 0:
                return st, _ev_err(i, f"채택 후 streak 는 0 이어야 한다: {streak_after}")
            st["pos"] = next_pos
            st["streak"] = 0
        elif transition == "end_incomplete":
            if (not any(reason.startswith(p) for p in END_INCOMPLETE_PREFIXES)
                    and reason not in END_INCOMPLETE_INTEGRITY_EXACT):
                return st, _ev_err(i, f"end_incomplete 사유가 아니다: {reason!r}")
            if next_pos != pos:
                return st, _ev_err(i, f"end_incomplete 는 위치를 바꾸지 않는다: "
                                      f"{next_pos}")
            if streak_after != st["streak"]:
                # 종결이 streak 를 지우면 재개 금지 결정과 별개로 회계가 사라진다
                return st, _ev_err(i, f"end_incomplete 의 censor_streak_after "
                                      f"{streak_after} ≠ 재생 {st['streak']}")
            st["awaiting_end"] = True
        else:
            if not is_censor_reason(reason):
                return st, _ev_err(i, f"검열 사유가 아니다: {reason!r}")
            new_streak = st["streak"] + 1
            if streak_after != new_streak:
                return st, _ev_err(i, f"censor_streak_after {streak_after} ≠ 재생 "
                                      f"{new_streak}")
            if new_streak < censor_limit:
                if transition != "stay" or next_pos != pos:
                    return st, _ev_err(i, f"한도 미만 검열은 stay 여야 한다: "
                                          f"{transition} next={next_pos}")
                st["streak"] = new_streak
            elif new_streak == censor_limit:
                want = block_end(pos, n_cells, block_size)
                if transition != "abort_block" or next_pos != want:
                    return st, _ev_err(i, f"한도 도달 검열은 abort_block(블록 끝 {want}) "
                                          f"이어야 한다: {transition} next={next_pos}")
                st["pos"] = want
                st["streak"] = 0
            else:
                return st, _ev_err(i, f"검열이 한도를 넘었다: {new_streak}")
        st["open_trial"] = None
        st["open_pending"] = None

    if st["open_trial"] is not None:
        which = ("적용됐을 수 있는 행동" if st["open_pending"] is not None
                 else "final 없는 물리 trial")
        return st, (f"EOF 에 open trial 이 남았다 (uid {st['open_trial']['uid']}, "
                    f"{which}) — 자동 재시행 금지, 명시적 처분 필요")
    if st["awaiting_end"]:
        return st, ("end_incomplete 뒤 session_end 가 없다 (crash window) — "
                    "명시적 처분 필요")
    return st, ""
