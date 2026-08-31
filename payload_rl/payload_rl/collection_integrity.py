"""R120 수집 자료 정합성 — 순수 로직 (T10·T11·T12).

사전등록 `results/payload_rl/docs/phase1_r120_prereg_20260825.md` §7.
Codex 권고(`20260825_150400`)에 따라 순수 로직만 두고, 재검토(`20260825_153327`)의 개정 4건을
반영했다 — ①시행별 durable 직렬화 ②행동 벡터 fail-closed 검증 ③RNG resume 등가성
④"명령값 vs 관측값" 용어 정정.

**이 모듈은 아직 수집 FSM 에서 호출되지 않는다 → 계약을 강제하지 않는다.**
`stationary_fsm.py`(미커밋 686 insert)·`sac_calibrator.py`(239 insert)에 사용자 변경이 있고
배선 대상 구간(`_do_decide` 1038·1040-1041, `discard_current_trial` 215·249·262)이 그 hunk 와
**직접 겹친다** — 안전한 hunk 분리를 증명할 수 없으므로 배선 patch 는 적용하지 않고
`scripts/patches/T10_T12_fsm_wiring.md` 에 제안만 둔다.

용어 (Codex 정정)
  requested  : 정책·표집이 낸 값.
  commanded  : `_apply_action()` 뒤 노드 자신의 파라미터 상태에서 읽은 **post-clip 명령 델타**.
               **물리 실행의 독립 관측이 아니다** — readback 증거가 아니므로 "실행값" 이라
               부르지 않는다. 실제 실행 확인은 `apply_ok`(서비스 성공)와 별개의 계측이 필요하다.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

AXES = ("dx", "dy", "dmass")
ACTION_DIM = len(AXES)

# 명령값과 요청값이 같아야 한다. float32 파라미터 서비스 왕복만 허용한다.
DEFAULT_APPLY_TOL = 1e-6

OUTCOME_RETAINED = "retained"
# ── 2단계 기록 (Codex `20260825_182521` F1) ───────────────────────────────────
# 행동을 **물리적으로 적용하기 전에** `pending` 행을 fsync 로 남기고, 종료 시 `final` 행으로
# 결말을 확정한다. 그래야 "적용 후 · 기록 전" 크래시에서도 그 draw 가 시도됐음이 남는다.
# pending 만 있고 final 이 없는 draw 는 재기동 때 `crash_unresolved` 로 닫고 **재사용하지 않는다**.
PHASE_PENDING = "pending"
PHASE_FINAL = "final"
# 검열 사유는 **닫힌 집합**이다. 배선 시 FSM 의 모든 비-보존 종료 경로를 이 집합에 사상해야
# 하고, `other` 가 일상 경로를 조용히 흡수해서는 안 된다(Codex `20260825_153327`).
CENSOR_REASONS = (
    "user_discard",
    "low_frames_forward",
    "low_frames_reference",
    "marker_lost",
    "apply_action_failed",
    "melon_load_changed",
    "emergency_abort",
    "sensor_stall",
    # pending 만 남고 결말을 모른다 (프로세스 사망). draw 는 이미 소비된 것으로 본다.
    "crash_unresolved",
    "other",
)


# ──────────────────────────────────────────────────────────────────────────────
# T10 — 요청값 vs 명령값
# ──────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class AxisMismatch:
    axis: str
    requested: float
    commanded: float

    @property
    def delta(self) -> float:
        return float(self.commanded - self.requested)

    def to_dict(self) -> dict:
        return {"axis": self.axis, "requested": self.requested,
                "commanded": self.commanded, "delta": self.delta}


def validate_action(v: Sequence[float], name: str) -> Tuple[float, ...]:
    """3축·유한값을 강제한다 (fail-closed). 실패하면 예외 — 조용히 통과시키지 않는다."""
    arr = np.asarray(v, dtype=float).reshape(-1)
    if arr.shape[0] != ACTION_DIM:
        raise ValueError(f"{name} 는 {ACTION_DIM}축이어야 한다: {arr.shape[0]}축")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 에 비유한 값이 있다: {arr.tolist()}")
    return tuple(float(x) for x in arr)


def check_commanded_action(requested: Sequence[float], commanded: Sequence[float],
                           tol: float = DEFAULT_APPLY_TOL) -> List[AxisMismatch]:
    """요청값과 **post-clip 명령값**을 축별로 대조한다 (T10).

    R120 계약(`ss_reset_offset_each_trial=true`, 시작 `(0,0,8)`, 현행 절대 한계)에서는 clip 이
    걸릴 수 없다. 따라서 **비어 있지 않은 반환은 계약 위반**이며 호출부는 trial 을 실패시켜야
    한다 — 사후에 실행값을 재구성해서는 안 된다.
    """
    req = validate_action(requested, "requested")
    cmd = validate_action(commanded, "commanded")
    return [AxisMismatch(ax, req[i], cmd[i])
            for i, ax in enumerate(AXES) if abs(cmd[i] - req[i]) > tol]


# ──────────────────────────────────────────────────────────────────────────────
# T11 — 시행별 검열 원장 (durable)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Attempt:
    phase: str
    draw_index: int
    trial_idx: int
    trial_uid: Optional[int]
    condition: Optional[str]
    requested: Tuple[float, ...]
    commanded: Optional[Tuple[float, ...]]
    apply_ok: Optional[bool]
    outcome: str
    note: str = ""
    mismatch: Tuple[AxisMismatch, ...] = ()

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "draw_index": self.draw_index,
            "trial_idx": self.trial_idx,
            # `trial_uid` 는 stats/marker_frames/step_transitions 세 로그의 조인 키다.
            # 이것이 없으면 T6 이 원장·stats·buffer 를 1:1 로 묶을 수 없다
            # (Codex `20260825_202325` 조건 2).
            "trial_uid": self.trial_uid,
            "condition": self.condition,
            "requested": list(self.requested),
            "commanded": None if self.commanded is None else list(self.commanded),
            "apply_ok": self.apply_ok,
            "outcome": self.outcome,
            "note": self.note,
            "mismatch": [m.to_dict() for m in self.mismatch],
        }


class CensorLedger:
    """시도한 **모든** 행동을 시행 단위로 기록한다 (T11).

    보존된 transition 만 세면 "명령된 균등" 이 보존 표본까지 이어지는지 확인할 수 없다.
    집계만으로도 부족하다 — 어느 draw 가 어떤 사유로 빠졌는지 남아야 사후 검증이 가능하다.
    `jsonl_path` 를 주면 **record 시점마다 append·flush** 해서 프로세스가 죽어도 남는다.
    """

    def __init__(self, jsonl_path: Optional[str] = None, resume: bool = False) -> None:
        self.attempts: List[Attempt] = []      # phase=final 만 담는다
        self.pending: Dict[int, Attempt] = {}  # draw_index → 미확정 pending
        self.jsonl_path = jsonl_path
        self.resumed_rows = 0
        self.truncated_tail = False
        self.repaired_fragments: List[str] = []
        if resume:
            if not jsonl_path:
                raise ValueError("resume 하려면 jsonl_path 가 필요하다")
            self._rehydrate()

    # ── resume ──
    @classmethod
    def resume_from(cls, jsonl_path: str) -> "CensorLedger":
        """기존 JSONL 을 읽어 상태를 되살린다 (Codex `20260825_160114` 결함 2).

        표만 resume 등가여도 원장이 resume 등가가 아니면 집계·검열 보고가 거짓이 된다.
        """
        return cls(jsonl_path=jsonl_path, resume=True)

    def _rehydrate(self) -> None:
        # 읽기 전에 손상 꼬리를 잘라 파일 자체를 정상화한다 — 그래야 이후 append 가 안전하다.
        self._repair_tail(self.jsonl_path)                        # type: ignore[arg-type]
        rows, tail_bad = self._read_tolerant(self.jsonl_path)     # type: ignore[arg-type]
        self.truncated_tail = self.truncated_tail or tail_bad
        for d in rows:
            mism = tuple(AxisMismatch(m["axis"], m["requested"], m["commanded"])
                         for m in d.get("mismatch", []))
            phase = d.get("phase", PHASE_FINAL)        # 구 파일은 final 로 본다
            uid = d.get("trial_uid")
            a = Attempt(
                phase, int(d["draw_index"]), int(d["trial_idx"]),
                None if uid is None else int(uid), d.get("condition"),
                tuple(float(v) for v in d["requested"]),
                None if d.get("commanded") is None else tuple(float(v) for v in d["commanded"]),
                d.get("apply_ok"), d["outcome"], d.get("note", ""), mism)
            if phase == PHASE_PENDING:
                self.pending[a.draw_index] = a
            else:
                self.attempts.append(a)
                self.pending.pop(a.draw_index, None)   # final 이 오면 해제
        self.resumed_rows = len(self.attempts) + len(self.pending)
        self._assert_index_order()

    @staticmethod
    def _read_tolerant(path: str) -> Tuple[List[dict], bool]:
        """마지막 줄이 잘려도(프로세스 사망) 앞부분을 살린다. 잘림 여부를 함께 돌려준다."""
        if not os.path.exists(path):
            return [], False
        rows: List[dict] = []
        truncated = False
        with open(path, encoding="utf-8") as f:
            lines = f.readlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:
                    truncated = True      # 마지막 줄 잘림은 복구 가능한 사고로 본다
                else:
                    raise ValueError(f"{path}:{i + 1} JSONL 손상 (마지막 줄이 아니다)")
        return rows, truncated

    def _assert_index_order(self) -> None:
        idx = [a.draw_index for a in self.attempts]
        if len(set(idx)) != len(idx):
            dup = sorted({i for i in idx if idx.count(i) > 1})
            raise ValueError(f"draw_index 가 중복됐다: {dup}")
        if idx != sorted(idx):
            raise ValueError(f"draw_index 가 오름차순이 아니다: {idx}")

    def missing_draw_indices(self) -> List[int]:
        """기록되지 않은 draw — 시도가 유실됐다는 신호다 (자동 보정하지 않는다)."""
        idx = [a.draw_index for a in self.attempts]
        if not idx:
            return []
        return [i for i in range(min(idx), max(idx) + 1) if i not in set(idx)]

    # ── 기록 ──
    def record_pending(self, draw_index: int, trial_idx: int,
                       condition: Optional[str], requested: Sequence[float],
                       trial_uid: Optional[int] = None) -> Attempt:
        """행동을 **적용하기 전에** 시도 의사를 durable 하게 남긴다 (F1).

        이 행이 있고 final 이 없으면 "적용됐을 수도 있는데 결말을 모르는 draw" 다.
        재기동은 그 draw 를 `crash_unresolved` 로 닫고 **다시 쓰지 않는다**.
        """
        req = validate_action(requested, "requested")
        if isinstance(draw_index, bool) or not isinstance(draw_index, (int, np.integer)) \
                or int(draw_index) < 0:
            raise ValueError(f"draw_index 는 0 이상 정수여야 한다: {draw_index!r}")
        if self.pending:
            raise ValueError(
                f"미확정 pending 이 이미 있다: draw {sorted(self.pending)} — "
                "이전 시도의 결말을 먼저 확정해야 한다")
        want = self.next_draw()
        if int(draw_index) != want:
            # 마지막 final 보다 크기만 하면 통과시키면 **gap pending** 이 생긴다
            # (Codex `20260825_184317` F4). 다음 기대값과 정확히 같아야 한다.
            raise ValueError(
                f"pending draw_index 가 다음 기대값과 다르다: {draw_index} != {want}")
        a = Attempt(PHASE_PENDING, int(draw_index), int(trial_idx),
                    None if trial_uid is None else int(trial_uid), condition, req,
                    None, None, PHASE_PENDING, "", ())
        self.pending[int(draw_index)] = a
        if self.jsonl_path:
            self._append(a)
        return a

    def unresolved_pending(self) -> List[Attempt]:
        """final 이 없는 pending 들 (프로세스 사망 흔적). draw 순."""
        return [self.pending[k] for k in sorted(self.pending)]

    def next_draw(self) -> int:
        """다음에 소비해야 하는 draw. final·pending 을 모두 본다."""
        idx = [a.draw_index for a in self.attempts] + list(self.pending)
        return (max(idx) + 1) if idx else 0

    def strict_prefix_check(self, include_pending: bool = False) -> str:
        """원장 final 이 **정확히 `0..n-1`** 인지. 문제면 사유 문자열, 정상이면 빈 문자열.

        `missing_draw_indices()` 는 `min(idx)` 부터 보므로 **0번 prefix 유실을 못 잡는다**
        (Codex `20260825_182521` F2). R120 원장은 0부터 빈틈없이 이어져야 한다.
        """
        idx = sorted([a.draw_index for a in self.attempts]
                     + (list(self.pending) if include_pending else []))
        what = "원장(pending 포함)" if include_pending else "원장"
        if not idx:
            return ""
        if len(set(idx)) != len(idx):
            dup = sorted({i for i in idx if idx.count(i) > 1})
            return f"{what} draw 가 중복이다: {dup[:8]}"
        if idx[0] != 0:
            return f"{what}이 draw 0 에서 시작하지 않는다 (첫 index {idx[0]}) — prefix 유실"
        if idx != list(range(len(idx))):
            missing = [i for i in range(max(idx) + 1) if i not in set(idx)]
            return f"{what} draw 가 0..{max(idx)} 로 연속이 아니다 (빠짐 {missing[:8]})"
        return ""

    def verify_against_schedule(self, schedule, tol: Optional[float] = None) -> str:
        """기록된 requested 가 불변 표의 해당 draw 와 같은지 (표 교체·오배치 탐지).

        실제 행동 경로는 표의 float64 값을 ``np.float32`` 로 바꾼 뒤 원장에 기록한다.
        따라서 기본 검사는 임의 오차 허용치 대신 표 원본 또는 그 **정확한 float32 실행 표현**
        중 하나와 일치하는지만 본다. 명시적으로 ``tol`` 을 준 레거시 호출만 절대 오차 비교를
        사용한다.
        """
        for a in list(self.attempts) + self.unresolved_pending():
            try:
                want = schedule.draw(a.draw_index)
            except Exception as e:
                return f"draw {a.draw_index} 를 표에서 못 얻었다: {e}"
            got = np.asarray(a.requested, dtype=np.float64)
            want_source = np.asarray(want, dtype=np.float64)
            want_executed = want_source.astype(np.float32).astype(np.float64)
            if tol is None:
                matched = (np.array_equal(got, want_source)
                           or np.array_equal(got, want_executed))
            else:
                matched = bool(np.all(np.abs(got - want_source) <= tol))
            if not matched:
                return (f"draw {a.draw_index} 의 기록 행동이 표와 다르다: "
                        f"{got.tolist()} vs source={want_source.tolist()} "
                        f"/ float32={want_executed.tolist()}")
        return ""

    def record(self, draw_index: int, trial_idx: int, condition: Optional[str],
               requested: Sequence[float], outcome: str,
               commanded: Optional[Sequence[float]] = None,
               apply_ok: Optional[bool] = None, note: str = "",
               trial_uid: Optional[int] = None) -> Attempt:
        if outcome != OUTCOME_RETAINED and outcome not in CENSOR_REASONS:
            raise ValueError(
                f"미등록 검열 사유: '{outcome}'. 닫힌 집합에 추가하고 사전등록을 갱신할 것 "
                f"(허용: {OUTCOME_RETAINED}, {', '.join(CENSOR_REASONS)})")
        if outcome == "other" and not note:
            raise ValueError("outcome='other' 는 note 가 필수다 — 집계가 무의미해진다")
        if isinstance(draw_index, bool) or not isinstance(draw_index, (int, np.integer)) \
                or int(draw_index) < 0:
            raise ValueError(f"draw_index 는 0 이상 정수여야 한다: {draw_index!r}")
        if self.attempts and int(draw_index) <= self.attempts[-1].draw_index:
            raise ValueError(
                f"draw_index 가 뒤로 갔다: {draw_index} <= {self.attempts[-1].draw_index} "
                "(중복·역순은 표집 순서를 깨뜨린다)")
        req = validate_action(requested, "requested")
        pending = self.pending.get(int(draw_index))
        if pending is not None:
            if (pending.trial_idx != int(trial_idx)
                    or pending.trial_uid != (None if trial_uid is None
                                             else int(trial_uid))
                    or pending.condition != condition):
                raise ValueError(
                    "final 메타데이터가 pending 과 다르다: "
                    f"draw={draw_index} pending=(trial {pending.trial_idx}, "
                    f"uid {pending.trial_uid}, condition {pending.condition!r}) "
                    f"final=(trial {trial_idx}, uid {trial_uid}, condition {condition!r})")
            if not np.allclose(np.asarray(pending.requested), np.asarray(req),
                               rtol=0.0, atol=1e-12):
                raise ValueError(
                    f"final requested 가 pending 과 다르다: draw={draw_index} "
                    f"{list(req)} != {list(pending.requested)}")
        cmd = None if commanded is None else validate_action(commanded, "commanded")
        mism: Tuple[AxisMismatch, ...] = ()
        if cmd is not None:
            mism = tuple(check_commanded_action(req, cmd))
        if outcome == OUTCOME_RETAINED:
            # 보존은 가장 강한 주장이다 — 근거 없이 통과시키지 않는다.
            if cmd is None:
                raise ValueError("retained 인데 commanded 가 없다 — 무엇이 실행됐는지 알 수 없다")
            if apply_ok is not True:
                raise ValueError(f"retained 인데 apply_ok 가 True 가 아니다: {apply_ok!r}")
            if mism:
                raise ValueError(
                    "retained 인데 요청값과 명령값이 다르다 — R120 에서 clip 은 계약 위반이다: "
                    + ", ".join(f"{m.axis} {m.requested}→{m.commanded}" for m in mism))
        a = Attempt(PHASE_FINAL, int(draw_index), int(trial_idx),
                    None if trial_uid is None else int(trial_uid), condition, req, cmd,
                    None if apply_ok is None else bool(apply_ok), outcome, note, mism)
        self.attempts.append(a)
        self.pending.pop(int(draw_index), None)
        if self.jsonl_path:
            self._append(a)
        return a

    def _append(self, a: Attempt) -> None:
        path = self.jsonl_path                                  # type: ignore[assignment]
        d = os.path.dirname(os.path.abspath(path))
        if d:
            os.makedirs(d, exist_ok=True)
        # 손상된 꼬리를 **물리적으로 잘라낸 뒤** 이어 쓴다 (Codex `20260825_163429`).
        # 이전 판은 잘린 줄을 남겨둔 채 append 해서 그 줄에 다음 JSON 이 이어 붙었고,
        # 그 뒤 resume 이 합쳐진 줄을 버려 **기록된 시행이 영구히 사라졌다**(실측 재현).
        self._repair_tail(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(a.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _repair_tail(self, path: str) -> bool:
        """마지막 줄이 깨졌으면 잘라내고 조각을 별 파일로 보존한다. 조용히 버리지 않는다.

        Returns: 수리했으면 True.
        """
        if not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            raw = f.read()
        if not raw:
            return False
        # 개행으로 끝나면 완결된 줄만 있는 것이다 (append 안전).
        if raw.endswith(b"\n"):
            return False
        head, sep, tail = raw.rpartition(b"\n")
        try:
            json.loads(tail.decode("utf-8"))
            complete = True
        except Exception:
            complete = False
        if complete:
            # 마지막 줄은 온전하지만 개행이 없다 → 개행만 보충한다.
            with open(path, "ab") as f:
                f.write(b"\n")
                f.flush()
                os.fsync(f.fileno())
            return False
        # 깨진 조각을 보존한 뒤 파일을 완결된 줄까지로 자른다.
        idx = 0
        while os.path.exists(f"{path}.corrupt.{idx}"):
            idx += 1
        frag = f"{path}.corrupt.{idx}"
        with open(frag, "wb") as f:
            f.write(tail)
        with open(path, "wb") as f:
            f.write(head + sep if sep else b"")
            f.flush()
            os.fsync(f.fileno())
        self.repaired_fragments.append(frag)
        self.truncated_tail = True
        return True

    # ── 집계 ──
    @property
    def n_attempted(self) -> int:
        return len(self.attempts)

    @property
    def n_retained(self) -> int:
        return sum(1 for a in self.attempts if a.outcome == OUTCOME_RETAINED)

    @property
    def n_censored(self) -> int:
        return self.n_attempted - self.n_retained

    def by_reason(self) -> Dict[str, int]:
        out = {r: 0 for r in CENSOR_REASONS}
        for a in self.attempts:
            if a.outcome != OUTCOME_RETAINED:
                out[a.outcome] += 1
        return out

    def records(self) -> List[dict]:
        """시행별 전체 기록 (durable 직렬화용)."""
        return [a.to_dict() for a in self.attempts]

    def draw_indices(self) -> List[int]:
        return [a.draw_index for a in self.attempts]

    def to_dict(self, include_attempts: bool = True) -> dict:
        assert self.n_attempted == self.n_retained + self.n_censored  # 항등식
        idx = self.draw_indices()
        out: Dict[str, Any] = {
            "n_attempted": self.n_attempted,
            "n_retained": self.n_retained,
            "n_censored": self.n_censored,
            "censored_by_reason": {k: v for k, v in self.by_reason().items() if v},
            "retention_frac": (self.n_retained / self.n_attempted
                               if self.n_attempted else None),
            "draw_index_range": [min(idx), max(idx)] if idx else None,
            "draw_index_contiguous": (bool(idx == list(range(min(idx), max(idx) + 1)))
                                      if idx else None),
            "missing_draw_indices": self.missing_draw_indices(),
            "strict_prefix_error": self.strict_prefix_check(),
            "strict_prefix_error_with_pending": self.strict_prefix_check(True),
            "next_draw": self.next_draw(),
            "unresolved_pending": [a.draw_index for a in self.unresolved_pending()],
            "resumed_rows": self.resumed_rows,
            "truncated_tail_recovered": self.truncated_tail,
            "repaired_fragments": list(self.repaired_fragments),
        }
        if include_attempts:
            out["attempts"] = self.records()
        return out

    def retained_actions(self) -> np.ndarray:
        rows = [a.requested for a in self.attempts if a.outcome == OUTCOME_RETAINED]
        return np.asarray(rows, dtype=float).reshape(-1, ACTION_DIM)

    @staticmethod
    def read_jsonl(path: str) -> List[dict]:
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]


# ──────────────────────────────────────────────────────────────────────────────
# T12 — 재현 가능한 표집 (resume 안전)
# ──────────────────────────────────────────────────────────────────────────────
def validate_seed(seed: Any) -> int:
    """seed 계약을 **강제변환 전에** 검증한다 (Codex `20260825_160114` 결함 1).

    이전 판은 `ActionSchedule.__init__` 이 `int(seed)` 를 먼저 불러서 `True`→1, `1.5`→1,
    `'7'`→7 이 통과했다. 검증을 한 곳에 모으고 모든 진입점이 이걸 먼저 부른다.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 는 정수여야 한다 (받은 값: {seed!r}, 형 {type(seed).__name__})")
    if not (0 <= int(seed) < 2 ** 32):
        raise ValueError(f"seed 는 [0, 2^32) 범위여야 한다: {seed}")
    return int(seed)


def make_rng(seed: int) -> np.random.Generator:
    """명시 seed 로 Generator 를 만든다. `seed=None`·bool·str·float 를 허용하지 않는다."""
    return np.random.default_rng(validate_seed(seed))


def rng_state_dict(rng: np.random.Generator) -> dict:
    """bit-generator 상태를 JSON 직렬화 가능한 형태로 뽑는다."""
    st = rng.bit_generator.state
    return json.loads(json.dumps(st, default=lambda o: int(o)))


def restore_rng(state: dict) -> np.random.Generator:
    """`rng_state_dict()` 로 저장한 상태에서 Generator 를 복원한다."""
    gen = np.random.Generator(np.random.PCG64())
    gen.bit_generator.state = state
    return gen


class ActionSchedule:
    """seed 에서 **미리 전량 생성한 불변 행동 표**.

    왜 seed 만으로는 부족한가 (Codex `20260825_153327`): FSM 이 중간에 재시작하면 seed 로
    Generator 를 다시 만들어도 **draw 0 부터 다시 흐른다.** 폐기 trial 이 draw 를 소비하므로
    trial 번호와 draw 번호도 1:1 이 아니다. 표를 미리 만들고 **draw_index 만 이어받으면**
    재시작 등가성이 구조적으로 성립하고, sha256 으로 표가 바뀌지 않았음을 증명할 수 있다.
    """

    def __init__(self, seed: int, x_half: float, y_half: float, mass_half: float,
                 n_draws: int) -> None:
        # ⚠ `n_draws` 는 **사전등록된 계약이 아니다.** 표 길이는 곧 "최대 시도 횟수" 라는 정지
        #   규칙을 함의하므로(예: 140 이면 검열 20회까지만 허용) **별도의 사용자 결정과
        #   사전등록 버전 변경**이 필요하다(Codex `20260825_160114` 결함 3). 이 클래스는 값을
        #   받기만 하고 어떤 기본값도 제안하지 않는다.
        seed = validate_seed(seed)        # 강제변환 전에 검증한다
        for name, v in (("x_half", x_half), ("y_half", y_half), ("mass_half", mass_half)):
            if not (float(v) > 0):
                raise ValueError(f"{name} 는 양수여야 한다: {v}")
        if isinstance(n_draws, bool) or not isinstance(n_draws, (int, np.integer)) \
                or int(n_draws) <= 0:
            raise ValueError(f"n_draws 는 양의 정수여야 한다: {n_draws!r}")
        self.seed = int(seed)
        self.halves = (float(x_half), float(y_half), float(mass_half))
        self.n_draws = int(n_draws)
        rng = make_rng(self.seed)
        lo = np.array([-h for h in self.halves])
        hi = np.array(list(self.halves))
        self.actions = rng.uniform(lo, hi, size=(self.n_draws, ACTION_DIM))

    def draw(self, index: int) -> np.ndarray:
        if not isinstance(index, (int, np.integer)) or int(index) < 0:
            raise ValueError(f"draw_index 는 0 이상 정수여야 한다: {index!r}")
        if int(index) >= self.n_draws:
            raise IndexError(
                f"draw_index {index} 가 표 길이 {self.n_draws} 를 넘었다 — "
                "표를 늘리려면 사전등록을 고치고 새 seed provenance 를 남겨야 한다")
        return self.actions[int(index)].copy()

    def sha256(self) -> str:
        return hashlib.sha256(
            np.ascontiguousarray(self.actions, dtype="<f8").tobytes()).hexdigest()

    def provenance(self) -> dict:
        return {
            "generator": "numpy.random.default_rng",
            "numpy_version": np.__version__,
            "seed": self.seed,
            "behavior": "commanded_uniform_random",
            "box_half": dict(zip(AXES, self.halves)),
            "n_draws": self.n_draws,
            "n_draws_is_preregistered_contract": False,   # 최대 시도 횟수는 별도 결정 사항
            "actions_sha256": self.sha256(),
        }

    @classmethod
    def from_provenance(cls, prov: dict, verify: bool = True) -> "ActionSchedule":
        need = {"seed", "box_half", "n_draws"}
        missing = need - set(prov)
        if missing:
            raise ValueError(f"provenance 에 필수 키가 없다: {sorted(missing)}")
        b = prov["box_half"]
        s = cls(prov["seed"], b["dx"], b["dy"], b["dmass"], prov["n_draws"])
        if verify and "actions_sha256" in prov and s.sha256() != prov["actions_sha256"]:
            raise ValueError(
                "재생성한 표의 sha256 이 provenance 와 다르다 — numpy 버전이나 표집 방식이 "
                f"바뀌었다 (기록 {prov['actions_sha256'][:12]}…, 재생성 {s.sha256()[:12]}…)")
        return s


def uniform_action(rng: np.random.Generator, x_half: float, y_half: float,
                   mass_half: float) -> np.ndarray:
    """상자 안 균등 표집 1회 (진단·테스트용). 수집 본경로는 `ActionSchedule` 을 쓴다."""
    for name, v in (("x_half", x_half), ("y_half", y_half), ("mass_half", mass_half)):
        if not (float(v) > 0):
            raise ValueError(f"{name} 는 양수여야 한다: {v}")
    return np.array([rng.uniform(-x_half, x_half),
                     rng.uniform(-y_half, y_half),
                     rng.uniform(-mass_half, mass_half)], dtype=np.float64)
