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
    draw_index: int
    trial_idx: int
    condition: Optional[str]
    requested: Tuple[float, ...]
    commanded: Optional[Tuple[float, ...]]
    apply_ok: Optional[bool]
    outcome: str
    note: str = ""
    mismatch: Tuple[AxisMismatch, ...] = ()

    def to_dict(self) -> dict:
        return {
            "draw_index": self.draw_index,
            "trial_idx": self.trial_idx,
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

    def __init__(self, jsonl_path: Optional[str] = None) -> None:
        self.attempts: List[Attempt] = []
        self.jsonl_path = jsonl_path

    # ── 기록 ──
    def record(self, draw_index: int, trial_idx: int, condition: Optional[str],
               requested: Sequence[float], outcome: str,
               commanded: Optional[Sequence[float]] = None,
               apply_ok: Optional[bool] = None, note: str = "") -> Attempt:
        if outcome != OUTCOME_RETAINED and outcome not in CENSOR_REASONS:
            raise ValueError(
                f"미등록 검열 사유: '{outcome}'. 닫힌 집합에 추가하고 사전등록을 갱신할 것 "
                f"(허용: {OUTCOME_RETAINED}, {', '.join(CENSOR_REASONS)})")
        if outcome == "other" and not note:
            raise ValueError("outcome='other' 는 note 가 필수다 — 집계가 무의미해진다")
        if not isinstance(draw_index, (int, np.integer)) or int(draw_index) < 0:
            raise ValueError(f"draw_index 는 0 이상 정수여야 한다: {draw_index!r}")
        req = validate_action(requested, "requested")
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
        a = Attempt(int(draw_index), int(trial_idx), condition, req, cmd,
                    None if apply_ok is None else bool(apply_ok), outcome, note, mism)
        self.attempts.append(a)
        if self.jsonl_path:
            self._append(a)
        return a

    def _append(self, a: Attempt) -> None:
        d = os.path.dirname(os.path.abspath(self.jsonl_path))  # type: ignore[arg-type]
        if d:
            os.makedirs(d, exist_ok=True)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:  # type: ignore[arg-type]
            f.write(json.dumps(a.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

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
def make_rng(seed: int) -> np.random.Generator:
    """명시 seed 로 Generator 를 만든다. `seed=None` 을 허용하지 않는다."""
    if seed is None or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 는 정수여야 한다 (받은 값: {seed!r})")
    if not (0 <= int(seed) < 2 ** 32):
        raise ValueError(f"seed 는 [0, 2^32) 범위여야 한다: {seed}")
    return np.random.default_rng(int(seed))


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
        for name, v in (("x_half", x_half), ("y_half", y_half), ("mass_half", mass_half)):
            if not (float(v) > 0):
                raise ValueError(f"{name} 는 양수여야 한다: {v}")
        if not isinstance(n_draws, (int, np.integer)) or int(n_draws) <= 0:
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
