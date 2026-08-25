"""R120 수집 자료 정합성 — 순수 로직 (T10·T11·T12).

사전등록 `results/payload_rl/docs/phase1_r120_prereg_20260825.md` §7 의 세 항목이다.
Codex 권고(`20260825_150400`)에 따라 **배선 없이 순수 로직만** 여기에 둔다 —
`stationary_fsm.py`·`sac_calibrator.py` 는 사용자 미커밋 변경이 있어 손대지 않는다.
배선이 붙기 전까지 이 모듈은 **계약을 강제하지 않는다**(§ 아래 "배선 지점" 참조).

왜 필요한가
  T10 recorder 는 현재 **pre-clip action** 만 저장한다. R120 계약(`ss_reset_offset_each_trial=true`,
      시작 `(0,0,8)`, 현행 절대 한계)에서는 clip 이 걸릴 일이 없으므로, 불일치는 나중에
      재구성할 대상이 아니라 **계약 위반**이다 → trial/세션을 실패시켜야 한다.
  T11 propensity 는 **명령된** 균등이다. 폐기·센서 실패·조기 종료로 보존 표본이 검열되므로
      "시도한 모든 행동 + 사유별 개수" 가 없으면 균등성 주장을 검증할 수 없다.
  T12 현재 무작위 행동은 전역 `np.random` 을 쓴다(`mdp.CalibrationMDP.random_action`).
      seed 기록이 없어 **재현이 불가능**하다. 명시 `Generator` + seed provenance 로 바꾼다.

배선 지점 (파일이 정리된 뒤 최소 hunk 로 붙인다)
  - `stationary_fsm.py:_do_decide` (≈1032-1043): `action` 을 `requested`, apply 뒤
    `(offset_x, offset_y, payload_mass) − _pre_trial_offset` 를 `applied` 로 잡아
    `check_applied_action()` 을 호출한다. `_apply_action()` 의 반환 계약을 바꾸지 않아도 된다.
  - `stationary_fsm.py:discard_current_trial` (:215) 및 melon-load 등 폐기 경로:
    `CensorLedger.record()` 를 사유와 함께 호출한다.
  - 행동 표집: `mdp.random_action()` 대신 `uniform_action(rng, ...)`.
    `rng` 는 세션 시작 시 `make_rng(seed)` 로 만들고 `rng_provenance()` 를 세션 계약에 넣는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

AXES = ("dx", "dy", "dmass")

# 명령값과 실행값이 같아야 한다. 부동소수 왕복(float32 파라미터 서비스)만 허용한다.
DEFAULT_APPLY_TOL = 1e-6

# 검열 사유는 **닫힌 집합**이다. 새 사유를 코드에서 임의로 만들면 집계가 조용히 어긋난다.
OUTCOME_RETAINED = "retained"
CENSOR_REASONS = (
    "user_discard",             # 조작자가 무효 선언
    "low_frames_forward",       # 전진 중 유효 프레임 부족
    "low_frames_reference",     # 기준선 프레임 부족
    "marker_lost",              # 마커 연속 미검출
    "apply_action_failed",      # set_param 실패 = 행동이 로봇에 반영되지 않음
    "melon_load_changed",       # 적재 상태 변화
    "emergency_abort",          # 비상 중단
    "sensor_stall",             # 센서 동결/정지
    "other",                    # 위에 없는 것. 사용 시 note 를 반드시 남긴다
)


@dataclass(frozen=True)
class AxisMismatch:
    axis: str
    requested: float
    applied: float

    @property
    def delta(self) -> float:
        return float(self.applied - self.requested)


def check_applied_action(requested: Sequence[float],
                         applied: Sequence[float],
                         tol: float = DEFAULT_APPLY_TOL) -> List[AxisMismatch]:
    """명령한 행동과 실제 반영된 행동을 축별로 대조한다 (T10).

    R120 계약에서는 clip 이 걸릴 수 없으므로 **비어 있지 않은 반환값은 계약 위반**이다.
    호출부는 이를 trial 실패로 처리해야 하며, 사후에 실행값을 재구성해서는 안 된다.
    """
    req = np.asarray(requested, dtype=float).reshape(-1)
    app = np.asarray(applied, dtype=float).reshape(-1)
    if req.shape != app.shape:
        raise ValueError(f"requested/applied 차원 불일치: {req.shape} vs {app.shape}")
    if req.shape[0] != len(AXES):
        raise ValueError(f"3축이어야 한다: {req.shape[0]}축")
    out: List[AxisMismatch] = []
    for i, ax in enumerate(AXES):
        if not np.isfinite(req[i]) or not np.isfinite(app[i]):
            out.append(AxisMismatch(ax, float(req[i]), float(app[i])))
        elif abs(app[i] - req[i]) > tol:
            out.append(AxisMismatch(ax, float(req[i]), float(app[i])))
    return out


@dataclass
class Attempt:
    trial_idx: int
    condition: Optional[str]
    requested: Tuple[float, float, float]
    applied: Optional[Tuple[float, float, float]]
    outcome: str                     # OUTCOME_RETAINED 또는 CENSOR_REASONS 중 하나
    note: str = ""


@dataclass
class CensorLedger:
    """시도한 모든 행동과 검열 사유를 기록한다 (T11).

    보존된 transition 만 세면 "명령된 균등" 이 보존 표본의 균등으로 이어지는지 확인할 수 없다.
    """
    attempts: List[Attempt] = field(default_factory=list)

    def record(self, trial_idx: int, condition: Optional[str],
               requested: Sequence[float], outcome: str,
               applied: Optional[Sequence[float]] = None, note: str = "") -> Attempt:
        if outcome != OUTCOME_RETAINED and outcome not in CENSOR_REASONS:
            raise ValueError(
                f"미등록 검열 사유: '{outcome}'. 닫힌 집합에 추가하고 사전등록을 갱신할 것 "
                f"(허용: {OUTCOME_RETAINED}, {', '.join(CENSOR_REASONS)})")
        if outcome == "other" and not note:
            raise ValueError("outcome='other' 는 note 가 필수다 — 집계가 무의미해진다")
        a = Attempt(int(trial_idx), condition,
                    tuple(float(v) for v in requested),          # type: ignore[arg-type]
                    None if applied is None else tuple(float(v) for v in applied),
                    outcome, note)
        self.attempts.append(a)
        return a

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

    def to_dict(self) -> dict:
        assert self.n_attempted == self.n_retained + self.n_censored  # 항등식
        return {
            "n_attempted": self.n_attempted,
            "n_retained": self.n_retained,
            "n_censored": self.n_censored,
            "censored_by_reason": {k: v for k, v in self.by_reason().items() if v},
            "retention_frac": (self.n_retained / self.n_attempted
                               if self.n_attempted else None),
        }

    def retained_actions(self) -> np.ndarray:
        """보존된 시행의 명령 행동 (n, 3). 균등성 검열 여부 진단용."""
        rows = [a.requested for a in self.attempts if a.outcome == OUTCOME_RETAINED]
        return np.asarray(rows, dtype=float).reshape(-1, len(AXES))


def make_rng(seed: int) -> np.random.Generator:
    """명시 seed 로 Generator 를 만든다 (T12).

    전역 `np.random` 은 seed 기록이 없어 재현이 불가능하다. `seed=None` 을 허용하지 않는다 —
    "seed 없음" 을 조용히 넘기면 provenance 가 거짓이 된다.
    """
    if seed is None or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed 는 정수여야 한다 (받은 값: {seed!r})")
    if not (0 <= int(seed) < 2 ** 32):
        raise ValueError(f"seed 는 [0, 2^32) 범위여야 한다: {seed}")
    return np.random.default_rng(int(seed))


def uniform_action(rng: np.random.Generator, x_half: float, y_half: float,
                   mass_half: float) -> np.ndarray:
    """상자 안 균등 표집 (T12). 축 반폭은 모두 양수여야 한다."""
    for name, v in (("x_half", x_half), ("y_half", y_half), ("mass_half", mass_half)):
        if not (float(v) > 0):
            raise ValueError(f"{name} 는 양수여야 한다: {v}")
    return np.array([rng.uniform(-x_half, x_half),
                     rng.uniform(-y_half, y_half),
                     rng.uniform(-mass_half, mass_half)], dtype=np.float64)


def rng_provenance(seed: int, x_half: float, y_half: float, mass_half: float,
                   n_planned: int) -> dict:
    """무작위 표집 provenance. 세션 계약·preflight 에 그대로 넣는다."""
    make_rng(seed)          # seed 유효성을 여기서 한 번 더 강제한다
    return {
        "generator": "numpy.random.default_rng",
        "numpy_version": np.__version__,
        "seed": int(seed),
        "behavior": "commanded_uniform_random",
        "box_half": {"dx": float(x_half), "dy": float(y_half), "dmass": float(mass_half)},
        "n_planned": int(n_planned),
    }
