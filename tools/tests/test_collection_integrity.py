#!/usr/bin/env python3
"""R120 수집 자료 정합성 순수 로직 검증 (사전등록 §7 T10·T11·T12).

Codex 권고 `20260825_150400` 의 (b) 경로 — `stationary_fsm.py`·`sac_calibrator.py` 가
사용자 미커밋 변경 상태라 배선하지 않고 **순수 로직만** 먼저 고정한다. 그래서 이 테스트가
통과해도 **수집 계약이 강제되는 것은 아니다** — 배선이 붙어야 한다.

검사 항목:
  1. T10 명령 vs 실행 행동 대조 — 일치/clip/비유한/차원오류
  2. T11 검열 원장 — 항등식, 닫힌 사유 집합, other 는 note 필수, 사유별 집계
  3. T12 seed — 정수 강제, 재현성, 상자 경계, provenance 필드
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.collection_integrity import (  # noqa: E402
    AXES, CENSOR_REASONS, DEFAULT_APPLY_TOL, OUTCOME_RETAINED, CensorLedger,
    check_applied_action, make_rng, rng_provenance, uniform_action,
)

FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except Exception:
        return True
    return False


def main() -> int:
    print("1) T10 — 명령 vs 실행 행동")
    a = [0.01, -0.02, 0.5]
    check(check_applied_action(a, a) == [], "동일하면 불일치 없음")
    check(check_applied_action(a, [0.01 + DEFAULT_APPLY_TOL / 2, -0.02, 0.5]) == [],
          "허용오차 안이면 통과 (float32 왕복)")
    m = check_applied_action([0.05, -0.02, 0.5], [0.04, -0.02, 0.5])
    check(len(m) == 1 and m[0].axis == "dx", "clip 된 축을 잡는다", str(m))
    check(abs(m[0].delta + 0.01) < 1e-12, "delta = applied − requested", f"{m[0].delta}")
    m3 = check_applied_action([0.05, 0.07, 3.0], [0.04, 0.06, 2.0])
    check([x.axis for x in m3] == list(AXES), "세 축 모두 잡는다")
    check(len(check_applied_action(a, [0.01, float("nan"), 0.5])) == 1,
          "비유한 값도 불일치로 본다")
    check(raises(check_applied_action, [0.0, 0.0], [0.0, 0.0]), "3축 아니면 예외")
    check(raises(check_applied_action, [0.0, 0.0, 0.0], [0.0, 0.0]), "차원 불일치면 예외")

    print("\n2) T11 — 검열 원장")
    L = CensorLedger()
    L.record(1, "C", a, OUTCOME_RETAINED, applied=a)
    L.record(2, "C", a, "low_frames_forward")
    L.record(3, "B", a, "apply_action_failed")
    L.record(4, "C", a, "low_frames_forward")
    d = L.to_dict()
    check(d["n_attempted"] == 4 and d["n_retained"] == 1 and d["n_censored"] == 3,
          "항등식 attempted = retained + censored", str(d))
    check(d["censored_by_reason"] == {"low_frames_forward": 2, "apply_action_failed": 1},
          "사유별 집계", str(d["censored_by_reason"]))
    check(abs(d["retention_frac"] - 0.25) < 1e-12, "보존율")
    check(raises(L.record, 5, "C", a, "made_up_reason"),
          "닫힌 집합 밖 사유는 거부 (조용한 집계 오류 방지)")
    check(raises(L.record, 5, "C", a, "other"), "other 는 note 없으면 거부")
    L.record(5, "C", a, "other", note="ZED 드라이버 재기동")
    check(L.n_attempted == 5, "note 있으면 other 허용")
    check(set(L.by_reason()) == set(CENSOR_REASONS), "by_reason 은 모든 사유 키를 갖는다")
    check(L.retained_actions().shape == (1, 3), "보존 행동 배열 shape")
    check(CensorLedger().to_dict()["retention_frac"] is None, "빈 원장은 None (0 나눗셈 금지)")

    print("\n3) T12 — seed·표집·provenance")
    check(raises(make_rng, None), "seed=None 거부 (provenance 가 거짓이 된다)")
    check(raises(make_rng, 1.5) and raises(make_rng, "7") and raises(make_rng, True),
          "정수만 허용 (bool·str·float 거부)")
    check(raises(make_rng, -1) and raises(make_rng, 2 ** 32), "범위 밖 거부")
    x1 = uniform_action(make_rng(20260825), 0.04, 0.06, 2.0)
    x2 = uniform_action(make_rng(20260825), 0.04, 0.06, 2.0)
    x3 = uniform_action(make_rng(20260826), 0.04, 0.06, 2.0)
    check(np.allclose(x1, x2), "같은 seed → 같은 행동 (재현성)")
    check(not np.allclose(x1, x3), "다른 seed → 다른 행동")
    rng = make_rng(1)
    n = 4000
    A = np.stack([uniform_action(rng, 0.04, 0.06, 2.0) for _ in range(n)])
    halves = np.array([0.04, 0.06, 2.0])
    check(bool(np.all(np.abs(A) <= halves + 1e-12)), "상자 밖 표본 0개")
    check(bool(np.all(A.max(axis=0) > 0.95 * halves)) and
          bool(np.all(A.min(axis=0) < -0.95 * halves)), "양쪽 경계 근처까지 채운다")
    frac = float(np.mean(np.abs(A[:, 1]) >= 0.04))
    check(abs(frac - 1 / 3) < 0.03, "y 외측 밴드 비율 ≈ 1/3 (균등)", f"{frac:.3f}")
    check(raises(uniform_action, rng, 0.0, 0.06, 2.0), "반폭 0 거부")
    check(raises(uniform_action, rng, 0.04, -0.06, 2.0), "반폭 음수 거부")
    prov = rng_provenance(20260825, 0.04, 0.06, 2.0, 120)
    need = {"generator", "numpy_version", "seed", "behavior", "box_half", "n_planned"}
    check(need <= set(prov), "provenance 필수 필드", ",".join(sorted(need - set(prov))) or "ok")
    check(prov["behavior"] == "commanded_uniform_random",
          "behavior 는 '명령된' 균등이라고 적는다")
    check(prov["box_half"] == {"dx": 0.04, "dy": 0.06, "dmass": 2.0}, "상자 반폭 기록")
    check(raises(rng_provenance, None, 0.04, 0.06, 2.0, 120), "provenance 도 seed 를 강제")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_collection_integrity")
    sys.exit(main())
