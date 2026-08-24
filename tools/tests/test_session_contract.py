#!/usr/bin/env python3
"""`build_session_contract()` 의 **실제 반환 값**을 검사한다 (ROS 불필요).

왜 동적 검사인가 (2026-08-24)
  앞선 시도는 노드 소스에 계약 키 문자열이 있는지만 봤다. 그 검사는 통과했지만 커밋이
  fresh checkout 에서 import 조차 안 되는 상태였다 — **정적 문자열 검색은 실제 깨짐을
  잡지 못한다.** 그래서 계약 조립을 순수 모듈로 빼고 값을 직접 검사한다.

검사 항목:
  1. x±0.04 / y±0.06 / mass±2.0 이 그대로 실린다 (축 비대칭이 산출물에 남는다)
  2. 계약 해석 실패(None) 시 세 축 값이 None 이고 **예외를 던지지 않는다**
  3. warmup 경계·시행수·보상 계수가 파라미터에서 그대로 온다
  4. `reward_input` 이 `d_lat_rms` 다 (2026-08-24 사용자 결정 = 현행 유지)
  5. `best_pt_selection` 이 승격 금지를 명시한다
  6. 값이 없어도 **키는 남는다** (키 부재와 값 부재 구분)
  7. 전체가 JSON 직렬화 가능하다 (meta.json 에 그대로 들어간다)
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "payload_rl"))

from payload_rl.session_contract import (           # noqa: E402
    BEHAVIOR_MIXED, BEHAVIOR_UNIFORM_RANDOM, BEST_PT_SELECTION, REWARD_INPUT,
    STAGE_OFFLINE_AFTER, STAGE_ONLINE_DURING, build_session_contract,
    online_updates_enabled)

FAILS: list[str] = []

# R120 계약 (2026-08-24 사용자 결정): 120 trial 전량 무작위, 수집 중 학습 0회
PARAMS = {
    "warmup_steps": 120,
    "ss_n_trials": 120,
    "batch_size": 16,
    "learning_starts": 1000000,
    "updates_per_step": 0,
    "ss_reset_offset_each_trial": True,
    "reward_alpha": 14.0,
    "reward_beta": 0.5,
    "soft_d_lateral_m": 0.25,
    "reward_boundary": 100.0,
    "max_d_lateral_m": 0.5,
    "lateral_source": "marker",
}
EXPECTED_KEYS = {
    "delta_x_range_m", "delta_y_range_m", "delta_mass_range_kg",
    "warmup_steps", "ss_n_trials", "planned_valid_trials",
    "reset_offset_each_trial", "collection_behavior", "behavior",
    "batch_size", "learning_starts", "updates_per_step",
    "online_updates_enabled", "training_stage",
    "reward_input", "reward_alpha", "reward_beta", "soft_d_lateral_m",
    "reward_boundary", "max_d_lateral_m", "lateral_source", "entropy_coords",
    "best_pt_selection",
}


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def main() -> int:
    p = PARAMS.__getitem__

    print("1) Site-A 계약값이 그대로 실린다")
    c = build_session_contract(p, (0.04, 0.06, 2.0), "normalized")
    check(c["delta_x_range_m"] == 0.04, "delta_x_range_m = 0.04", f"{c['delta_x_range_m']}")
    check(c["delta_y_range_m"] == 0.06, "delta_y_range_m = 0.06", f"{c['delta_y_range_m']}")
    check(c["delta_mass_range_kg"] == 2.0, "delta_mass_range_kg = 2.0")
    check(c["delta_x_range_m"] != c["delta_y_range_m"],
          "축 비대칭이 산출물에 남는다 (x != y)")
    check(c["entropy_coords"] == "normalized", "entropy_coords 가 실린다")

    print("\n2) 해석 실패는 None 이고 예외를 던지지 않는다")
    try:
        c0 = build_session_contract(p, None, None)
        ok = (c0["delta_x_range_m"] is None and c0["delta_y_range_m"] is None
              and c0["delta_mass_range_kg"] is None and c0["entropy_coords"] is None)
        check(ok, "세 축·entropy 가 None", "예외 없음")
    except Exception as e:                                   # noqa: BLE001
        check(False, "세 축·entropy 가 None", f"예외 발생: {e}")

    print("\n3) 수집·보상 계약이 파라미터에서 온다")
    check(c["warmup_steps"] == 120, "warmup_steps = 120 (R120)")
    check(c["ss_n_trials"] == 120 and c["planned_valid_trials"] == 120,
          "ss_n_trials = planned_valid_trials = 120")
    check(c["reset_offset_each_trial"] is True, "reset_offset_each_trial = True")
    check(c["reward_alpha"] == 14.0 and c["reward_beta"] == 0.5,
          "reward_alpha/beta = 14.0/0.5")
    check(c["max_d_lateral_m"] == 0.5, "max_d_lateral_m = 0.5")
    check(c["lateral_source"] == "marker", "lateral_source = marker")
    print("\n3b) behavior·학습단계가 **계산값**이다 (상수가 아니다)")
    check(c["collection_behavior"] == BEHAVIOR_UNIFORM_RANDOM,
          "warmup>=trials → collection_behavior = uniform_random", c["collection_behavior"])
    check(c["online_updates_enabled"] is False,
          "online_updates_enabled = False (updates_per_step=0 AND learning_starts>trials)")
    check(c["training_stage"] == STAGE_OFFLINE_AFTER,
          "training_stage = offline_after_collection", c["training_stage"])
    check(c["behavior"] == c["collection_behavior"], "구 `behavior` 키가 계산값과 같다")

    # 폐기된 O100 계약을 넣으면 **다르게** 나와야 한다 — 상수였다면 구분 못 한다
    o100 = dict(PARAMS, warmup_steps=32, ss_n_trials=100,
                learning_starts=0, updates_per_step=30)
    c100 = build_session_contract(o100.__getitem__, (0.04, 0.06, 2.0), "normalized")
    check(c100["collection_behavior"] == BEHAVIOR_MIXED,
          "O100(warmup 32 < 100) → mixed behavior 로 구분된다")
    check(c100["online_updates_enabled"] is True,
          "O100 은 online_updates_enabled = True")
    check(c100["training_stage"] == STAGE_ONLINE_DURING,
          "O100 은 training_stage = online_during_collection")

    print("\n3c) 학습 0회 판정의 두 레버가 각각 독립으로 작동한다")
    check(online_updates_enabled(0, 0, 16, 120) is False, "updates_per_step=0 만으로도 False")
    check(online_updates_enabled(30, 1000000, 16, 120) is False,
          "learning_starts>trials 만으로도 False")
    check(online_updates_enabled(30, 0, 16, 120) is True, "둘 다 풀리면 True")
    check(online_updates_enabled(30, 0, 16, 8) is False,
          "계획 시행수가 batch_size 미만이면 False")

    print("\n4) 보상 입력은 rms 다 (현행 유지 결정)")
    check(c["reward_input"] == REWARD_INPUT == "d_lat_rms", "reward_input = d_lat_rms")

    print("\n5) best.pt 승격 금지가 명시된다")
    check("DEPRECATED" in c["best_pt_selection"] and "promote" in c["best_pt_selection"],
          "best_pt_selection 이 승격 금지를 말한다", BEST_PT_SELECTION)

    print("\n6) 값이 없어도 키는 남는다")
    check(set(c) == EXPECTED_KEYS, "키 집합이 계약과 일치",
          f"차이 {set(c) ^ EXPECTED_KEYS or '없음'}")
    check(set(build_session_contract(p, None, None)) == EXPECTED_KEYS,
          "해석 실패에도 키 집합 동일")

    print("\n7) JSON 직렬화 가능 (meta.json 에 그대로 들어간다)")
    try:
        json.loads(json.dumps({"contract": c}))
        check(True, "json round-trip")
    except Exception as e:                                   # noqa: BLE001
        check(False, "json round-trip", str(e))

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_session_contract")
    sys.exit(main())
