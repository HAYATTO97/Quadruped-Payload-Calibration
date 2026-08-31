#!/usr/bin/env python3
"""R120 수집 배선 검증 — 노드 헬퍼와 FSM 계약 (사전등록 §7 T10·T11·T12).

2026-08-25 사용자 결정: `ss_action_seed = 20260826`, 표 길이 = **180**(120 valid + 폐기 여유 60).

ROS 없이 검증한다 — `SACCalibratorNode` 의 헬퍼는 `_p`·로거·몇 개 속성만 쓰므로 **실제 함수를
duck-typed self 로 호출**한다. 그래서 이 테스트는 "코드가 이렇게 생겼다" 가 아니라
**실제 구현의 동작**을 잰다. FSM 쪽은 파일 정적 검사로 배선 지점이 사라지지 않게 고정한다.

검사 항목:
  1. seed 미지정 → 전량 무작위 세션 거부 / 정책 세션은 통과
  2. 표에서 뽑고 draw 는 **기록될 때만** 소비된다 (폐기도 소비)
  3. 재시작 등가성 — 세션 상태(draw_index + 표 provenance) 왕복
  4. clip 위반 → retained 로 기록되지 않는다 (계약 위반)
  5. 원장 항등식·연속성, 그리고 미기록 경로 알람
  6. FSM·launcher·config 배선 지점 정적 확인
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.collection_integrity import (  # noqa: E402
    ActionSchedule, CensorLedger, OUTCOME_RETAINED, check_commanded_action,
)
from payload_rl.sac_calibrator import SACCalibratorNode  # noqa: E402
from payload_rl.stationary_fsm import StationarySession  # noqa: E402

SEED = 20260826
SCHED_LEN = 180
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


class _Logger:
    def __init__(self) -> None:
        self.msgs: list[str] = []

    def _add(self, kind, m):
        self.msgs.append(f"{kind}:{m}")

    def info(self, m):
        self._add("info", m)

    def warn(self, m):
        self._add("warn", m)

    def error(self, m):
        self._add("error", m)


class FakeNode:
    """`SACCalibratorNode` 의 provenance/원장 헬퍼가 요구하는 최소 표면."""

    def __init__(self, params: dict) -> None:
        self._params = params
        self._log = _Logger()
        self._action_schedule = None
        self._action_draw_index = 0
        self._censor_ledger = None
        self._attempt_open = False
        self._prev_action = None
        self._collection_fatal = ""
        self._trial_uid = 0        # 원장 join 키 (2026-08-25 추가)

    def _p(self, k):
        return self._params[k]

    def get_logger(self):
        return self._log

    def _log_event(self, tag, msg="", **kw):
        self.events = getattr(self, "events", [])
        self.events.append((tag, msg))

    # 실제 구현을 그대로 붙인다 (bound method 로)
    _all_random_session = SACCalibratorNode._all_random_session
    ensure_collection_provenance = SACCalibratorNode.ensure_collection_provenance
    action_schedule_provenance = SACCalibratorNode.action_schedule_provenance
    begin_attempt = SACCalibratorNode.begin_attempt
    record_attempt = SACCalibratorNode.record_attempt
    _open_censor_ledger = SACCalibratorNode._open_censor_ledger


class FakeFSM:
    """`session_stop_decision`·`collection_progress` 만 실제 구현으로 돌린다."""

    collection_progress = StationarySession.collection_progress
    session_stop_decision = StationarySession.session_stop_decision

    def __init__(self, node, session_trials=120, trial_idx=0):
        self.node = node
        self._session_trials = session_trials
        self._trial_idx = trial_idx


def make_node(tmp: str, *, seed=SEED, warmup=120, trials=120) -> FakeNode:
    return FakeNode({
        "warmup_steps": warmup, "ss_n_trials": trials,
        "ss_action_seed": seed, "ss_action_schedule_len": SCHED_LEN,
        "ss_censor_ledger_path": os.path.join(tmp, "censor_ledger.jsonl"),
        "results_dir": tmp,
        "ss_delta_x_range": 0.04, "ss_delta_y_range": 0.06, "ss_delta_mass_range": 2.0,
    })


def open_attempt(node: FakeNode, action, trial_idx: int, condition="C") -> None:
    node._prev_action = None  # 실제 stationary 경로의 node 필드 상태
    node._trial_uid = trial_idx
    node._attempt_open = True
    assert node.begin_attempt(draw_index=node._action_draw_index,
                              trial_idx=trial_idx, condition=condition,
                              requested=action)


def main() -> int:
    print("1) seed 계약")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td, seed=-1)
        err = n.ensure_collection_provenance()
        check(bool(err) and "ss_action_seed" in err,
              "전량 무작위 세션 + seed 미지정 → 거부", err[:48])
        check(n._action_schedule is None, "표를 만들지 않는다")
        n2 = make_node(td, seed=-1, warmup=32, trials=100)
        check(n2.ensure_collection_provenance() == "",
              "정책 세션(warmup < trials)은 seed 없이도 통과")
        check(n2._action_schedule is None, "그 경우 표도 없다 (기존 경로 사용)")
        n3 = make_node(td)
        check(n3.ensure_collection_provenance() == "", "seed 지정 → 통과")
        prov = n3.action_schedule_provenance()
        check(prov["seed"] == SEED and prov["n_draws"] == SCHED_LEN,
              "표 provenance = seed 20260826 / 180", f"{prov['seed']}/{prov['n_draws']}")
        check(prov["n_draws"] >= 120 + 60, "120 valid + 폐기 여유 60")
        check(len(prov["actions_sha256"]) == 64, "actions_sha256 기록")

    print("\n2) draw 소비 — 기록될 때만, 폐기도 소비")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        a0 = n._action_schedule.draw(n._action_draw_index)
        check(n._action_draw_index == 0, "draw 자체는 index 를 올리지 않는다")
        n._prev_action = a0
        n.record_attempt("user_discard", trial_idx=1, condition="C")
        check(n._action_draw_index == 0, "attempt 가 열려 있지 않으면 기록하지 않는다")
        open_attempt(n, a0, 1)
        n.record_attempt("user_discard", trial_idx=1, condition="C")
        check(n._action_draw_index == 1, "폐기도 draw 를 소비한다")
        check(n._attempt_open is False, "기록하면 attempt 가 닫힌다")
        a1 = n._action_schedule.draw(n._action_draw_index)
        check(not np.allclose(a0, a1), "다음 trial 은 다음 행동을 받는다")
        open_attempt(n, a1, 2)
        n.record_attempt(OUTCOME_RETAINED, trial_idx=2, condition="C",
                         commanded=[float(v) for v in a1], apply_ok=True)
        d = n._censor_ledger.to_dict()
        check(d["n_attempted"] == 2 and d["n_retained"] == 1 and d["n_censored"] == 1,
              "원장 항등식", str(d["n_attempted"]))
        check(d["draw_index_contiguous"] is True, "draw_index 연속")
        check(os.path.exists(n._p("ss_censor_ledger_path")), "JSONL 이 디스크에 남는다")

    print("\n2b) 실제 stationary 객체 경계 — pending 요청값으로 retained 마감")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        action = n._action_schedule.draw(0)
        # 실기에서는 행동이 StationarySession._prev_action 에 있고,
        # SACCalibratorNode._prev_action 은 walking 경로 필드라 None 이다.
        open_attempt(n, action, 1, condition="")
        check(n._censor_ledger.to_dict()["unresolved_pending"] == [0],
              "실제 경로처럼 pending 기록")
        n.record_attempt(OUTCOME_RETAINED, trial_idx=1, condition="",
                         commanded=[float(v) for v in action], apply_ok=True)
        d = n._censor_ledger.to_dict()
        check(d["n_retained"] == 1 and d["unresolved_pending"] == [],
              "node._prev_action 없이 pending→retained 마감",
              f"retained={d['n_retained']} pending={d['unresolved_pending']}")
        check(n._action_draw_index == 1 and n._attempt_open is False,
              "마감 뒤 draw 소비·attempt close")

    print("\n3) 재시작 등가성 (세션 상태 왕복)")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        seq = []
        for k in range(5):                        # 5 trial 진행 (3 보존 / 2 폐기)
            act = n._action_schedule.draw(n._action_draw_index)
            seq.append(act.copy())
            open_attempt(n, act, k)
            if k % 2 == 0:
                n.record_attempt(OUTCOME_RETAINED, trial_idx=k, condition="C",
                                 commanded=[float(v) for v in act], apply_ok=True)
            else:
                n.record_attempt("low_frames_forward", trial_idx=k, condition="C")
        state = {"action_draw_index": n._action_draw_index,
                 "action_schedule": n.action_schedule_provenance()}
        # 재기동
        m = make_node(td)
        m.ensure_collection_provenance()
        same = (state["action_schedule"]["seed"] ==
                m.action_schedule_provenance()["seed"] and
                state["action_schedule"]["actions_sha256"] ==
                m.action_schedule_provenance()["actions_sha256"])
        check(same, "표 provenance 가 같다 → 위치 복원 허용")
        m._action_draw_index = state["action_draw_index"]
        for k in range(5, 8):
            seq.append(m._action_schedule.draw(m._action_draw_index).copy())
            open_attempt(m, seq[-1], k)
            m.record_attempt(OUTCOME_RETAINED, trial_idx=k, condition="C",
                             commanded=[float(v) for v in seq[-1]], apply_ok=True)
        ref = ActionSchedule(SEED, 0.04, 0.06, 2.0, SCHED_LEN)
        check(all(np.array_equal(seq[i], ref.draw(i)) for i in range(8)),
              "중단 없이 돈 것과 **행동 수열이 동일**하다")
        check(m._censor_ledger.resumed_rows == 5,
              "원장도 이어받는다 (5행)", str(m._censor_ledger.resumed_rows))
        dd = m._censor_ledger.to_dict()
        check(dd["n_attempted"] == 8 and dd["draw_index_range"] == [0, 7],
              "재시작 후 집계·범위가 맞다", str(dd["draw_index_range"]))
        # 다른 seed 로 재기동하면 위치를 복원하지 않아야 한다
        other = make_node(td, seed=SEED + 1)
        other.ensure_collection_provenance()
        check(other.action_schedule_provenance()["actions_sha256"] !=
              state["action_schedule"]["actions_sha256"],
              "seed 가 다르면 표 hash 가 달라 복원이 거부된다")

    print("\n4) clip 위반은 보존으로 기록되지 않는다")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        act = [0.05, 0.0, 0.0]
        commanded = [0.04, 0.0, 0.0]              # offset 한계로 clip 된 상황
        mism = check_commanded_action(act, commanded)
        check(len(mism) == 1 and mism[0].axis == "dx", "명령 델타 불일치를 잡는다")
        open_attempt(n, np.array(act), 1)
        n.record_attempt(OUTCOME_RETAINED, trial_idx=1, condition="C",
                         commanded=commanded, apply_ok=True)
        d = n._censor_ledger.to_dict()
        check(d["n_retained"] == 0, "retained 로 남지 않는다 (원장이 거부)")
        # 2026-08-25 결함 2 — 이전 판은 로그만 남기고 계속 갔다(fail-open). 이제 치명 실패다.
        check(bool(n._collection_fatal), "원장 실패는 **fail-closed** — fatal 로 표시된다",
              n._collection_fatal[:40])
        check(n._action_draw_index == 0, "draw 를 소비하지 않는다 (세션이 멈춘다)")
        check(n._attempt_open is True, "attempt 를 열어 둔다 (회계가 어긋나지 않게)")
        fsm_f = FakeFSM(n)
        dec, detail = fsm_f.session_stop_decision()
        check(dec == "incomplete_integrity", "정합성 실패 → 세션 중단 판정", dec)

    print("\n5) 정지 규칙 — valid 수로 센다 (시도 수가 아니다)")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        fsm = FakeFSM(n, session_trials=120)

        def do_trial(idx: int, retained: bool) -> None:
            act = n._action_schedule.draw(n._action_draw_index)
            open_attempt(n, act, idx)
            if retained:
                n.record_attempt(OUTCOME_RETAINED, trial_idx=idx, condition="C",
                                 commanded=[float(v) for v in act], apply_ok=True)
            else:
                n.record_attempt("low_frames_forward", trial_idx=idx, condition="C")

        # 119 valid + 폐기 6 = 시도 125 → **시도 120 을 넘겨도 계속**되어야 한다
        for k in range(119):
            do_trial(k, True)
        for k in range(6):
            do_trial(200 + k, False)
        valid, attempted, cap = fsm.collection_progress()
        check((valid, attempted, cap) == (119, 125, SCHED_LEN),
              "valid 119 / 시도 125 / 상한 180", f"{valid}/{attempted}/{cap}")
        dec, detail = fsm.session_stop_decision()
        check(dec == "continue",
              "시도 120 을 넘겨도 valid 가 모자라면 **계속**한다 (이전 판은 여기서 끝났다)",
              f"{dec} {detail}")
        do_trial(119, True)                      # 120번째 valid
        dec, detail = fsm.session_stop_decision()
        check(dec == "complete", "valid 120 에서 정확히 종료", f"{dec} {detail}")
        check(fsm.collection_progress()[0] == 120, "valid 정확히 120")

    print("\n6) 시도 상한 180 도달 → 학습 부적격 처분")
    with tempfile.TemporaryDirectory() as td:
        n = make_node(td)
        n.ensure_collection_provenance()
        fsm = FakeFSM(n, session_trials=120)
        for k in range(SCHED_LEN):               # 100 valid + 80 폐기 = 시도 180
            act = n._action_schedule.draw(n._action_draw_index)
            open_attempt(n, act, k)
            if k < 100:
                n.record_attempt(OUTCOME_RETAINED, trial_idx=k, condition="C",
                                 commanded=[float(v) for v in act], apply_ok=True)
            else:
                n.record_attempt("marker_lost", trial_idx=k, condition="C")
        valid, attempted, cap = fsm.collection_progress()
        check((valid, attempted) == (100, 180), "valid 100 / 시도 180", f"{valid}/{attempted}")
        dec, detail = fsm.session_stop_decision()
        check(dec == "incomplete_cap", "상한 소진 + valid 미달 → incomplete_cap", dec)
        check("180" in detail and "100" in detail, "판정 근거에 수치 포함", detail)
        # 표를 넘기는 draw 는 예외다 — 표를 늘려 다시 채우지 않는다
        try:
            n._action_schedule.draw(SCHED_LEN)
            over = False
        except IndexError:
            over = True
        check(over, "표 길이를 넘는 draw 는 IndexError (상한이 실재한다)")

    print("\n7) 엄격 seed — 강제변환 우회 없음 (결함 6)")
    with tempfile.TemporaryDirectory() as td:
        for bad in (True, 1.5, "7", None):
            nb = make_node(td, seed=bad)
            err = nb.ensure_collection_provenance()
            check(bool(err) and nb._action_schedule is None,
                  f"seed={bad!r} 거부", err[:40])
        ng = make_node(td, seed=SEED)
        check(ng.ensure_collection_provenance() == "" and
              ng.action_schedule_provenance()["seed"] == SEED, "정상 seed 만 통과")

    print("\n8) FSM·launcher·config 배선 지점 (정적)")
    fsm = open(os.path.join(PROJ, "payload_rl", "payload_rl", "stationary_fsm.py")).read()
    cal = open(os.path.join(PROJ, "payload_rl", "payload_rl", "sac_calibrator.py")).read()
    cfg = open(os.path.join(PROJ, "payload_rl", "config",
                            "sac_stationary_config.yaml")).read()
    check("ensure_collection_provenance()" in fsm, "start_session 이 provenance 를 세운다")
    check("self.node._attempt_open = True" in fsm, "_do_decide 가 attempt 를 연다")
    check("check_commanded_action(" in fsm, "_do_decide 가 명령 델타를 대조한다")
    # import 1회 + 기록 3곳(fall / penalty / 정상 _do_measure) = 4
    n_ret = fsm.count("OUTCOME_RETAINED")
    check(n_ret == 4, "보존 기록이 buffer push 세 경로(정상·penalty·fall)에 있다", str(n_ret))
    check("_censor_and_return(" in fsm and fsm.count("_censor_and_return(") >= 13,
          "폐기 경로가 사유와 함께 원장에 남는다", str(fsm.count("_censor_and_return(")))
    check("unmapped_exit_path" in fsm, "미사상 종료 경로 알람이 있다")
    check('"action_draw_index"' in fsm and '"action_schedule"' in fsm,
          "세션 상태가 draw 위치·표 provenance 를 저장한다")
    check("self._action_schedule.draw(self._action_draw_index" in cal,
          "warmup 행동이 표에서 나온다 (전역 np.random 아님)")
    check("ss_action_seed" in cfg and "ss_action_schedule_len: 180" in cfg,
          "config 에 seed(-1 기본)·표 길이 180")
    check("ss_action_seed: -1" in cfg, "seed 기본값은 -1(미지정) 이다")
    # 2026-08-25 결함 3·4·5 정적 확인
    check(cal.index("ensure_collection_provenance()") < cal.index("StationarySession(self)"),
          "생성자가 provenance 를 load_session_state 보다 먼저 세운다 (실제 순서)")
    check("validate_seed(raw)" in cal and "seed = int(self._p(" not in cal,
          "노드가 raw 값을 validate_seed 로 넘긴다 (int() 강제변환 없음)")
    check(fsm.count("_close_attempt_if_open(") >= 4,
          "post-action 종료 경로가 종료 지점에서 닫힌다", str(fsm.count("_close_attempt_if_open(")))
    for reason in ("marker_lost", "emergency_abort", "user_discard", "low_frames_forward"):
        check(f'"{reason}"' in fsm, f"종료 경로 사유 {reason} 사상")
    # 2026-08-25 18:0x 결함 3 반영 — 정상 크래시 창은 복구하고, 유실·누락만 fail-closed 다.
    # (동작 검증은 `test_r120_session_lifecycle.py` 의 크래시 창 매트릭스가 한다.)
    check("세션 상태가 원장보다 앞선다" in fsm and "원장에 빠진 draw" in fsm,
          "복원은 원장을 진실원으로 삼고 유실·누락만 fail-closed")
    # 2026-08-25 18:2x F3 — 회전을 제거했다. force_new 는 원장이 있으면 항상 거부다.
    check("force_new_with_ledger" in fsm and "새 results_dir" in fsm,
          "force_new 는 원장이 있으면 거부하고 새 results_dir 를 요구한다")
    check("rotate_collection_ledger" not in fsm and "rotate_collection_ledger" not in cal,
          "회전 경로는 제거됐다 (buffer·stats·checkpoint 혼합 위험)")
    check("begin_attempt(" in fsm and "record_pending" in cal,
          "적용 전에 pending 을 남긴다 (F1)")
    check("incomplete_for_training" in fsm and "session_verdict.json" in fsm,
          "세션 처분(학습 부적격)을 파일로 남긴다")
    lch = open(os.path.join(PROJ, "scripts", "s2_collect_sitea_r120.sh")).read()
    check("APPROVED_SEED=20260826" in lch, "launcher 가 승인 seed 를 고정한다")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_r120_collection_wiring")
    sys.exit(main())
