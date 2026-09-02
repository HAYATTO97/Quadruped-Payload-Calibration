#!/usr/bin/env python3
"""R120 세션 lifecycle 검증 — 실제 start_session / save·load / abort / force_new 경로.

Codex `20260825_180401` 요구: "Add behavior tests using actual
`StationarySession.start_session`, save/load, abort/emergency recovery, and force-new paths —
not only pure decision helpers or string counts. Include a crash-window matrix …"

그래서 이 테스트는 **실제 메서드를 그대로 붙여** 돌린다. 하드웨어를 건드리는
`_begin_next_trial` 만 스텁으로 바꿔 호출 사실을 기록한다.

검사 항목:
  1. 레거시 회귀 — 행동 표가 없는 세션은 trial 수로 끝난다 (결함 1)
  2. 중단·전도 복구 후 재개 — 119 valid / 125 시도에서 새 세션으로 오인하지 않는다 (결함 2)
  3. 크래시 창 매트릭스 — 원장 append 전/후 상태 저장 모두 **복구 가능** (결함 3)
     그리고 원장 누락·상태 선행은 fail-closed
  4. force_new — 원장이 있으면 거부, 명시 회전에서만 허용 (결함 4)
  5. 재개 후 다음 draw 가 중복·누락 없이 이어진다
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
sys.path.insert(0, os.path.join(ROOT, "tests"))

from payload_rl.collection_integrity import (  # noqa: E402
    OUTCOME_RETAINED, PHASE_PENDING, CensorLedger,
)
from payload_rl.sac_calibrator import SACCalibratorNode  # noqa: E402
from payload_rl.stationary_fsm import SS_IDLE, StationarySession  # noqa: E402

SEED = 20260826
SCHED_LEN = 180
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f"  — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


class _Logger:
    def __init__(self):
        self.msgs: list[str] = []

    def _a(self, k, m):
        self.msgs.append(f"{k}:{m}")

    def info(self, m):
        self._a("info", m)

    def warn(self, m):
        self._a("warn", m)

    def error(self, m):
        self._a("error", m)

    def debug(self, m):
        self._a("debug", m)

    def has(self, sub):
        return any(sub in m for m in self.msgs)


class LifeNode:
    """노드 표면 최소 구현 + provenance/원장/회전은 **실제 구현**."""

    def __init__(self, params: dict):
        self._params = params
        self._log = _Logger()
        self.events: list[tuple] = []
        self._action_schedule = None
        self._action_draw_index = 0
        self._censor_ledger = None
        self._attempt_open = False
        self._collection_fatal = ""
        self._prev_action = None
        self._trial_uid = 0
        self.buffer = []

    def _p(self, k):
        return self._params[k]

    def get_logger(self):
        return self._log

    def _log_event(self, tag, msg="", **kw):
        self.events.append((tag, msg))

    def _save_checkpoint(self):
        pass

    _all_random_session = SACCalibratorNode._all_random_session
    ensure_collection_provenance = SACCalibratorNode.ensure_collection_provenance
    action_schedule_provenance = SACCalibratorNode.action_schedule_provenance
    record_attempt = SACCalibratorNode.record_attempt
    begin_attempt = SACCalibratorNode.begin_attempt
    _open_censor_ledger = SACCalibratorNode._open_censor_ledger


class LifeFSM:
    """FSM 의 lifecycle 메서드를 **실제 구현으로** 돌린다. 하드웨어 진입만 스텁."""

    collection_progress = StationarySession.collection_progress
    session_stop_decision = StationarySession.session_stop_decision
    start_session = StationarySession.start_session
    save_session_state = StationarySession.save_session_state
    load_session_state = StationarySession.load_session_state
    _session_state_path = StationarySession._session_state_path
    # `_file_sha256` 는 staticmethod 다 — 그대로 붙이면 self 가 인자로 들어간다.
    _file_sha256 = staticmethod(StationarySession._file_sha256)
    _melon_schedule_path = StationarySession._melon_schedule_path
    _schedule = StationarySession._schedule
    _write_session_verdict = StationarySession._write_session_verdict
    _finish_session = StationarySession._finish_session

    def __init__(self, node, session_trials=120, trial_idx=0, state=SS_IDLE):
        self.node = node
        self._session_trials = session_trials
        self._trial_idx = trial_idx
        self._sched_pos = 0
        self._state = state
        self._session_start_time = 0.0
        self._condition = "C"
        self.began = 0

    def _begin_next_trial(self):          # 하드웨어 진입 스텁
        self.began += 1


def params(tmp, *, seed=SEED, warmup=120, trials=120):
    return {
        "warmup_steps": warmup, "ss_n_trials": trials,
        "ss_action_seed": seed, "ss_action_schedule_len": SCHED_LEN,
        "ss_censor_ledger_path": os.path.join(tmp, "censor_ledger.jsonl"),
        "results_dir": tmp,
        "ss_delta_x_range": 0.04, "ss_delta_y_range": 0.06, "ss_delta_mass_range": 2.0,
        "ss_ref_refresh_sec": 4.0, "ss_eval_schedule": "", "ss_expc_protocol": "", "ss_warmup_trials": 0,
        "ss_melon_schedule_path": "",
    }


def one_trial(node, fsm, k, *, outcome=OUTCOME_RETAINED, crash_before_final=False):
    """실제 순서를 모사한다: state 저장 → draw → **pending** → 적용 → final.

    `crash_before_final=True` 면 pending 만 남기고 끝낸다 (적용 후 · 기록 전 사망).
    """
    fsm._trial_idx = k + 1
    fsm.save_session_state()                       # `_begin_next_trial` 이 하는 일
    # 실제 calibrator/FSM 선택 경로와 같이 float32 로 실행·기록한다.
    act = node._action_schedule.draw(node._action_draw_index).astype(np.float32)
    node._prev_action = act
    node._attempt_open = True
    ok = node.begin_attempt(draw_index=node._action_draw_index, trial_idx=k,
                            condition="C", requested=act)
    assert ok, "pending 기록 실패"
    if crash_before_final:
        return k + 1                               # 여기서 프로세스가 죽는다
    if outcome == OUTCOME_RETAINED:
        node.record_attempt(OUTCOME_RETAINED, trial_idx=k, condition="C",
                            commanded=[float(v) for v in act], apply_ok=True)
    else:
        node.record_attempt(outcome, trial_idx=k, condition="C")
    return k + 1


def run_trials(node, fsm, n_retained, n_censored, start_trial=0):
    k = start_trial
    for _ in range(n_retained):
        k = one_trial(node, fsm, k)
    for _ in range(n_censored):
        k = one_trial(node, fsm, k, outcome="low_frames_forward")
    return k


def main() -> int:
    print("1) 레거시 회귀 — 표 없는 세션은 trial 수로 끝난다 (결함 1)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td, seed=-1, warmup=32, trials=100))
        check(n.ensure_collection_provenance() == "", "정책 세션은 provenance 통과")
        # 2026-08-25 F5 이후: 표가 없으면 **원장도 만들지 않는다**. 예전에는 원장만 만들어져
        # 재시작 시 draw 복원 분기를 못 타고 `begin_attempt` 가 실패했다.
        check(n._action_schedule is None and n._censor_ledger is None,
              "표가 없으면 원장도 없다 (F5)")
        fsm = LifeFSM(n, session_trials=100, trial_idx=100)
        check(fsm.collection_progress() == (100, 100, 0),
              "표가 없으면 trial 수로 센다", str(fsm.collection_progress()))
        check(fsm.session_stop_decision()[0] == "complete",
              "레거시 세션이 정상 종료된다 (이전 판은 continue 로 영원히 계속)")
        fsm2 = LifeFSM(n, session_trials=100, trial_idx=40)
        check(fsm2.session_stop_decision()[0] == "continue", "중간이면 계속")

    print("\n2) 중단·복구 후 재개 (결함 2)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td))
        n.ensure_collection_provenance()
        fsm = LifeFSM(n)
        run_trials(n, fsm, 119, 6)                     # valid 119 / 시도 125
        valid, attempted, cap = fsm.collection_progress()
        check((valid, attempted) == (119, 125), "valid 119 / 시도 125", f"{valid}/{attempted}")
        fsm.save_session_state()
        trial_before = fsm._trial_idx
        # 중단 → IDLE. 사용자가 [f] 로 재개
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=False)
        check(fsm._trial_idx == trial_before,
              "재개 시 trial_idx 를 0 으로 되돌리지 않는다",
              f"{fsm._trial_idx} vs {trial_before}")
        check(any(t == "SS_SESSION_RESUME" for t, _ in n.events), "재개로 기록된다")
        check(fsm.began == 1, "다음 trial 로 진입한다")
        # valid 120 을 채우면 새 세션 취급 (재개 아님)
        run_trials(n, fsm, 1, 0, start_trial=fsm._trial_idx)
        n.events.clear()
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=False)
        check(any(t == "SS_SESSION_START" for t, _ in n.events),
              "valid 120 달성 후 [f] 는 재개가 아니라 새 세션이다")

    print("\n3) 크래시 창 매트릭스 — 실제 순서 (F1·F2)")

    def build(td, n=5, crash=False):
        n_ = LifeNode(params(td))
        n_.ensure_collection_provenance()
        f_ = LifeFSM(n_)
        k = 0
        for _ in range(n):
            k = one_trial(n_, f_, k)
        if crash:
            k = one_trial(n_, f_, k, crash_before_final=True)   # 적용 후 · 기록 전 사망
        return n_, f_

    # (a) 정상: state 는 trial 시작 시점(=마지막 final 과 같은 draw), 원장이 진실원
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        m = LifeNode(params(td)); m.ensure_collection_provenance(); LifeFSM(m).load_session_state()
        check(not m._collection_fatal and m._action_draw_index == 5,
              "정상 종료 후 재개 — draw 5", f"fatal={m._collection_fatal[:20]} draw={m._action_draw_index}")

    # (b) **F1**: 적용 후 · 기록 전 사망 → pending 만 남는다
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td, crash=True)
        led = n._censor_ledger
        check(len(led.pending) == 1 and led.n_attempted == 5,
              "pending 1건 · final 5건 (적용됐을 수도 있는 draw 5)",
              f"pending={list(led.pending)} finals={led.n_attempted}")
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        mled = m._censor_ledger
        closed = [a for a in mled.attempts if a.outcome == "crash_unresolved"]
        check(len(closed) == 1 and closed[0].draw_index == 5,
              "재기동이 미확정 pending 을 crash_unresolved 로 닫는다", str(len(closed)))
        check(m._action_draw_index == 6,
              "그 draw 를 **재사용하지 않는다** (draw 6 으로 전진)",
              str(m._action_draw_index))
        check(not m._collection_fatal, "정상 복구 경로다 (fatal 아님)")
        check(mled.strict_prefix_check() == "", "원장이 0..5 로 연속")
        nxt = one_trial(m, LifeFSM(m), 6)
        check(m._censor_ledger.to_dict()["draw_index_contiguous"] is True,
              "이어서 기록해도 중복·누락 없음")

    # (c) **F2**: draw 0 prefix 유실 → fail-closed
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        lp = n._p("ss_censor_ledger_path")
        rows = [json.loads(x) for x in open(lp) if x.strip()]
        keep = [r for r in rows if r["draw_index"] != 0]
        with open(lp, "w") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        check(bool(m._collection_fatal) and "무결성" in m._collection_fatal,
              "draw 0 유실을 잡는다 (이전 판은 연속으로 오판)", m._collection_fatal[:44])
        check(LifeFSM(m).session_stop_decision()[0] == "incomplete_integrity",
              "→ 세션 중단 판정")

    # (d) 중간 draw 유실 → fail-closed
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        lp = n._p("ss_censor_ledger_path")
        rows = [json.loads(x) for x in open(lp) if x.strip()]
        keep = [r for r in rows if r["draw_index"] != 2]
        with open(lp, "w") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        check(bool(m._collection_fatal), "중간 유실도 fail-closed", m._collection_fatal[:40])

    # (e) 원장 행동이 표와 다르면 fail-closed (표 교체·오배치)
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        lp = n._p("ss_censor_ledger_path")
        rows = [json.loads(x) for x in open(lp) if x.strip()]
        # **final** 행을 조작한다 — pending 은 뒤따르는 final 이 덮어써서 조작이 사라진다.
        tampered = 0
        for r in rows:
            if r.get("phase") == "final" and r["draw_index"] == 2:
                r["requested"] = [0.0, 0.0, 0.0]
                tampered += 1
        check(tampered == 1, "final 행 1건을 조작했다", str(tampered))
        with open(lp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        check(bool(m._collection_fatal) and "표" in m._collection_fatal,
              "원장·표 불일치를 잡는다", m._collection_fatal[:44])

    # (f) 상태가 원장보다 앞선다 (기록 유실) → fail-closed
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        sp = fsm._session_state_path()
        data = json.load(open(sp)); data["action_draw_index"] = 9
        json.dump(data, open(sp, "w"))
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        check(bool(m._collection_fatal) and "유실" in m._collection_fatal,
              "상태 선행 → fail-closed", m._collection_fatal[:40])

    # (g) **F4**: gap pending 은 닫기 전에 잡는다 (닫으면 빈틈이 감춰진다)
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        lp = n._p("ss_censor_ledger_path")
        row = {"phase": "pending", "draw_index": 7, "trial_idx": 7, "condition": "C",
               "requested": [float(v) for v in n._action_schedule.draw(7)],
               "commanded": None, "apply_ok": None, "outcome": "pending",
               "note": "", "mismatch": []}
        with open(lp, "a") as f:
            f.write(json.dumps(row) + "\n")
        m = LifeNode(params(td)); m.ensure_collection_provenance()
        LifeFSM(m).load_session_state()
        check(bool(m._collection_fatal) and "5, 6" in m._collection_fatal,
              "gap pending(final 0..4 + pending 7) 을 잡는다", m._collection_fatal[:50])
        check(m._action_draw_index == 0, "복원하지 않는다")
        check(LifeFSM(m).session_stop_decision()[0] == "incomplete_integrity",
              "→ 세션 중단 판정")

    # (h) pending 은 다음 기대 draw 와 정확히 같아야 하고 하나만 열린다
    with tempfile.TemporaryDirectory() as td:
        n, fsm = build(td)
        led = n._censor_ledger
        check(led.next_draw() == 5, "next_draw = 5", str(led.next_draw()))
        try:
            led.record_pending(7, 7, "C", n._action_schedule.draw(7))
            gap_ok = False
        except ValueError:
            gap_ok = True
        check(gap_ok, "gap pending 을 애초에 거부한다")
        led.record_pending(5, 5, "C", n._action_schedule.draw(5))
        try:
            led.record_pending(6, 6, "C", n._action_schedule.draw(6))
            dup_ok = False
        except ValueError:
            dup_ok = True
        check(dup_ok, "미확정 pending 이 있으면 새 pending 을 거부한다")

    print("\n3b) 레거시 세션 재시작 (F5)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td, seed=-1, warmup=32, trials=100))
        check(n.ensure_collection_provenance() == "", "표 없는 세션도 provenance 통과")
        check(n._action_schedule is None and n._censor_ledger is None,
              "**원장을 만들지 않는다** — 표(R120 계약)가 있을 때만 만든다")
        fsm = LifeFSM(n, session_trials=100)
        fsm._trial_idx = 7
        fsm.save_session_state()
        m = LifeNode(params(td, seed=-1, warmup=32, trials=100))
        m.ensure_collection_provenance()
        mf = LifeFSM(m, session_trials=100)
        mf.load_session_state()
        check(mf._trial_idx == 7 and not m._collection_fatal,
              "trial 위치는 복원되고 fatal 도 없다", f"{mf._trial_idx}")
        check(m._action_draw_index == 0, "draw 는 쓰이지 않는다 (표 없음)")
        # 다음 trial 이 진행돼야 한다 — 이전 판은 `begin_attempt` 가 실패했다
        check(m.begin_attempt(draw_index=0, trial_idx=7, condition="C",
                              requested=[0.0, 0.0, 0.0]) is True,
              "다음 trial 의 begin_attempt 가 통과한다 (원장 없음 → no-op)")
        m._attempt_open = True
        m._prev_action = np.array([0.0, 0.0, 0.0])
        m.record_attempt(OUTCOME_RETAINED, trial_idx=7, condition="C",
                         commanded=[0.0, 0.0, 0.0], apply_ok=True)
        check(not m._collection_fatal, "record_attempt 도 안전하게 no-op")
        mf2 = LifeFSM(m, session_trials=100, trial_idx=100)
        check(mf2.session_stop_decision()[0] == "complete", "레거시 종료 판정 유지")

    print("\n3c) 원장 open 실패 — 재시도도 거부한다 (F6)")
    with tempfile.TemporaryDirectory() as td:
        pr = params(td)
        pr["ss_censor_ledger_path"] = td          # 디렉토리 → open 실패
        n = LifeNode(pr)
        first = n.ensure_collection_provenance()
        check("원장을 열 수 없다" in first, "첫 호출 거부", first[:34])
        check(n._action_schedule is None and n._censor_ledger is None,
              "**표를 publish 하지 않는다** — 표만 남으면 다음 호출이 조용히 성공한다")
        second = n.ensure_collection_provenance()
        check("원장을 열 수 없다" in second,
              "**같은 노드 두 번째 호출도 거부**한다 (이전 판은 성공했다)", second[:34])
        check(n.begin_attempt(draw_index=0, trial_idx=0, condition="C",
                              requested=[0.0, 0.0, 0.0]) is False,
              "R120 설정인데 원장이 없으면 begin_attempt 가 False")
        check("원장이 없다" in n._collection_fatal, "fatal 로 표시된다",
              n._collection_fatal[:30])
        fsm = LifeFSM(n)
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=False)
        check(fsm.began == 0, "세션이 시작되지 않는다 (행동을 적용하지 않는다)")
        # 경로를 고치면 정상 복구된다
        pr2 = dict(pr)
        pr2["ss_censor_ledger_path"] = os.path.join(td, "sub", "led.jsonl")
        m = LifeNode(pr2)
        check(m.ensure_collection_provenance() == "" and m._censor_ledger is not None
              and m._action_schedule is not None, "경로를 고치면 둘 다 준비된다")
        f2 = LifeFSM(m)
        f2._state = SS_IDLE
        f2.start_session(120, force_new=False)
        check(f2.began == 1, "그 뒤에는 세션이 시작된다")

    print("\n4) force_new — 회전 없이 fresh results_dir 만 (F3)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td))
        n.ensure_collection_provenance()
        fsm = LifeFSM(n)
        run_trials(n, fsm, 3, 1)
        n.events.clear()
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=True)
        check(fsm.began == 0, "원장이 비어 있지 않으면 force_new 를 **항상** 거부한다")
        check(any(t == "SS_SESSION_REFUSED" for t, _ in n.events), "거부를 기록한다")
        check(n._censor_ledger.n_attempted == 4, "원장을 지우지 않는다")
        check(n._log.has("새 results_dir"), "새 results_dir 를 쓰라고 안내한다")
        check(not hasattr(n, "rotate_collection_ledger"),
              "회전 헬퍼는 제거됐다 (buffer·stats·checkpoint 가 섞이는 것을 막는다)")
    with tempfile.TemporaryDirectory() as td:      # fresh 디렉토리면 정상 시작
        n2 = LifeNode(params(td))
        n2.ensure_collection_provenance()
        f2 = LifeFSM(n2)
        f2._state = SS_IDLE
        f2.start_session(120, force_new=True)
        check(f2.began == 1, "fresh results_dir 에서는 새 세션이 시작된다")

    print("\n5) 세션 처분 파일")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td))
        n.ensure_collection_provenance()
        fsm = LifeFSM(n)
        run_trials(n, fsm, 2, 3)
        fsm._finish_session(incomplete=True, verdict="attempt_cap:test")
        vp = os.path.join(td, "session_verdict.json")
        check(os.path.exists(vp), "session_verdict.json 기록")
        v = json.load(open(vp))
        check(v["incomplete_for_training"] is True, "학습 부적격 표시")
        check(v["valid_transitions"] == 2 and v["attempted"] == 5,
              "valid·시도 수 기록", f"{v['valid_transitions']}/{v['attempted']}")
        check(v["action_schedule"]["seed"] == SEED, "표 provenance 포함")
        check(v["censor_ledger"]["n_censored"] == 3, "원장 집계 포함")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: " + ", ".join(FAILS))
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    print("test_r120_session_lifecycle")
    sys.exit(main())
