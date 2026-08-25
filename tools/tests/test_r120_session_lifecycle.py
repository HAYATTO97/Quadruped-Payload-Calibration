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

from payload_rl.collection_integrity import OUTCOME_RETAINED  # noqa: E402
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
    rotate_collection_ledger = SACCalibratorNode.rotate_collection_ledger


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


def params(tmp, *, seed=SEED, warmup=120, trials=120, rotate=False):
    return {
        "warmup_steps": warmup, "ss_n_trials": trials,
        "ss_action_seed": seed, "ss_action_schedule_len": SCHED_LEN,
        "ss_censor_ledger_path": os.path.join(tmp, "censor_ledger.jsonl"),
        "ss_rotate_ledger_on_new": rotate,
        "results_dir": tmp,
        "ss_delta_x_range": 0.04, "ss_delta_y_range": 0.06, "ss_delta_mass_range": 2.0,
        "ss_ref_refresh_sec": 4.0, "ss_eval_schedule": "", "ss_warmup_trials": 0,
        "ss_melon_schedule_path": "",
    }


def run_trials(node, fsm, n_retained, n_censored, start_trial=0):
    """실제 record_attempt 로 시행을 쌓는다 (표에서 draw)."""
    k = start_trial
    for _ in range(n_retained):
        act = node._action_schedule.draw(node._action_draw_index)
        node._prev_action = act
        node._attempt_open = True
        node.record_attempt(OUTCOME_RETAINED, trial_idx=k, condition="C",
                            commanded=[float(v) for v in act], apply_ok=True)
        fsm._trial_idx = k + 1
        k += 1
    for _ in range(n_censored):
        act = node._action_schedule.draw(node._action_draw_index)
        node._prev_action = act
        node._attempt_open = True
        node.record_attempt("low_frames_forward", trial_idx=k, condition="C")
        fsm._trial_idx = k + 1
        k += 1
    return k


def main() -> int:
    print("1) 레거시 회귀 — 표 없는 세션은 trial 수로 끝난다 (결함 1)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td, seed=-1, warmup=32, trials=100))
        check(n.ensure_collection_provenance() == "", "정책 세션은 provenance 통과")
        check(n._action_schedule is None and n._censor_ledger is not None,
              "표는 없고 원장 객체는 있다 (이 조합이 회귀의 원인이었다)")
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

    print("\n3) 크래시 창 매트릭스 (결함 3)")
    cases = [
        ("record 뒤 저장 (state == ledger_next)", 0, False, True),
        ("record 전 저장 (state == ledger_next−1)", 1, False, True),
        ("상태가 원장보다 앞선다 (유실)", -1, False, False),
        ("원장에 빠진 draw", 0, True, False),
    ]
    for label, lag, make_gap, recoverable in cases:
        with tempfile.TemporaryDirectory() as td:
            n = LifeNode(params(td))
            n.ensure_collection_provenance()
            fsm = LifeFSM(n)
            run_trials(n, fsm, 5, 0)
            led_next = n._action_draw_index                 # 5
            fsm.save_session_state()
            # 상태 파일의 draw index 를 조작해 크래시 창을 만든다
            path = fsm._session_state_path()
            data = json.load(open(path))
            data["action_draw_index"] = led_next - lag if lag >= 0 else led_next + 1
            json.dump(data, open(path, "w"))
            if make_gap:                                     # 원장 중간 행 삭제
                lp = n._p("ss_censor_ledger_path")
                rows = open(lp).readlines()
                open(lp, "w").writelines(rows[:2] + rows[3:])
            m = LifeNode(params(td))
            m.ensure_collection_provenance()                 # 생성자 순서(먼저 provenance)
            mf = LifeFSM(m)
            mf.load_session_state()
            if recoverable:
                check(not m._collection_fatal and m._action_draw_index == led_next,
                      f"{label} → 복구 (draw {led_next})",
                      f"fatal={m._collection_fatal[:24]} draw={m._action_draw_index}")
                nxt = m._action_schedule.draw(m._action_draw_index)
                m._prev_action = nxt
                m._attempt_open = True
                m.record_attempt(OUTCOME_RETAINED, trial_idx=99, condition="C",
                                 commanded=[float(v) for v in nxt], apply_ok=True)
                d = m._censor_ledger.to_dict()
                check(d["draw_index_contiguous"] and d["n_attempted"] == 6,
                      f"{label} → 중복·누락 없이 이어진다", str(d["n_attempted"]))
            else:
                check(bool(m._collection_fatal),
                      f"{label} → fail-closed (fatal)", m._collection_fatal[:40])
                mf2 = LifeFSM(m)
                check(mf2.session_stop_decision()[0] == "incomplete_integrity",
                      f"{label} → 세션 중단 판정")

    print("\n4) force_new (결함 4)")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td))
        n.ensure_collection_provenance()
        fsm = LifeFSM(n)
        run_trials(n, fsm, 3, 1)
        n.events.clear()
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=True)
        check(fsm.began == 0, "원장이 비어 있지 않으면 force_new 를 거부한다")
        check(any(t == "SS_SESSION_REFUSED" for t, _ in n.events), "거부를 기록한다")
        check(n._censor_ledger.n_attempted == 4, "원장을 지우지 않는다")
    with tempfile.TemporaryDirectory() as td:
        n = LifeNode(params(td, rotate=True))
        n.ensure_collection_provenance()
        fsm = LifeFSM(n)
        run_trials(n, fsm, 3, 1)
        lp = n._p("ss_censor_ledger_path")
        fsm._state = SS_IDLE
        fsm.start_session(120, force_new=True)
        check(fsm.began == 1, "명시 회전에서는 새 세션이 시작된다")
        check(os.path.exists(lp + ".rotated.0"), "이전 원장을 비파괴 보관한다")
        check(n._censor_ledger.n_attempted == 0 and n._action_draw_index == 0,
              "새 원장·draw 0 으로 시작한다",
              f"{n._censor_ledger.n_attempted}/{n._action_draw_index}")
        check(LifeFSM(n, session_trials=120).session_stop_decision()[0] == "continue",
              "회전 후 즉시 완료되지 않는다")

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
