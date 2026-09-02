#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""세션 재개 / trial 폐기 / 노드 재시작 복원 테스트 (ROS 없이).

`StationarySession` 을 실제로 import 하고 fake node 를 붙인다(rclpy 없이도 import 된다).
검증 대상:
  1. 중단 후 [f] → 스케줄 위치를 **유지**하고 재개 (예전에는 0 으로 리셋됐다 = 블록 균형 파괴)
  2. force_new → 위치를 버리고 1번부터
  3. 끝난 세션에서 [f] → 재개가 아니라 새 세션
  4. discard_current_trial → 스케줄 미소비, WAIT_RETURN, stats 1행, buffer 미기록
  5. 노드 재시작: 상태 파일 저장 → 새 인스턴스가 위치·trial_uid 복원
  6. 상태 파일의 schedule 이 현재와 다르면 복원하지 않음 / done=true 면 복원하지 않음

사용: PYTHONPATH=<repo>/payload_rl python3 tools/tests/test_session_state.py
     (스크립트가 알아서 경로를 잡으므로 그냥 python3 tools/tests/test_session_state.py 로도 된다)
"""
import os
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir, "payload_rl")))

import numpy as np  # noqa: E402

from payload_rl.stationary_fsm import (  # noqa: E402
    StationarySession, SS_IDLE, SS_STANDSTILL, SS_WAIT_RETURN, SS_DONE)

SCHED = "B,A,C,C,B,A,A,C,B"        # 3블록 × 3조건
OFFS_A = [0.0, 0.0, 8.0]
OFFS_B = [0.0, -0.03, 9.0]


class FakeLogger:
    def info(self, m): pass
    def warn(self, m): pass
    def error(self, m): pass
    def debug(self, m): pass


class FakeTracker:
    def __init__(self): self.n_stop = 0
    def reset_for_new_episode(self, episode_id): pass
    def start_collecting(self, phase): pass
    def stop_collecting(self): self.n_stop += 1; return (None, None, 0)
    def get_reference_init_frames(self): return 99
    def finalize_reference_line(self): return True
    def flush_frame_log(self, path, append=True): return 0


class FakeNode:
    # 2026-08-25 배선: 노드가 시행별 검열 원장을 기록한다.
    #   이 fake 는 호출만 모아둔다 (원장 파일은 쓰지 않는다).
    def record_attempt(self, outcome, *, trial_idx=0, condition=None,
                       commanded=None, apply_ok=None, note=""):
        self.attempts = getattr(self, "attempts", [])
        self.attempts.append((outcome, trial_idx, note))

    def ensure_collection_provenance(self):
        return ""

    def action_schedule_provenance(self):
        return {}

    """StationarySession 이 요구하는 hook 만 구현한 가짜 노드."""

    def __init__(self, tmpdir, params=None):
        self.params = {
            "results_dir": tmpdir,
            "ss_eval_schedule": SCHED,
            "ss_expc_protocol": "",
            "ss_eval_condition": "",
            "ss_eval_offsets_a": OFFS_A,
            "ss_eval_offsets_b": OFFS_B,
            "ss_warmup_trials": 0,
            "ss_n_trials": 90,
            "ss_reset_offset_each_trial": True,
            "ss_standstill_duration_sec": 4.0,
            "ss_standstill_sample_hz": 4.0,
            "ss_pre_standstill_settle_sec": 0.0,
            "ss_ref_refresh_sec": 4.0,
            "ss_ref_refresh_min_frames": 5,
            "ss_ref_discard_on_low": True,
            "ss_walk_settle_sec": 0.0,
            "ss_checkpoint_every_trials": 0,
            "init_offset_x": 0.0,
            "init_offset_y": -0.02,
            "payload_mass": 9.0,
            "eval_mode": True,
        }
        if params:
            self.params.update(params)
        self.marker_tracker = FakeTracker()
        self._trial_uid = 0
        self._offset_x, self._offset_y, self._payload_mass = 0.0, -0.02, 9.0
        self._episode_step = 0
        self._marker_frames_csv = os.path.join(tmpdir, "frames.csv")
        self._ts = "20260729_000000"
        self.events = []
        self.stats_rows = []
        self.buffer_pushes = 0
        self._logger = FakeLogger()
        self.timers = []

    # hooks
    def _p(self, name): return self.params[name]
    def get_logger(self): return self._logger
    def _log_event(self, tag, msg="", **kw): self.events.append((tag, msg))
    def _apply_offset(self, ox, oy, m): return True
    def _apply_action(self, a): return True
    def _stop_twist(self): pass
    def _start_twist(self, v): pass
    def _ensure_walk_mode(self): pass
    def _check_safety(self): return None
    def _rosbag_alive(self): return True
    def _reset_stationary_trajectory_viz(self): pass
    def _select_action(self, s): return np.zeros(3, dtype=np.float32)
    def _do_sac_updates(self): pass
    def _save_checkpoint(self): pass
    def _write_stats(self, reason, ep_reward, d_mean, d_max, **kw):
        self.stats_rows.append(dict(reason=reason, **kw))

    def create_timer(self, period, cb):
        t = object()
        self.timers.append(t)
        return t

    def destroy_timer(self, t):
        if t in self.timers:
            self.timers.remove(t)


def make(tmpdir, params=None):
    node = FakeNode(tmpdir, params)
    return StationarySession(node), node


fails = []


def check(name, cond, extra=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else f"  <- {extra}"))
    if not cond:
        fails.append(name)


def advance_trials(fsm, n):
    """n 개 trial 을 '측정 성공' 으로 소비한다 (standstill/forward 는 건너뛴다)."""
    for _ in range(n):
        fsm._sched_pos += 1
        fsm.save_session_state()
        fsm._trial_idx = fsm._trial_idx        # 그대로
        fsm._state = SS_WAIT_RETURN


with tempfile.TemporaryDirectory() as tmp:
    # ── 1. 중단 후 재개: 스케줄 위치 유지 ──
    print("1) 중단 후 [f] → 스케줄 위치 유지")
    fsm, node = make(tmp)
    fsm.start_session(90)
    check("첫 trial 진입", fsm._trial_idx == 1, fsm._trial_idx)
    check("첫 조건은 스케줄 1번(B)", fsm._condition == "B", fsm._condition)
    # 4 trial 을 소비한 상태를 만든다
    fsm._sched_pos = 4
    fsm._trial_idx = 4
    fsm.abort()                        # [s] — state 는 IDLE 로
    check("abort 후 IDLE", fsm.state == SS_IDLE, fsm.state)
    check("abort 는 스케줄을 건드리지 않음", fsm._sched_pos == 4, fsm._sched_pos)
    fsm.start_session(90)              # [f]
    check("재개: 위치 유지", fsm._sched_pos == 4, fsm._sched_pos)
    check("재개: trial 번호 이어짐", fsm._trial_idx == 5, fsm._trial_idx)
    check("재개: 5번째 조건(B)", fsm._condition == SCHED.split(",")[4], fsm._condition)
    check("재개: 블록 2", fsm._block_idx == 2, fsm._block_idx)
    check("SS_SESSION_RESUME 이벤트",
          any(e[0] == "SS_SESSION_RESUME" for e in node.events), node.events)
    check("SESSION_START 는 한 번만",
          sum(1 for e in node.events if e[0] == "SS_SESSION_START") == 1,
          [e[0] for e in node.events])

    # ── 2. force_new: 위치 버림 ──
    print("2) force_new → 1번부터 다시")
    fsm._sched_pos, fsm._trial_idx = 7, 7
    fsm._state = SS_IDLE
    fsm.start_session(90, force_new=True)
    check("위치 리셋", fsm._sched_pos == 0, fsm._sched_pos)
    check("trial 번호 리셋", fsm._trial_idx == 1, fsm._trial_idx)
    check("조건이 1번 칸(B)", fsm._condition == "B", fsm._condition)
    check("SS_SESSION_RESET 이벤트",
          any(e[0] == "SS_SESSION_RESET" for e in node.events), node.events)

    # ── 3. 끝난 세션에서 [f] → 새 세션 ──
    print("3) 스케줄 소진 후 [f] → 재개가 아니라 새 세션")
    fsm, node = make(tmp)
    fsm.start_session(90)
    fsm._sched_pos = len(SCHED.split(","))
    fsm._trial_idx = 9
    fsm._state = SS_IDLE
    n_resume_before = sum(1 for e in node.events if e[0] == "SS_SESSION_RESUME")
    fsm.start_session(90)
    check("위치 리셋됨", fsm._sched_pos == 0, fsm._sched_pos)
    check("재개 이벤트 없음",
          sum(1 for e in node.events if e[0] == "SS_SESSION_RESUME") == n_resume_before)

    # ── 4. trial 폐기 ──
    print("4) discard_current_trial → 스케줄 미소비 + stats 1행")
    fsm, node = make(tmp)
    fsm.start_session(90)
    fsm._state = SS_STANDSTILL          # standstill 중이라고 가정
    pos_before, uid_before = fsm._sched_pos, node._trial_uid
    n_rows = len(node.stats_rows)
    msg = fsm.discard_current_trial()
    check("WAIT_RETURN 으로 감", fsm.state == SS_WAIT_RETURN, fsm.state)
    check("스케줄 미소비", fsm._sched_pos == pos_before, fsm._sched_pos)
    check("stats 1행 추가", len(node.stats_rows) == n_rows + 1, len(node.stats_rows))
    row = node.stats_rows[-1]
    check("reason=user_discard_*", str(row["reason"]).startswith("user_discard"), row["reason"])
    check("조건 라벨 기록", row.get("condition") == "B", row.get("condition"))
    check("uid 기록", row.get("trial_uid") == uid_before, row.get("trial_uid"))
    check("buffer 미기록", node.buffer_pushes == 0)
    check("SS_TRIAL_DISCARD 이벤트",
          any(e[0] == "SS_TRIAL_DISCARD" for e in node.events), node.events)
    check("반환 메시지에 위치 포함", "스케줄" in msg, msg)
    # 재시행하면 같은 조건이 다시 나온다
    fsm.start_session(90)
    check("같은 조건 재시행", fsm._condition == "B", fsm._condition)

    print("4b) 진행 중이 아닐 때 discard → 무시")
    fsm._state = SS_IDLE
    msg = fsm.discard_current_trial()
    check("무시 메시지", "없다" in msg, msg)

    # ── 5. 노드 재시작 복원 ──
    print("5) 노드 재시작 → 위치·trial_uid 복원")
    fsm, node = make(tmp)
    fsm.start_session(90)
    for _ in range(5):                  # 5 trial 진행한 척
        fsm._sched_pos += 1
        node._trial_uid += 1
        fsm._trial_idx += 1
    fsm.save_session_state()
    check("상태 파일 생성",
          os.path.exists(os.path.join(tmp, "stationary_session_state.json")))

    fsm2, node2 = make(tmp)             # 새 프로세스 시뮬레이션
    check("복원 전 위치 0", fsm2._sched_pos == 0)
    fsm2.load_session_state()
    check("스케줄 위치 복원", fsm2._sched_pos == fsm._sched_pos, fsm2._sched_pos)
    check("trial 번호 복원", fsm2._trial_idx == fsm._trial_idx, fsm2._trial_idx)
    check("trial_uid 복원 (로그 조인 키)",
          node2._trial_uid == node._trial_uid, node2._trial_uid)
    check("자동 진행하지 않음 (IDLE)", fsm2.state == SS_IDLE, fsm2.state)
    fsm2.start_session(90)
    check("[f] 로 재개", fsm2._trial_idx == fsm._trial_idx + 1, fsm2._trial_idx)
    check("이어지는 조건이 맞음",
          fsm2._condition == SCHED.split(",")[fsm._sched_pos % 9], fsm2._condition)

    # ── 5b. warm-up: A,B,C 순환 + 스케줄 미소비 ──
    print("5b) warm-up 5 trial → A,B,C,A,B 순환, 스케줄 미소비")
    fsm, node = make(tmp, params={"ss_warmup_trials": 5})
    seen = []
    fsm.start_session(90)
    for _ in range(5):
        seen.append((fsm._trial_idx, fsm._condition, fsm._is_warmup, fsm._block_idx))
        if fsm._trial_idx >= 5:
            break
        fsm._state = SS_WAIT_RETURN     # 측정 성공 없이 다음 trial (스케줄 미소비)
        fsm._begin_next_trial()
    check("warm-up 조건 순환", [c for _, c, _, _ in seen] == ["A", "B", "C", "A", "B"],
          [c for _, c, _, _ in seen])
    check("전부 warmup 표시", all(w for _, _, w, _ in seen), seen)
    check("warm-up 은 block_idx=-1", all(b == -1 for _, _, _, b in seen), seen)
    check("warm-up 이 스케줄을 소비하지 않음", fsm._sched_pos == 0, fsm._sched_pos)
    # 6번째 trial 부터 본 세션 — 스케줄 1번 칸(B)
    fsm._state = SS_WAIT_RETURN
    fsm._begin_next_trial()
    check("6번째부터 본 세션", fsm._is_warmup is False, fsm._is_warmup)
    check("스케줄 1번 칸부터(B)", fsm._condition == "B", fsm._condition)
    check("블록 1", fsm._block_idx == 1, fsm._block_idx)

    print("5c) 조건 모드 off 면 warm-up 도 라벨 없음 (기존 동작)")
    fsm, node = make(tmp, params={"ss_warmup_trials": 5, "ss_eval_schedule": ""})
    fsm.start_session(90)
    check("라벨 빈 값", fsm._condition == "", repr(fsm._condition))
    check("warmup 표시는 유지", fsm._is_warmup is True)

    # ── 6. 복원하지 않는 경우 ──
    print("6) 스케줄 불일치 / 완료된 세션 → 복원 안 함")
    fsm3, node3 = make(tmp, params={"ss_eval_schedule": "A,B,C"})
    fsm3.load_session_state()
    check("스케줄 다르면 무시", fsm3._sched_pos == 0, fsm3._sched_pos)

    fsm.save_session_state(done=True)
    fsm4, node4 = make(tmp)
    fsm4.load_session_state()
    check("done=true 면 무시", fsm4._sched_pos == 0, fsm4._sched_pos)

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("모든 검증 통과")
