#!/usr/bin/env python3
"""탐색적 C 물리시험 계약 회귀 테스트 (사전등록 v3 §8-5).

정본: `results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md`
      sha256 `7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c`

여섯 가지를 고정한다. 하나라도 깨지면 세 팔이 같은 조건에서 비교되지 않는다.

  T1 세 팔 모두 **baseline `(0,0,8)`** 에서 standstill 을 관측한다 (Codex D2)
  T2 A1 만 정책을 호출하고 A2/A3 는 **동결된 고정 delta** 를 쓴다
  T3 A1 의 policy clip 은 **검열되지 않고 기록**된다 (Codex D3, v1 F2 회귀)
  T4 `expected_applied ↔ commanded` 불일치는 **fail-closed** 다
  T5 buffer·step 에 남는 행동이 raw 가 아니라 **실제 applied delta** 다 (Codex D4)
  T6 같은 cell 이 두 번 연속 검열되면 **블록을 중단하고 다음 블록으로** 간다

스케줄 생성기(`tools/make_exploratory_c_schedule.py`)의 동결 계약도 함께 본다.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.mdp import ACTION_DIM, make_stationary_mdp  # noqa: E402
from payload_rl import exploratory_c as EXPC  # noqa: E402
from payload_rl.stationary_fsm import (  # noqa: E402
    EXPLORATORY_C_ARMS, EXPLORATORY_C_FIXED_DELTA, StationarySession,
)

PY_BIN = sys.executable
SCHEDULE_TOOL = os.path.join(PROJ, "tools", "make_exploratory_c_schedule.py")
BASELINE = (0.0, 0.0, 8.0)


class _Logger:
    def __init__(self):
        self.lines: list[tuple[str, str]] = []

    def _add(self, level):
        def emit(message):
            self.lines.append((level, str(message)))
        return emit

    def __getattr__(self, name):
        if name in ("debug", "info", "warn", "warning", "error", "fatal"):
            return self._add(name)
        raise AttributeError(name)

    def text(self):
        return "\n".join(m for _, m in self.lines)


class _Node:
    """decide 경로가 실제로 만지는 것만 갖춘 최소 노드."""

    def __init__(self, *, commanded_override=None):
        self.logger = _Logger()
        self.events: list[tuple[str, str]] = []
        self.params = {
            "init_offset_x": BASELINE[0], "init_offset_y": BASELINE[1],
            "payload_mass": BASELINE[2],
            "ss_eval_offsets_a": [0.0, 0.0, 8.0],
            "ss_eval_offsets_b": [0.0, -0.028326, 8.0],
            "ss_cell_censor_limit": 2,
            "ss_contract_manifest_sha256": "ab" * 32,
            "ss_expc_protocol": "expc_c_v3",
            "ss_forward_distance_source": "marker",
            "max_d_lateral_m": 0.5,
            "ss_post_action_settle_sec": 0.0,
        }
        # R120 과 같은 행동 box 를 pin 한다 (사전등록 v3 §4)
        self.mdp = make_stationary_mdp(delta_xy_range=0.08, delta_x_range=0.04,
                                       delta_y_range=0.06, delta_mass_range=2.0,
                                       alpha=14.0, beta=0.5, soft_d_lateral_m=0.25,
                                       boundary_coeff=100.0)
        self._offset_x, self._offset_y, self._payload_mass = BASELINE
        self._attempt_open = False
        self._trial_uid = 1
        self._action_draw_index = 0
        self.begin_calls: list[dict] = []
        self.attempts: list[dict] = []
        self.policy_calls = 0
        self.stats_rows: list[dict] = []
        self.policy_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self.apply_ok = True
        self._commanded_override = commanded_override

    def _p(self, name):
        return self.params[name]

    def get_logger(self):
        return self.logger

    def _log_event(self, event, message, **_kw):
        self.events.append((event, str(message)))

    def _select_action(self, _state):
        self.policy_calls += 1
        return np.asarray(self.policy_action, dtype=np.float32)

    def begin_attempt(self, *, draw_index, trial_idx, condition=None, requested=None):
        self.begin_calls.append({"draw_index": draw_index, "trial_idx": trial_idx,
                                 "condition": condition,
                                 "requested": None if requested is None
                                 else [float(v) for v in requested]})
        return True

    def record_attempt(self, outcome, *, trial_idx, condition=None, commanded=None,
                       apply_ok=None, note=""):
        self.attempts.append({"outcome": outcome, "trial_idx": trial_idx,
                              "condition": condition, "note": note})
        self._attempt_open = False

    def _check_safety(self):
        return None                    # 기울기 이상 없음

    def _write_stats(self, reason, ep_reward, d_mean, d_max, **kw):
        self.stats_rows.append(dict(reason=reason, **kw))

    def _apply_action(self, action):
        dx, dy, dm = self.mdp.clip_action(
            float(action[0]), float(action[1]), float(action[2]),
            self._offset_x, self._offset_y, self._payload_mass)
        if self._commanded_override is not None:
            dx, dy, dm = self._commanded_override
        self._offset_x += dx
        self._offset_y += dy
        self._payload_mass += dm
        return bool(self.apply_ok)


def _session(cond, *, schedule=None, node=None):
    node = node or _Node()
    s = StationarySession.__new__(StationarySession)
    s.node = node
    s._condition = cond
    s._trial_idx = 1
    s._sched_pos = 0
    s._censor_streak = 0
    s._censor_streak_pos = -1
    s._prev_obs = np.zeros(4, dtype=np.float32)
    s._pre_trial_offset = BASELINE
    s._expected_applied = None
    s._clip_mask = (False, False, False)
    s._raw_action = None
    s._last_commanded = None
    s._last_apply_ok = None
    s._state = "SS_DECIDE"
    s.waits = 0
    s._to_wait_return = lambda: setattr(s, "waits", s.waits + 1)
    s._schedule = lambda: list(schedule if schedule is not None
                               else EXPC.SEQUENCE)
    s._block_aborts = []
    s.saves = 0
    # 이벤트 권위 협력자 — header 가 이미 쓰인 세션처럼 흉내낸다
    import tempfile
    s._state_dir = tempfile.mkdtemp(prefix="expc_test_")
    s._run_id = "run-1"
    s._segment_id = "seg-1"
    s._event_seq = 1
    s._segment_seq = 1
    s._event_trial_open = False
    s._event_pending_open = False
    s._block_idx = 1
    s._is_warmup = False
    s._ref_refreshed = False
    s._ref_n_frames = -1
    s._prev_raw_obs = None
    s._stats_metric_kwargs = lambda: {}
    s._finishes = []

    def _fake_finish(incomplete=False, verdict=""):
        s._finishes.append((bool(incomplete), verdict))
        s._session_terminal = True

    s._finish_session = _fake_finish

    def _save(done=False):
        # 실물 `save_session_state()` 와 같은 스키마로 쓴다 — 축약 스키마로 두면
        # round-trip 테스트가 `load_session_state()` 를 태우지 못한다(Codex F2).
        s.saves += 1
        d = getattr(s, "_state_dir", None)
        if d and os.path.isdir(d):
            with open(os.path.join(d, "state.json"), "w") as fh:
                json.dump({
                    "schedule": ",".join(s._schedule()),
                    "sched_pos": s._sched_pos,
                    "trial_idx": getattr(s, "_trial_idx", 0),
                    "trial_uid": int(getattr(node, "_trial_uid", 0)),
                    "session_trials": getattr(s, "_session_trials", 0) or 0,
                    "done": bool(done),
                    "updated_at": 0,
                    "melon_schedule_path": "",
                    "melon_schedule_sha256": "",
                    "action_draw_index": int(getattr(node, "_action_draw_index", 0)),
                    "action_schedule": {},
                    "censor_streak": s._censor_streak,
                    "censor_streak_pos": s._censor_streak_pos,
                    "block_aborts": list(s._block_aborts),
                }, fh)

    s.save_session_state = _save
    s._session_state_path = lambda: os.path.join(
        getattr(s, "_state_dir", "/nonexistent"), "state.json")
    s._to_forward = lambda *a, **k: None
    s.forwards = 0
    s._begin_forward = lambda: setattr(s, "forwards", s.forwards + 1)
    s._melon_trial_ack = None
    return s, node


# ─────────────────────────────────────────────────────────────────────── T1
def test_all_three_arms_start_from_baseline():
    """세 팔이 같은 baseline 에서 standstill 을 관측해야 공정한 비교다."""
    for arm in EXPLORATORY_C_ARMS:
        s, _node = _session(arm)
        assert s._condition_offsets(arm) == BASELINE, (
            f"{arm} 의 trial 시작 offset 이 baseline 이 아니다 — "
            "처치가 standstill 이전에 적용되면 팔마다 관측 상태가 달라진다")


# ─────────────────────────────────────────────────────────────────────── T2
def test_only_a1_calls_the_policy_and_fixed_arms_use_frozen_delta():
    s, _ = _session("A1")
    assert s._condition_uses_policy("A1") is True
    for arm in ("A2", "A3"):
        assert s._condition_uses_policy(arm) is False, (
            f"{arm} 에서 정책이 호출되면 고정 설계가 무너진다")
        delta = s._condition_action(arm)
        assert tuple(round(float(v), 6) for v in delta) == \
            tuple(round(v, 6) for v in EXPLORATORY_C_FIXED_DELTA[arm]), \
            f"{arm} 의 고정 delta 가 동결값과 다르다"
    # 블록 크기는 3팔 한 바퀴다
    assert s._schedule_block_size() == 3


# ─────────────────────────────────────────────────────────────────────── T3
def test_a1_policy_clip_is_recorded_not_censored():
    """v1 F2 / Codex D3 회귀 — clip 된 A1 trial 이 검열되면 estimand 가 바뀐다."""
    node = _Node()
    # 정책이 box(±0.04) 를 1.4 mm 넘는 dx 를 낸다 (실제 P72 최댓값과 같은 크기)
    node.policy_action = np.asarray([0.041397, -0.054261, -0.400786], dtype=np.float32)
    s, _ = _session("A1", node=node)

    s._do_decide()

    assert node.policy_calls == 1
    assert s._clip_mask[0] is True and not any(s._clip_mask[1:])
    assert [a["outcome"] for a in node.attempts] == [], "clip 이 검열됐다"
    assert any(e == "SS_POLICY_CLIP" for e, _ in node.events), "clip 이 기록되지 않았다"
    assert abs(float(s._expected_applied[0]) - 0.04) < 1e-9, "expected 가 box 값이 아니다"
    # 원장 note 에 4종 행동이 모두 들어간다
    note = s._action_provenance_note()
    for key in ("raw=", "expected=", "commanded=", "target=", "clip=x"):
        assert key in note, f"provenance note 에 {key} 가 없다: {note}"


def test_unexpected_clip_outside_allowed_arm_is_censored():
    """A2/A3·R120 에서 clip 이 걸리면 그대로 계약 위반이어야 한다."""
    node = _Node()
    s, _ = _session("C", node=node)
    s._condition = "C"
    node.policy_action = np.asarray([0.09, 0.0, 0.0], dtype=np.float32)   # box 밖

    s._do_decide()

    assert [a["outcome"] for a in node.attempts] == ["apply_action_failed"]
    assert any(e == "SS_COMMAND_MISMATCH" for e, _ in node.events)


# ─────────────────────────────────────────────────────────────────────── T4
def test_expected_vs_commanded_mismatch_is_fail_closed():
    """clip 이 아니라 **적용**이 어긋난 경우는 언제나 폐기다."""
    node = _Node(commanded_override=(0.0, 0.0, 0.0))   # 명령이 반영되지 않았다
    s, _ = _session("A2", node=node)

    s._do_decide()

    assert [a["outcome"] for a in node.attempts] == ["apply_action_failed"]
    assert "적용 계약 위반" in node.logger.text()


# ─────────────────────────────────────────────────────────────────────── T5
def test_buffer_action_is_the_applied_delta_not_raw():
    """Codex D4 — 하지 않은 행동에 보상이 붙으면 buffer 가 오염된다."""
    node = _Node()
    node.policy_action = np.asarray([0.041397, -0.054261, -0.400786], dtype=np.float32)
    s, _ = _session("A1", node=node)

    s._do_decide()

    assert abs(float(s._prev_action[0]) - 0.04) < 1e-9, \
        "buffer 에 raw(clip 전) 행동이 들어갔다"
    assert abs(float(s._raw_action[0]) - 0.041397) < 1e-6, "raw 기록이 사라졌다"
    # 원장 pending 에는 raw 가 남는다
    assert abs(node.begin_calls[0]["requested"][0] - 0.041397) < 1e-6

    # 고정 팔은 raw == applied 다
    node2 = _Node()
    s2, _ = _session("A2", node=node2)
    s2._do_decide()
    assert np.allclose(s2._prev_action, s2._raw_action)
    assert np.allclose(s2._prev_action, EXPLORATORY_C_FIXED_DELTA["A2"], atol=1e-6)


# ─────────────────────────────────────────────────────────────────────── T6
def test_two_consecutive_censors_abort_the_block(tmp_path):
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._sched_pos = 3          # 블록 2 의 첫 cell
    s._condition = EXPC.SEQUENCE[3]

    s._event_trial_open = True             # trial 이 열려 있는 상태의 검열
    s._censor_and_return("low_frames_forward")
    assert s._sched_pos == 3, "첫 검열에서 위치가 움직였다 (재시도해야 한다)"
    assert not any(e == "SS_BLOCK_ABORTED" for e, _ in node.events)

    s._event_trial_open = True             # 재시도 trial
    s._censor_and_return("low_frames_forward")
    assert s._sched_pos == 6, "두 번째 연속 검열 후 다음 블록으로 가지 않았다"
    assert any(e == "SS_BLOCK_ABORTED" for e, _ in node.events)
    assert s._censor_streak == 0, "블록 중단 후 streak 가 초기화되지 않았다"
    assert s.saves >= 1, "블록 중단 직후 세션 상태를 내구화하지 않았다"

    # durable 정본 (단일 이벤트 권위) — trial_final stay → abort_block 두 줄
    finals = [r for r in _read_events(s._state_dir)
              if r["kind"] == "trial_final"]
    assert [f["transition"] for f in finals] == ["stay", "abort_block"]
    assert finals[1]["sched_pos"] == 3 and finals[1]["next_pos"] == 6
    assert finals[1]["censor_streak_after"] == 2
    # 검열의 측정 증거 stats 행도 2행 남는다 (감사 결함 B 폐쇄)
    assert [r["reason"] for r in node.stats_rows] == ["low_frames_forward"] * 2
    # 현재 cell 은 시도됐고, 건너뛰는 것은 그 뒤 2개다 (3 으로 뭉치면 과대계상)
    assert s._block_aborts and s._block_aborts[0]["block"] == 2
    assert s._block_aborts[0]["attempts_on_cell"] == 2
    assert s._block_aborts[0]["unexecuted_cells"] == 2


def test_block_abort_at_last_cell_counts_zero_unexecuted(tmp_path):
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._sched_pos = 29                      # 마지막 블록의 마지막 cell
    s._condition = EXPC.SEQUENCE[29]
    s._censor_and_return("sensor_stall")
    s._censor_and_return("sensor_stall")
    assert s._block_aborts[0]["unexecuted_cells"] == 0
    assert s._sched_pos == 30


def test_first_censor_is_persisted_immediately(tmp_path):
    """Codex R1 — 첫 검열이 내구화되지 않으면 크래시로 재시도 제한이 늘어난다."""
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._sched_pos = 0

    s._censor_and_return("sensor_stall")

    assert s._censor_streak == 1 and s._censor_streak_pos == 0
    assert s.saves >= 1, "첫 검열 직후 세션 상태를 저장하지 않았다"


def test_final_append_failure_does_not_advance_accounting(tmp_path):
    """Codex R2 계승 — trial_final 을 못 쓰면 회계(위치·streak)를 진행시키지 않는다."""
    s, node = _session("A1")
    s._state_dir = "/nonexistent/dir"      # append 가 실패한다
    s._sched_pos = 3
    s._condition = EXPC.SEQUENCE[3]
    s._event_trial_open = True
    s._censor_and_return("sensor_stall")
    s._event_trial_open = True
    s._censor_and_return("sensor_stall")

    assert s._sched_pos == 3, "기록 실패인데 위치가 진행했다"
    assert s._censor_streak == 0, "기록 실패인데 streak 가 올라갔다"
    assert getattr(node, "_collection_fatal", ""), "치명 표시가 없다"
    assert s._block_aborts == [], "실패한 기록이 메모리에 남았다"


# ── F2 회귀 — 동결 시퀀스가 아니면 블록 정책이 꺼져야 한다 ──────────────────
def test_block_policy_requires_the_exact_frozen_sequence():
    frozen = list(EXPC.SEQUENCE)
    bad = {
        "축약(A1만)": ["A1"] * 30,
        "짧다": frozen[:27],
        "순서 뒤바뀜": frozen[1:] + frozen[:1],
        "한 칸 교체": frozen[:5] + ["A2"] + frozen[6:],
    }
    ok, _ = _session("A1", schedule=frozen)
    assert ok._block_policy_active() is True
    assert ok._schedule_block_size() == 3
    for label, sched in bad.items():
        s, node = _session("A1", schedule=sched)
        assert s._block_policy_active() is False, f"{label} 스케줄에서 정책이 켜졌다"
        s._sched_pos = 0
        for _ in range(4):
            s._censor_and_return("low_frames_forward")
        assert s._sched_pos == 0, f"{label} 에서 스케줄 위치가 건너뛰었다"
        assert not any(e == "SS_BLOCK_ABORTED" for e, _ in node.events)


def test_censor_streak_resets_on_a_different_cell(tmp_path):
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._sched_pos = 0
    s._censor_and_return("sensor_stall")
    s._sched_pos = 1                      # 다른 cell 로 이동했다면 streak 는 새로 센다
    s._censor_and_return("sensor_stall")
    assert s._sched_pos == 1, "서로 다른 cell 의 검열이 블록 중단을 유발했다"
    assert not any(e == "SS_BLOCK_ABORTED" for e, _ in node.events)


def test_block_policy_is_off_for_other_protocols():
    """R120·A/B/C 세션에서는 기존 동작(같은 cell 재시행)이 유지돼야 한다."""
    s, node = _session("C", schedule=["C"] * 10)
    for _ in range(5):
        s._censor_and_return("low_frames_forward")
    assert s._sched_pos == 0, "다른 프로토콜에서 스케줄 위치가 건너뛰었다"
    assert not any(e == "SS_BLOCK_ABORTED" for e, _ in node.events)


# ────────────────────────────────────────────────────── 스케줄 생성기 계약
def test_schedule_generator_matches_the_frozen_hash():
    r = subprocess.run([PY_BIN, SCHEDULE_TOOL], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "사전등록 동결값과 일치" in r.stdout
    assert "cb7f8b1019ef7733e8ca6b7a9177dc7aa5de849e812bf5b912b68555cc0d05ff" in r.stdout

    flat = subprocess.run([PY_BIN, SCHEDULE_TOOL, "--print-flat"],
                          capture_output=True, text=True)
    seq = flat.stdout.split()
    assert len(seq) == 30
    assert {a: seq.count(a) for a in EXPLORATORY_C_ARMS} == {a: 10 for a in EXPLORATORY_C_ARMS}
    # 블록마다 세 팔이 정확히 한 번씩
    for i in range(0, 30, 3):
        assert sorted(seq[i:i + 3]) == sorted(EXPLORATORY_C_ARMS)


def test_schedule_generator_writes_provenance():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "schedule.json")
        r = subprocess.run([PY_BIN, SCHEDULE_TOOL, "--out", out],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        doc = json.load(open(out))
        assert doc["seed"] == 20260901 and doc["n_blocks"] == 10
        assert doc["sequence_sha256"] == \
            "cb7f8b1019ef7733e8ca6b7a9177dc7aa5de849e812bf5b912b68555cc0d05ff"
        assert doc["prereg_sha256"] == \
            "7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c"
        assert len(doc["sequence"]) == 30
        assert not [f for f in os.listdir(td) if f.endswith(".tmp")]


# ── 블록 중단 회계의 round-trip — 이벤트 스트림이 정본이다 ──────────────────
def test_block_abort_stream_round_trips_through_resume(tmp_path):
    """abort_block final 뒤 state 저장 전에 죽어도 재생이 위치를 되살린다."""
    recs = _ev_stream(3)                       # 블록 1 완결 (pos 3)
    ev = recs[-1]["event_seq"]
    ident = {"sched_pos": 3, "block": 2, "arm": EXPC.SEQUENCE[3],
             "condition": EXPC.SEQUENCE[3]}

    def add(kind, uid, seq, **f):
        recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": "run-1",
                     "segment_id": "seg-1", "event_seq": seq, "segment_seq": seq,
                     "ts": 0.0, "trial_idx": uid, "trial_uid": uid, **ident, **f})

    add("trial_open", 4, ev + 1)
    add("trial_final", 4, ev + 2, reason_or_outcome="sensor_stall", adopted=False,
        transition="stay", next_pos=3, censor_streak_after=1, stats_written=True,
        phase="standstill", commanded=None, apply_ok=None)
    add("trial_open", 5, ev + 3)
    add("trial_final", 5, ev + 4, reason_or_outcome="sensor_stall", adopted=False,
        transition="abort_block", next_pos=6, censor_streak_after=2,
        stats_written=True, phase="standstill", commanded=None, apply_ok=None)
    _write_events(tmp_path, recs)

    # state 는 abort 직전(pos 3, streak 1)에 저장된 채 죽었다
    s, node = _frozen_load_session(tmp_path, _frozen_state(
        sched_pos=3, trial_idx=5, trial_uid=5, censor_streak=1,
        censor_streak_pos=3))
    s.load_session_state()

    assert not getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 6, "abort_block 재생이 위치를 되살리지 않았다"
    assert s._censor_streak == 0, "블록 중단 후 streak 는 0 이어야 한다"


# ── S1 회귀 — 오래된 정상 JSON 을 새 저장 성공으로 오판하지 않는다 ──────────
def test_stale_state_file_is_not_mistaken_for_a_successful_save(tmp_path):
    """Codex S1 주입 — 쓰기가 무동작이고 예전 파일이 남으면 예전 판은 True 를 냈다."""
    s, node = _session("A1")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"sched_pos": 0, "censor_streak": 0,
                                 "censor_streak_pos": -1, "block_aborts": []}))
    s._session_state_path = lambda: str(state)
    s.save_session_state = lambda done=False: None      # 예외를 삼킨 것처럼
    s._sched_pos = 0
    s._censor_streak = 1
    s._censor_streak_pos = 0

    ok = s._save_state_durable("주입 시험")

    assert ok is False, "예전 파일이 남았는데 저장 성공으로 봤다"
    fatal = getattr(node, "_collection_fatal", "")
    assert "디스크 불일치" in fatal and "censor_streak" in fatal


def test_durable_save_succeeds_when_the_snapshot_actually_lands(tmp_path):
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._session_state_path = lambda: os.path.join(str(tmp_path), "state.json")
    s._sched_pos = 4
    s._censor_streak = 1
    s._censor_streak_pos = 4
    assert s._save_state_durable("정상") is True
    assert not getattr(node, "_collection_fatal", "")


# ── Codex `20260901_133228` 후속 — strict 정수 ───────────────────────────────
def test_durable_save_rejects_fractional_disk_values(tmp_path):
    """`int(4.9) == 4` 로 비교하면 stale 값이 통과한다."""
    s, node = _session("A1")
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"sched_pos": 4.9, "censor_streak": 0.9,
                                 "censor_streak_pos": -1.9, "block_aborts": []}))
    s._session_state_path = lambda: str(state)
    s.save_session_state = lambda done=False: None
    s._sched_pos, s._censor_streak, s._censor_streak_pos = 4, 0, -1

    assert s._save_state_durable("소수 주입") is False
    assert "디스크 불일치" in getattr(node, "_collection_fatal", "")


# ── 단일 이벤트 권위 — 테스트용 스트림 생성기 ────────────────────────────────
MANIFEST = "ab" * 32


def _ev_stream(n_cells, run="run-1", seg="seg-1"):
    """header + n 개의 완결 cell (open→pending→final advance_one)."""
    recs = []
    counters = {"ev": 0, "ss": 0}

    def add(kind, **fields):
        counters["ev"] += 1
        counters["ss"] += 1
        rec = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": run,
               "segment_id": seg, "event_seq": counters["ev"],
               "segment_seq": counters["ss"], "ts": 0.0}
        rec.update(fields)
        recs.append(rec)

    add("session_header", resumes_segment_id=None,
        prereg_sha256=EXPC.PREREG_SHA256, sequence_sha256=EXPC.SEQUENCE_SHA256,
        contract_manifest_sha256=MANIFEST, eval_ckpt_sha256=EXPC.CKPT_SHA256)
    for pos in range(n_cells):
        ident = {"sched_pos": pos, "block": pos // 3 + 1,
                 "arm": EXPC.SEQUENCE[pos], "condition": EXPC.SEQUENCE[pos],
                 "trial_idx": pos + 1, "trial_uid": pos + 1}
        add("trial_open", **ident)
        add("action_pending", raw=[0.0, 0.0, 0.0], expected=[0.0, 0.0, 0.0],
            target=[0.0, 0.0, 8.0], **ident)
        add("trial_final", reason_or_outcome="success", adopted=True,
            transition="advance_one", next_pos=pos + 1, censor_streak_after=0,
            stats_written=True, phase="post_action", commanded=[0.0, 0.0, 0.0],
            apply_ok=True, **ident)
    return recs


def _write_events(tmp_path, recs):
    with open(os.path.join(str(tmp_path), "expc_events.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))


def _read_events(tmp_path):
    path = os.path.join(str(tmp_path), "expc_events.jsonl")
    if not os.path.exists(path):
        return []
    return [json.loads(x) for x in open(path).read().splitlines() if x.strip()]


# ── trial_final commit protocol ──────────────────────────────────────────────
def _commit_session(tmp_path, pos=0):
    """pos 개 cell 이 완결된 유효 이벤트 스트림 위에서, 현재 trial 이 open+pending
    까지 진행된 세션 — `_complete_schedule_cell` 이 trial_final 을 쓴다."""
    s, node = _session("A1")
    s._state_dir = str(tmp_path)
    s._session_state_path = lambda: os.path.join(str(tmp_path), "state.json")
    s._sched_pos = pos
    s._is_warmup = False
    s._cell_consumed = False
    s._condition = EXPC.SEQUENCE[pos]
    node._trial_uid = pos + 1        # 실물처럼 uid 를 준다 (재생이 양수·단조를 요구한다)
    s._trial_idx = pos + 1
    recs = _ev_stream(pos)
    ident = {"sched_pos": pos, "block": pos // 3 + 1, "arm": EXPC.SEQUENCE[pos],
             "condition": EXPC.SEQUENCE[pos], "trial_idx": pos + 1,
             "trial_uid": pos + 1}
    ev = recs[-1]["event_seq"]
    recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "trial_open",
                 "run_id": "run-1", "segment_id": "seg-1", "event_seq": ev + 1,
                 "segment_seq": ev + 1, "ts": 0.0, **ident})
    recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "action_pending",
                 "run_id": "run-1", "segment_id": "seg-1", "event_seq": ev + 2,
                 "segment_seq": ev + 2, "ts": 0.0,
                 "raw": [0.0, 0.0, 0.0], "expected": [0.0, 0.0, 0.0],
                 "target": [0.0, 0.0, 8.0], **ident})
    _write_events(tmp_path, recs)
    s._run_id = "run-1"
    s._segment_id = "seg-1"
    s._event_seq = ev + 2
    s._segment_seq = ev + 2
    s._event_trial_open = True
    s._event_pending_open = True
    s._last_commanded = (0.0, 0.0, 0.0)
    s._last_apply_ok = True
    s._finishes = []

    def _fake_finish(incomplete=False, verdict=""):
        # 실물 `_finish_session` 의 게이트 의미(종결 플래그)만 흉내낸다.
        s._finishes.append((bool(incomplete), verdict))
        s._session_terminal = True

    s._finish_session = _fake_finish
    return s, node


def test_stats_failure_stops_the_session_instead_of_inventing_a_censor_reason(tmp_path):
    """결과행 없이 cell 을 소비하면 조건이 사라진다. 그렇다고 **코드로만 새 검열 사유를
    만들면** 물리적으로 수행된 trial 을 재시행할지 정하는 프로토콜을 몰래 바꾸는 것이다
    (Codex `20260901_134619` 6). 동결 v3 에 그 사유가 없으므로 보수적으로 멈춘다.
    """
    s, node = _commit_session(tmp_path, pos=3)
    ok = s._complete_schedule_cell("success", stats_written=False)
    assert ok is False
    assert s._sched_pos == 3, "commit 하지 않았는데 위치가 움직였다"
    assert "integrity_stats_write_failed" in getattr(node, "_collection_fatal", "")
    assert s._finishes == [(True, "integrity:stats(success)")], \
        "stats 실패가 세션을 incomplete 로 끝내지 않았다"
    assert s._censor_streak == 0, "동결에 없는 검열 사유를 만들었다"
    # 이벤트에는 open trial 을 닫는 end_incomplete final 이 남는다 (정확 사유)
    last = _read_events(tmp_path)[-1]
    assert last["kind"] == "trial_final"
    assert last["reason_or_outcome"] == "integrity_stats_write_failed"
    assert last["transition"] == "end_incomplete"
    assert last["stats_written"] is False


def test_adopted_outcomes_commit_exactly_once(tmp_path):
    for outcome in ("success", "d_lateral_limit", "marker_lost_drift"):
        d = tmp_path / outcome
        os.makedirs(d, exist_ok=True)
        s, node = _commit_session(d, pos=3)
        assert s._complete_schedule_cell(outcome) is True
        assert s._sched_pos == 4
        # 같은 trial 이 두 번 소비하지 못한다
        assert s._complete_schedule_cell(outcome) is False
        assert s._sched_pos == 4
        finals = [r for r in _read_events(d) if r["kind"] == "trial_final"]
        assert len(finals) == 4, "prefix 3 + 이번 commit 1 이어야 한다 (중복 commit 없음)"
        rec = finals[-1]
        assert rec["reason_or_outcome"] == outcome and rec["adopted"] is True
        assert rec["sched_pos"] == 3 and rec["next_pos"] == 4
        assert rec["transition"] == "advance_one"
        assert rec["arm"] == EXPC.SEQUENCE[3]
        # 스트림 전체가 재생을 통과한다 (identity·순서·provenance 결속)
        st, err = EXPC.replay_events(_read_events(d), manifest_sha256=MANIFEST)
        assert err == "" and st["pos"] == 4


def test_event_journal_ahead_of_state_recovers(tmp_path):
    """final append 후 state 저장 전에 죽으면 같은 cell 을 다시 실행할 뻔했다."""
    _write_events(tmp_path, _ev_stream(4))
    s, node = _frozen_load_session(tmp_path, _frozen_state(
        sched_pos=3, trial_idx=4, trial_uid=4, censor_streak=0,
        censor_streak_pos=-1))
    s.load_session_state()
    assert not getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 4, "journal 이 앞서는데 위치를 되살리지 않았다"


def test_state_ahead_of_event_journal_is_loss_fatal(tmp_path):
    """이벤트가 설명하지 못하는 위치는 기록 유실이다 — 복원을 발행하지 않는다."""
    _write_events(tmp_path, _ev_stream(3))
    s, node = _frozen_load_session(tmp_path, _frozen_state(
        sched_pos=9, trial_idx=9, trial_uid=9))
    s.load_session_state()
    assert "유실" in getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 0 and s._trial_idx == 0


def test_corrupt_event_journal_blocks_resume(tmp_path):
    """partial write·JSON 손상·불법 스트림은 재생 오류 → 복원 거부."""
    good = _ev_stream(2)
    cases = {
        "개행 없음": "".join(json.dumps(r) + "\n" for r in good)[:-1],
        "JSON 손상": "".join(json.dumps(r) + "\n" for r in good) + "{broken\n",
        "seq 건너뜀": "".join(json.dumps(
            dict(r, event_seq=r["event_seq"] * 2) if r["event_seq"] > 1 else r)
            + "\n" for r in good),
    }
    for label, raw in cases.items():
        d = tmp_path / label.replace(" ", "_")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(str(d), "expc_events.jsonl"), "w") as fh:
            fh.write(raw)
        s, node = _frozen_load_session(d, _frozen_state())
        s.load_session_state()
        assert "event journal" in getattr(node, "_collection_fatal", ""), label
        assert s._sched_pos == 0, label


def test_condition_mismatch_at_commit_is_refused(tmp_path):
    """pos 3 의 동결 arm 과 다른 조건으로 commit 하면 팔이 뒤바뀐다."""
    s, node = _commit_session(tmp_path, pos=3)
    s._condition = "A2" if EXPC.SEQUENCE[3] != "A2" else "A3"
    assert s._complete_schedule_cell("success") is False
    assert s._sched_pos == 3
    assert "조건↔스케줄 불일치" in getattr(node, "_collection_fatal", "")


def test_lidar_outcome_cannot_commit_under_the_frozen_schedule(tmp_path):
    s, node = _commit_session(tmp_path, pos=3)
    assert s._complete_schedule_cell("lidar_stop_success") is False
    assert "채택 불가 outcome" in getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 3


def test_resume_state_rejects_fractional_accounting_integers():
    s, node = _session("A1")
    s._sched_pos = 0
    try:
        streak = EXPC.strict_int(0.5, "censor_streak")
    except ValueError as e:
        streak = None
    assert streak is None, "strict_int 가 소수를 받았다"


# ── legacy 세션은 새 journal 을 쓰지 않는다 (commit→재시작 round-trip) ────────
def test_legacy_session_does_not_write_the_exploratory_journal(tmp_path):
    """실행 중 허용한 record 를 재시작 때 스스로 거부하면 안 된다(Codex `20260901_135756`)."""
    d = tmp_path / "legacy"
    os.makedirs(d, exist_ok=True)
    s, node = _commit_session(d, pos=0)
    os.remove(os.path.join(str(d), "expc_events.jsonl"))   # fixture 가 쓴 동결용 prefix 제거
    s._schedule = lambda: ["C"] * 10          # 동결 아님 = legacy
    s._condition = "C"

    assert s._complete_schedule_cell("lidar_stop_success") is True
    assert s._sched_pos == 1
    assert _read_events(d) == [], \
        "legacy 세션이 탐색 C event journal 을 썼다 — 재시작 시 재생이 거부한다"


# ── resume state 손상 주입 — 예외 전파 없이 fail-closed 여야 한다 ────────────
class _LedgerSpy:
    """복원이 원장을 건드리는지 본다 (손상 판정 전에 바꾸면 안 된다)."""

    def __init__(self):
        self.mutations = []

    def record(self, *a, **k):
        self.mutations.append(("record", a, k))

    def unresolved_pending(self):
        self.mutations.append(("unresolved_pending", (), {}))
        return []


def _load_session(tmp_path, state: dict, *, schedule="A1,A2,A3"):
    s, node = _session("A1", schedule=[c for c in schedule.split(",") if c])
    node.params["ss_eval_schedule"] = schedule
    node.params["ss_warmup_trials"] = 0
    node._censor_ledger = _LedgerSpy()
    node._trial_uid = 0
    node._action_draw_index = 0
    node.action_schedule_provenance = lambda: {}
    path = tmp_path / "state.json"
    path.write_text(json.dumps(state))
    s._session_state_path = lambda: str(path)
    s._melon_schedule_path = lambda: ""
    s._file_sha256 = lambda p: ""
    s._trial_idx = 0
    s._session_trials = 0
    return s, node


def test_malformed_resume_state_is_fail_closed_before_any_ledger_access(tmp_path):
    base = {"schedule": "A1,A2,A3", "sched_pos": 3, "trial_idx": 3,
            "session_trials": 3, "trial_uid": 3, "action_draw_index": 3,
            "censor_streak": 0, "censor_streak_pos": -1,
            "melon_schedule_path": "", "melon_schedule_sha256": "",
            "action_schedule": {}}
    cases = {
        "비정수 문자열": dict(base, sched_pos="bad"),
        "소수": dict(base, trial_idx=3.5),
        "bool": dict(base, session_trials=True),
        "음수 위치": dict(base, sched_pos=-1),
        "uid float": dict(base, trial_uid=1.5),
        "draw_index 문자열": dict(base, action_draw_index="x"),
        "streak 소수": dict(base, censor_streak=0.5),
    }
    for label, state in cases.items():
        d = tmp_path / label.replace(" ", "_")
        os.makedirs(d, exist_ok=True)
        s, node = _load_session(d, state)
        # 예외가 밖으로 나오면 안 된다
        s.load_session_state()
        assert getattr(node, "_collection_fatal", ""), f"{label}: fatal 이 없다"
        assert node._censor_ledger.mutations == [], \
            f"{label}: 손상 판정 전에 원장을 건드렸다"
        assert s._sched_pos == 0, f"{label}: 손상 상태에서 위치를 복원했다"
        assert node._trial_uid == 0, f"{label}: 손상 상태에서 uid 를 복원했다"


FROZEN_SCHEDULE_STR = ",".join(EXPC.SEQUENCE)


def _frozen_load_session(tmp_path, state: dict):
    """**정확히 동결된 30-cell 스케줄**로 `load_session_state()` 를 태운다.

    `"A1,A2,A3"` 로 두면 `_block_policy_active()` 가 꺼져 엄격 journal 복원이
    한 번도 실행되지 않는다(Codex `20260901_144511` F2).
    """
    s, node = _load_session(tmp_path, state, schedule=FROZEN_SCHEDULE_STR)
    return s, node


def _frozen_state(**kw):
    state = {"schedule": FROZEN_SCHEDULE_STR, "sched_pos": 2, "trial_idx": 2,
             "session_trials": 30, "trial_uid": 5, "action_draw_index": 0,
             "censor_streak": 1, "censor_streak_pos": 2,
             "melon_schedule_path": "", "melon_schedule_sha256": "",
             "action_schedule": {}}
    state.update(kw)
    return state


def test_valid_resume_state_still_restores(tmp_path):
    # 2 cell 완결 + pos 2 에서 pre-decide 검열 1회 (open→final stay) = streak 1
    recs = _ev_stream(2)
    ev = recs[-1]["event_seq"]
    ident = {"sched_pos": 2, "block": 1, "arm": EXPC.SEQUENCE[2],
             "condition": EXPC.SEQUENCE[2], "trial_idx": 3, "trial_uid": 3}
    recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "trial_open",
                 "run_id": "run-1", "segment_id": "seg-1", "event_seq": ev + 1,
                 "segment_seq": ev + 1, "ts": 0.0, **ident})
    recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "trial_final",
                 "run_id": "run-1", "segment_id": "seg-1", "event_seq": ev + 2,
                 "segment_seq": ev + 2, "ts": 0.0,
                 "reason_or_outcome": "low_frames_reference", "adopted": False,
                 "transition": "stay", "next_pos": 2, "censor_streak_after": 1,
                 "stats_written": True, "phase": "standstill",
                 "commanded": None, "apply_ok": None, **ident})
    _write_events(tmp_path, recs)
    s, node = _frozen_load_session(tmp_path, _frozen_state(trial_idx=3, trial_uid=5))

    s.load_session_state()

    assert not getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 2
    assert s._censor_streak == 1 and s._censor_streak_pos == 2, \
        "재생이 설명한 검열 streak 가 복원되지 않았다"
    assert s._trial_idx == 3 and node._trial_uid == 5


def test_resume_position_beyond_schedule_length_is_fatal(tmp_path):
    """하한만 보면 31 이 journal 대조 전에 통과한다(Codex F2 상한 요구)."""
    s, node = _frozen_load_session(tmp_path, _frozen_state(sched_pos=31))
    s.load_session_state()

    assert "sched_pos=31" in getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 0 and s._trial_idx == 0 and node._trial_uid == 0


def test_journal_fatal_rolls_back_every_restored_field(tmp_path):
    """journal 이 위치를 설명하지 못하면 **아무것도 발행하지 않는다**.

    예전 판은 fatal 을 세우고도 trial_idx·uid 를 복원하고 "복원 성공" 메시지를
    찍었다(Codex F2). journal 없음 + state pos=2 는 유실이다.
    """
    s, node = _frozen_load_session(tmp_path, _frozen_state())
    # journal 파일을 만들지 않는다 → replay 가 pos 0 이라 state 2 는 유실

    s.load_session_state()

    assert getattr(node, "_collection_fatal", ""), "journal 유실이 fatal 이 아니다"
    assert s._sched_pos == 0, "fatal 뒤에 위치가 남았다"
    assert s._censor_streak == 0 and s._censor_streak_pos == -1
    assert s._trial_idx == 0, "fatal 뒤에 trial 메타데이터를 발행했다"
    assert node._trial_uid == 0
    assert "이전 세션 진행 상태 복원" not in node.logger.text(),         "fatal 인데 복원 성공 메시지를 찍었다"


def test_ledger_fatal_stops_before_publishing_position(tmp_path):
    """원장 무결성 fatal 뒤에도 위치·uid 가 복원되던 경로(Codex F2)."""
    state = _frozen_state(action_draw_index=5,
                          action_schedule={"seed": 1, "actions_sha256": "aa"})
    s, node = _frozen_load_session(tmp_path, state)
    node.action_schedule_provenance = lambda: {"seed": 1, "actions_sha256": "aa"}

    class _BadLedger:
        attempts = ()

        def strict_prefix_check(self, _pending):
            return "주입된 원장 손상"

        def missing_draw_indices(self):
            return []

    node._censor_ledger = _BadLedger()
    _write_events(tmp_path, _ev_stream(2))

    s.load_session_state()

    assert "원장 무결성" in getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 0 and s._trial_idx == 0 and node._trial_uid == 0


# ── 실제 `_complete_schedule_cell` 로 채택 실패 commit 을 끝까지 본다 ────────
def test_adopted_failure_real_commit_writes_journal_and_state(tmp_path):
    """mock 없이 실물 commit 을 쓴다 — journal/state 회귀를 다시 숨기지 않기 위해서."""
    s, node = _commit_session(tmp_path, pos=3)   # fixture 가 cell 0..2 + open/pending 을 쓴다

    ok = s._complete_schedule_cell("d_lateral_limit", stats_written=True)

    assert ok is True
    assert s._sched_pos == 4
    finals = [r for r in _read_events(tmp_path) if r["kind"] == "trial_final"]
    assert len(finals) == 4
    assert finals[-1]["reason_or_outcome"] == "d_lateral_limit"
    assert finals[-1]["sched_pos"] == 3 and finals[-1]["next_pos"] == 4
    assert finals[-1]["condition"] == EXPC.SEQUENCE[3]
    # 세션 상태도 실제로 갱신됐다
    disk = json.loads((tmp_path / "state.json").read_text())
    assert disk["sched_pos"] == 4
    assert not getattr(node, "_collection_fatal", "")

    # 같은 state 파일 + journal 로 **`load_session_state()` 를 통해** 재시작하면
    # 위치가 그대로 복원된다 (round-trip, 파일 경계 — Codex F2)
    state = json.loads((tmp_path / "state.json").read_text())
    s2, node2 = _frozen_load_session(tmp_path, state)
    s2.load_session_state()
    assert not getattr(node2, "_collection_fatal", "")
    assert s2._sched_pos == 4, "commit 한 위치가 재시작에서 복원되지 않았다"
    assert node2._trial_uid == 4
    assert not getattr(node2, "_collection_fatal", "")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


# ── 감사(광범위 except / 관대한 stub) 회귀 ────────────────────────────────────

def _discard_ready(tmp_path, *, schedule=None, stats_raises=True):
    """`discard_current_trial()` 이 실제로 만지는 협력자만 채운 세션."""
    s, node = _session("A1", schedule=schedule)
    s._state_dir = str(tmp_path)
    s._sched_pos = 3
    s._condition = EXPC.SEQUENCE[3]
    s._trial_idx = 4
    s._block_idx = 2
    s._is_warmup = False
    s._ref_refreshed = True
    s._ref_n_frames = 20
    s._prev_raw_obs = np.zeros(4, dtype=np.float32)
    s._cancel_timers = lambda: None
    s._stats_metric_kwargs = lambda: {}
    node._trial_uid = 4
    node._episode_step = 0
    node._marker_frames_csv = os.path.join(str(tmp_path), "frames.csv")
    node._stop_twist = lambda: None

    class _Tracker:
        def stop_collecting(self):
            return None

        def flush_frame_log(self, *_a, **_k):
            return None

    node.marker_tracker = _Tracker()
    node.stats_rows = []

    def _write_stats(**kw):
        if stats_raises:
            raise OSError("디스크 가득")
        node.stats_rows.append(kw)

    node._write_stats = _write_stats
    return s, node


def test_discard_stats_failure_is_fatal_under_the_frozen_schedule(tmp_path):
    """검열 stats 행은 분석기 재시도 한도 검사가 보는 유일한 증거다.

    `except Exception: error log` 로 삼키면 회계가 빈 채로 세션이 계속된다.
    `_complete_schedule_cell()` 의 stats 실패 처리와 같은 기준이어야 한다.
    """
    s, node = _discard_ready(tmp_path)
    out = s.discard_current_trial("user_discard")

    assert "폐기" in out
    assert "integrity_stats_write_failed" in getattr(node, "_collection_fatal", "")
    assert s._finishes and s._finishes[-1][0] is True, \
        "stats 증거 실패가 세션을 incomplete 로 끝내지 않았다"
    assert s._sched_pos == 3, "폐기는 스케줄을 소비하지 않는다"


def test_discard_stats_failure_does_not_stop_a_legacy_session(tmp_path):
    """동결 스케줄이 아닌 세션(A/B/C·sweep)의 기존 의미는 바꾸지 않는다."""
    s, node = _discard_ready(tmp_path, schedule=["C", "C", "C"])
    s._sched_pos = 1
    s._condition = "C"
    s.discard_current_trial("user_discard")

    assert not getattr(node, "_collection_fatal", ""), \
        "legacy 세션까지 멈추면 기존 프로토콜의 동작이 바뀐다"


def test_discard_writes_the_censor_evidence_row_when_stats_work(tmp_path):
    s, node = _discard_ready(tmp_path, stats_raises=False)
    s.discard_current_trial("user_discard")

    assert len(node.stats_rows) == 1
    assert node.stats_rows[0]["reason"].startswith("user_discard_")
    assert node.stats_rows[0]["condition"] == EXPC.SEQUENCE[3]
    assert not getattr(node, "_collection_fatal", "")


def test_no_dead_fail_open_reconciler_helpers_remain():
    """옛 최대값 reconciler 의 잔재(`except ValueError: return 0`)를 지웠다.

    같은 실수를 두 번 했다 — 정본을 갈아끼우고 옛 경로를 남기는 것.
    """
    assert not hasattr(StationarySession, "_abort_next_pos")
    assert not hasattr(StationarySession, "_reconcile_cell_outcomes")


def _real_session(tmp_path, schedule=None):
    """실제 생성자(`StationarySession(node)`)로 동결 스케줄 세션을 만든다.

    `__new__` fixture 는 `_begin_next_trial()` 전체를 태우지 못한다 — F1 은
    그 경로에서만 재현된다(Codex `20260901_144511`).
    """
    class _Tracker:
        def __init__(self):
            self.n_stop = 0
            self.collecting = False

        def reset_for_new_episode(self, episode_id):
            pass

        def start_collecting(self, phase):
            self.collecting = True

        def stop_collecting(self):
            self.n_stop += 1
            self.collecting = False
            return (None, None, 0)

        def get_reference_init_frames(self):
            return 99

        def finalize_reference_line(self):
            return True

        def flush_frame_log(self, path, append=True):
            return 0

    class _RealNode:
        def __init__(self):
            self.params = {
                "results_dir": str(tmp_path),
                "ss_eval_schedule": (FROZEN_SCHEDULE_STR if schedule is None
                                     else schedule),
                "ss_fall_reward": -30.0,
                "ss_buffer_success_only": False,
                "ss_eval_condition": "",
                "ss_eval_offsets_a": [0.0, 0.0, 8.0],
                "ss_eval_offsets_b": [0.0, -0.028326, 8.0],
                "ss_warmup_trials": 0,
                "ss_n_trials": 30,
                "ss_reset_offset_each_trial": True,
                "ss_standstill_duration_sec": 4.0,
                "ss_standstill_sample_hz": 4.0,
                "ss_pre_standstill_settle_sec": 0.0,
                "ss_ref_refresh_sec": 4.0,
                "ss_ref_refresh_min_frames": 5,
                "ss_ref_discard_on_low": True,
                "ss_walk_settle_sec": 0.0,
                "ss_checkpoint_every_trials": 0,
                "ss_cell_censor_limit": 2,
                "ss_contract_manifest_sha256": "ab" * 32,
                # 런처처럼: 동결 v3 스케줄이면 pin, legacy 스케줄이면 빈 값
                "ss_expc_protocol": ("expc_c_v3" if schedule is None else ""),
                "eval_ckpt_sha256": EXPC.CKPT_SHA256,
                "ss_forward_distance_source": "marker",
                "init_offset_x": 0.0,
                "init_offset_y": 0.0,
                "payload_mass": 8.0,
                "eval_mode": True,
            }
            self.marker_tracker = _Tracker()
            self._trial_uid = 0
            self._offset_x, self._offset_y, self._payload_mass = 0.0, 0.0, 8.0
            self._episode_step = 0
            self._marker_frames_csv = os.path.join(str(tmp_path), "frames.csv")
            self._ts = "20260901_000000"
            self.events = []
            self.stats_rows = []
            self.logger = _Logger()
            self.timers = []
            self.buffer = []
            self._attempt_open = False
            # 실물처럼 "로드한 checkpoint 의 sha" 를 든다 — 시작 게이트가 pin 과 대조한다
            self._eval_loaded_ckpt_sha256 = EXPC.CKPT_SHA256

        def _p(self, name):
            return self.params[name]

        def get_logger(self):
            return self.logger

        def _log_event(self, tag, msg="", **kw):
            self.events.append((tag, msg))

        def _apply_offset(self, ox, oy, m):
            return True

        def _apply_action(self, a):
            return True

        def _stop_twist(self):
            pass

        def _start_twist(self, v):
            pass

        def _ensure_walk_mode(self):
            pass

        def _check_safety(self):
            return None

        def _rosbag_alive(self):
            return True

        def _reset_stationary_trajectory_viz(self):
            pass

        def _select_action(self, s):
            return np.zeros(3, dtype=np.float32)

        def _do_sac_updates(self):
            pass

        def _save_checkpoint(self):
            pass

        def _write_stats(self, reason, ep_reward, d_mean, d_max, **kw):
            self.stats_rows.append(dict(reason=reason, **kw))

        def record_attempt(self, outcome, **kw):
            # 실물: 원장이 없는 세션에서는 플래그만 내린다 (sac_calibrator.record_attempt)
            self._attempt_open = False

        def ensure_collection_provenance(self):
            return ""

        def action_schedule_provenance(self):
            return {}

        def create_timer(self, period, cb):
            t = object()
            self.timers.append(t)
            return t

        def destroy_timer(self, t):
            if t in self.timers:
                self.timers.remove(t)

    node = _RealNode()
    return StationarySession(node), node


def test_trial_does_not_start_when_the_state_save_is_lost(tmp_path):
    """F1 — 내구화 실패 시 fatal 만 세우고 standstill timer 를 만들면 trial 이
    그대로 진행된다. timer 를 만들기 전에 세션을 정합성 실패로 끝내야 한다."""
    s, node = _real_session(tmp_path)
    assert s._block_policy_active(), "fixture 가 동결 스케줄이 아니다"
    # 저장이 조용히 유실되는 주입 — 파일이 안 생겨 durable 재확인이 실패한다
    s.save_session_state = lambda done=False: None

    s.start_session(30)

    assert getattr(node, "_collection_fatal", ""), "내구화 실패가 fatal 이 아니다"
    assert node.timers == [], "내구화 실패 후에도 standstill timer 를 만들었다"
    assert not node.marker_tracker.collecting, "수집이 멈추지 않았다"
    assert node.marker_tracker.n_stop >= 1
    assert s._state != "SS_STANDSTILL", f"trial 이 진행됐다: {s._state}"
    assert any(e[0] == "SS_INTEGRITY_ABORT" for e in node.events)


def test_trial_start_save_really_lands_on_disk(tmp_path):
    """정상 경로 대조군 — 같은 fixture 에서 저장이 성공하면 trial 이 시작된다."""
    s, node = _real_session(tmp_path)
    s.start_session(30)

    assert not getattr(node, "_collection_fatal", "")
    assert len(node.timers) == 1, "standstill timer 가 없다"
    assert node.marker_tracker.collecting
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["trial_uid"] == 1 and state["sched_pos"] == 0


def test_fall_terminates_the_frozen_session_incomplete(tmp_path):
    """전도는 안전 사건이다 — 검열로 세어 같은 cell 을 조용히 재시도하지 않고,
    세션을 incomplete 로 종결한다. 수치 응답을 만들지 않는다(Codex F4, 합의)."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    pos_before = s._sched_pos

    s._handle_fall("roll_35.0deg")

    assert s._state == "SS_EMERGENCY", "복구 안내(EMERGENCY)는 유지해야 한다"
    assert s._sched_pos == pos_before, "fall 이 스케줄을 소비했다"
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["done"] is True, "세션이 종결로 기록되지 않았다 — 재개가 가능해진다"
    assert any(e[0] == "SS_SESSION_END" for e in node.events)
    verdicts = [f for f in os.listdir(str(tmp_path)) if "verdict" in f]
    assert verdicts, "세션 처분 파일이 없다"
    v = json.loads(open(os.path.join(str(tmp_path), verdicts[0])).read())
    assert v["incomplete_for_training"] is True
    assert v["verdict"].startswith("fall:")
    # 수치 응답을 만들지 않는다 — fall stats 행은 분석행이 아니다
    fall_rows = [r for r in node.stats_rows if r["reason"].startswith("fall_")]
    assert len(fall_rows) == 1


def test_fall_keeps_legacy_emergency_semantics(tmp_path):
    """동결 스케줄이 아니면(A/B/C·sweep) 기존 의미 그대로 — EMERGENCY 후 재개 가능."""
    s, node = _real_session(tmp_path, schedule="A,B,C")
    node.params["ss_eval_offsets_a"] = [0.0, 0.0, 8.0]
    s.start_session(3)

    s._handle_fall("roll_35.0deg")

    assert s._state == "SS_EMERGENCY"
    assert not any(e[0] == "SS_SESSION_END" for e in node.events), \
        "legacy 세션까지 종결하면 기존 프로토콜의 동작이 바뀐다"
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["done"] is False


def test_done_flag_loss_is_not_a_clean_termination(tmp_path):
    """done 표시가 유실되면 끝난 세션이 다음 기동에서 재개된다.

    동결에서는 done 저장도 다시 읽어 확인하고, 실패면 깨끗한 종료를 선언하지
    않는다(Codex F4)."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    real_save = s.save_session_state
    # done 인자를 조용히 무시하는 저장 주입 — 파일은 생기지만 done 이 false 로 남는다
    s.save_session_state = lambda done=False: real_save(done=False)

    s._finish_session(incomplete=True, verdict="test")

    assert "내구화 실패" in getattr(node, "_collection_fatal", "")
    assert "'done'" in getattr(node, "_collection_fatal", "") or \
        "done" in getattr(node, "_collection_fatal", "")
    assert "깨끗한 종료가 아니다" in node.logger.text()


def test_active_trial_abort_terminates_the_frozen_session(tmp_path):
    """활성 trial 중 [s] = incomplete 종결 (사용자 결정 `20260901_152000`, v3 무개정)."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    assert s._state == "SS_STANDSTILL"

    s.abort()

    assert any(e[0] == "SS_SESSION_END" for e in node.events)
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["done"] is True, "중단된 세션이 재개 가능하게 남았다"
    verdicts = [f for f in os.listdir(str(tmp_path)) if "verdict" in f]
    v = json.loads(open(os.path.join(str(tmp_path), verdicts[0])).read())
    assert v["incomplete_for_training"] is True
    assert v["verdict"].startswith("user_abort:")


def test_wait_return_abort_is_still_a_resumable_pause(tmp_path):
    """WAIT_RETURN 의 [s] 는 trial 이 아니다 — 기존 일시정지 의미 유지."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s._cancel_timers()
    s._state = "SS_WAIT_RETURN"

    s.abort()

    assert s._state == "SS_IDLE"
    assert not any(e[0] == "SS_SESSION_END" for e in node.events)
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["done"] is False, "일시정지가 세션을 종결해 버렸다"


def test_active_trial_abort_keeps_legacy_pause_semantics(tmp_path):
    """legacy 세션(A/B/C)의 [s] 는 지금까지처럼 IDLE 일시정지 — 재개 가능."""
    s, node = _real_session(tmp_path, schedule="A,B,C")
    s.start_session(3)

    s.abort()

    assert s._state == "SS_IDLE"
    assert not any(e[0] == "SS_SESSION_END" for e in node.events)


def test_terminated_frozen_session_refuses_restart_in_process(tmp_path):
    """종결은 실행 게이트다 — done=true 파일이 있어도 같은 프로세스의 start_session 이
    재개를 허용하면 "같은 cell 조용한 재시도 금지" 가 깨진다(Codex F4-1)."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s.abort()                                    # 활성 trial 중단 → incomplete 종결
    assert any(e[0] == "SS_SESSION_END" for e in node.events)
    trial_before = s._trial_idx
    n_starts = sum(1 for e in node.events if e[0] == "SS_TRIAL_START")

    s.start_session(30)                          # 재진입 시도

    assert s._state == "SS_DONE", f"종결 후 재시작이 허용됐다: {s._state}"
    assert s._trial_idx == trial_before, "재진입이 trial 을 진행시켰다"
    assert sum(1 for e in node.events if e[0] == "SS_TRIAL_START") == n_starts
    assert any(e[0] == "SS_SESSION_REFUSED" and "terminal" in e[1]
               for e in node.events)
    assert not any(e[0] == "SS_SESSION_RESUME" for e in node.events)


def test_fall_clear_emergency_lands_terminal_not_idle(tmp_path):
    """전도 종결 후 복구 확인이 재개 가능한 IDLE 로 떨어지면 종결이 무효가 된다."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s._handle_fall("roll_35.0deg")
    assert s._state == "SS_EMERGENCY"
    n_starts = sum(1 for e in node.events if e[0] == "SS_TRIAL_START")

    s.clear_emergency()
    assert s._state == "SS_DONE", f"복구 확인이 {s._state} 로 갔다 — 재개 가능해진다"

    s.start_session(30)
    assert s._state == "SS_DONE"
    assert sum(1 for e in node.events if e[0] == "SS_TRIAL_START") == n_starts


def test_wait_return_pause_writes_no_trial_row_and_keeps_uid(tmp_path):
    """비활성 일시정지가 직전 trial 의 uid/condition 으로 가짜 검열 stats 행을
    만들었다(Codex F4-2). stats·uid·스케줄 모두 불변이어야 한다."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s._cancel_timers()
    s._state = "SS_WAIT_RETURN"
    rows_before = len(node.stats_rows)
    uid_before = node._trial_uid
    pos_before = s._sched_pos

    s.abort()

    assert s._state == "SS_IDLE"
    assert len(node.stats_rows) == rows_before, \
        f"일시정지가 stats 행을 만들었다: {node.stats_rows[rows_before:]}"
    assert node._trial_uid == uid_before
    assert s._sched_pos == pos_before
    assert not any(e[0] == "SS_SESSION_END" for e in node.events)


def test_legacy_wait_return_abort_keeps_its_stats_row(tmp_path):
    """legacy 세션의 abort stats 행 의미는 바꾸지 않는다 (대조군)."""
    s, node = _real_session(tmp_path, schedule="A,B,C")
    s.start_session(3)
    s._cancel_timers()
    s._state = "SS_WAIT_RETURN"
    rows_before = len(node.stats_rows)

    s.abort()

    assert s._state == "SS_IDLE"
    assert len(node.stats_rows) == rows_before + 1
    assert node.stats_rows[-1]["reason"] == "user_abort_SS_WAIT_RETURN"


def test_legacy_two_session_fall_still_recovers_to_idle(tmp_path):
    """legacy 완주 → [f] 새 세션 → fall → 복구가 **IDLE** 이어야 한다.

    `_finish_session` 이 모든 프로토콜에서 `_session_terminal` 을 세우는데 새 legacy
    세션이 리셋하지 않으면, 이전 세션의 stale 플래그가 다음 fall 복구를 DONE 으로
    보낸다(Codex `20260901_155426` 2-세션 주입)."""
    s, node = _real_session(tmp_path, schedule="A,B,C")
    s.start_session(3)
    s._finish_session()                       # 1번째 legacy 세션 완주
    assert s._state == "SS_DONE" and s._session_terminal is True

    s.start_session(3)                        # legacy 는 완주 후 새 세션 허용
    assert s._state == "SS_STANDSTILL", "legacy 새 세션이 거부됐다"
    assert s._session_terminal is False, "새 세션이 이전 세션의 terminal 을 물려받았다"

    s._handle_fall("roll_35.0deg")
    assert s._state == "SS_EMERGENCY"
    s.clear_emergency()
    assert s._state == "SS_IDLE", \
        f"legacy fall 복구가 {s._state} 로 갔다 — stale terminal 플래그"


def test_service_reply_after_terminal_fall_does_not_invite_resume(tmp_path):
    """종결된 동결 fall 뒤의 서비스 응답이 '[f] 로 새 세션' 을 권하면 조작자가
    같은 산출물에 재실행을 시도한다 — 실제 결과 state 로 답해야 한다."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s._handle_fall("roll_35.0deg")
    assert s._state == "SS_EMERGENCY"

    reply = s.on_service_call()

    assert s._state == "SS_DONE"
    assert "종결" in reply, f"응답이 종결을 알리지 않는다: {reply}"
    assert "[f]" not in reply, f"종결 후에도 [f] 를 권한다: {reply}"


def test_service_reply_after_legacy_fall_still_offers_new_session(tmp_path):
    """legacy fall 복구 응답은 기존 안내([f] 새 세션) 그대로 (대조군)."""
    s, node = _real_session(tmp_path, schedule="A,B,C")
    s.start_session(3)
    s._handle_fall("roll_35.0deg")

    reply = s.on_service_call()

    assert s._state == "SS_IDLE"
    assert "[f]" in reply


def test_decide_writes_action_pending_before_apply():
    """action_pending 은 적용 **전** 증거다 — raw/expected/target 이 4종 행동
    provenance 와 일치하고, 적용 성공 후 pending 이 열린 채 남는다."""
    node = _Node()
    node.policy_action = np.asarray([0.01, -0.02, 0.5], dtype=np.float32)
    s, _ = _session("A1", node=node)
    s._event_trial_open = True             # trial_open 이 쓰인 상태

    s._do_decide()

    recs = _read_events(s._state_dir)
    assert [r["kind"] for r in recs] == ["action_pending"]
    rec = recs[0]
    assert rec["sched_pos"] == 0 and rec["arm"] == EXPC.SEQUENCE[0]
    assert rec["raw"] == [float(v) for v in node.policy_action]
    assert rec["expected"] == [float(v) for v in s._expected_applied]
    ox0, oy0, om0 = s._pre_trial_offset
    assert rec["target"] == [ox0 + rec["expected"][0], oy0 + rec["expected"][1],
                             om0 + rec["expected"][2]]
    assert s._event_pending_open is True
    # 이후 commit 이 쓰는 commanded 는 expected 와 ATOL 안에서 같다 (재생 규칙)
    assert all(abs(c - e) <= EXPC.COMMANDED_ATOL
               for c, e in zip(s._last_commanded, s._expected_applied))


def test_pending_append_failure_stops_before_apply():
    """pending 을 못 쓰면 행동을 적용하지 않는다 — 적용 후 기록 전 크래시와 같은
    처분(세션 종결)이다."""
    node = _Node()
    s, _ = _session("A1", node=node)
    s._event_trial_open = True
    s._state_dir = "/nonexistent/dir"
    applied = []
    node._apply_action = lambda a: applied.append(list(a)) or True

    s._do_decide()

    assert applied == [], "pending 기록 실패인데 행동이 적용됐다"
    assert s._finishes and s._finishes[-1][0] is True
    assert getattr(node, "_collection_fatal", "")


# ── durable append 실패 — 조용한 재시도 금지 (Codex `20260901_171908`) ────────

def _flaky_appender(s, node, fail_when):
    """`_append_journal` 을 감싸 특정 레코드에서 실패를 주입한다."""
    real = s._append_journal
    seen = {"n": 0}

    def wrapped(path, record, *, what):
        seen["n"] += 1
        if fail_when(record, seen["n"]):
            node.get_logger().error(f"{what} 기록 실패: 주입")
            node._collection_fatal = f"{what} 기록 실패: 주입"
            return False
        return real(path, record, what=what)

    s._append_journal = wrapped
    return seen


def _fresh_process(tmp_path):
    """같은 results_dir 로 새 프로세스를 흉내낸다 — load 후 [f]."""
    s2, node2 = _real_session(tmp_path)
    s2.load_session_state()
    s2.start_session(30)
    return s2, node2


def test_transient_trial_open_failure_cannot_silently_retry(tmp_path):
    """trial_open append 가 한 번 실패하면 — 이후 이벤트를 잇지 않고(불확실),
    done 은 종결 주장으로만 남으며, 새 프로세스는 같은 cell 을 재시작하지 못한다."""
    s, node = _real_session(tmp_path)
    _flaky_appender(s, node,
                    lambda rec, n: rec.get("kind") == "trial_open")
    s.start_session(30)

    kinds = [r["kind"] for r in _read_events(tmp_path)]
    assert kinds == ["session_header"], \
        f"불확실 상태에서 이벤트를 이어 썼다: {kinds}"     # session_end 미기록 포함
    assert node.timers == [], "trial 이 진행됐다"
    state = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert state["done"] is True

    s2, node2 = _fresh_process(tmp_path)
    assert "불일치" in getattr(node2, "_collection_fatal", ""), \
        "done + 비종결 journal 이 종결 증거 불일치로 잡히지 않았다"
    assert not any(e[0] == "SS_TRIAL_START" for e in node2.events), \
        "금지된 조용한 재시도가 일어났다"
    assert s2._state == "SS_DONE"


def test_persistent_event_failure_cannot_silently_retry(tmp_path):
    """header 이후 모든 append 가 실패하는 디스크 — 같은 결과다."""
    s, node = _real_session(tmp_path)
    _flaky_appender(s, node, lambda rec, n: n > 1)     # 첫 header 만 성공
    s.start_session(30)

    assert [r["kind"] for r in _read_events(tmp_path)] == ["session_header"]
    assert node.timers == []

    s2, node2 = _fresh_process(tmp_path)
    assert not any(e[0] == "SS_TRIAL_START" for e in node2.events)
    assert s2._state == "SS_DONE"
    assert getattr(node2, "_collection_fatal", "")


def test_session_end_append_failure_is_not_a_clean_end(tmp_path):
    """final 은 durable 인데 session_end 가 실패한 종결(활성 abort) —
    깨끗한 종결을 주장하지 않고, 새 프로세스도 재시작하지 못한다."""
    s, node = _real_session(tmp_path)
    _flaky_appender(s, node,
                    lambda rec, n: rec.get("kind") == "session_end")
    s.start_session(30)
    s.abort()                                  # 활성 종결 → final(end_incomplete)

    kinds = [r["kind"] for r in _read_events(tmp_path)]
    assert kinds == ["session_header", "trial_open", "trial_final"], kinds
    assert "깨끗한 종결이 아니다" in node.logger.text()
    assert getattr(node, "_collection_fatal", "")

    s2, node2 = _fresh_process(tmp_path)
    # end_incomplete 뒤 session_end 없음 = crash window — 명시적 처분 요구
    assert not any(e[0] == "SS_TRIAL_START" for e in node2.events)
    assert s2._state == "SS_DONE"
    assert "불일치" in getattr(node2, "_collection_fatal", "")


def test_completed_run_with_failed_session_end_is_not_official_complete(tmp_path):
    """30-cell 정상 완주 + session_end append 실패 — 공식 verdict 가 complete 로
    남으면 verdict 만 읽는 하류가 무효 실행을 받아들인다(Codex `173055`)."""
    _write_events(tmp_path, _ev_stream(30))
    state = {"schedule": FROZEN_SCHEDULE_STR, "sched_pos": 30, "trial_idx": 30,
             "trial_uid": 30, "session_trials": 30, "warmup_trials": 0,
             "done": False, "updated_at": 0, "process_ts": "",
             "melon_schedule_path": "", "melon_schedule_sha256": "",
             "action_draw_index": 0, "action_schedule": {},
             "censor_streak": 0, "censor_streak_pos": -1, "block_aborts": []}
    with open(os.path.join(str(tmp_path), "stationary_session_state.json"), "w") as fh:
        json.dump(state, fh)

    s, node = _real_session(tmp_path)
    s._file_sha256 = lambda p: ""
    _flaky_appender(s, node, lambda rec, n: rec.get("kind") == "session_end")
    s.load_session_state()
    assert s._sched_pos == 30 and not getattr(node, "_collection_fatal", "")
    s.start_session(30)                       # 스케줄 소진 → 정상 완주 경로

    # 이벤트는 종결되지 않았다 (header 재개 후 session_end 실패)
    recs = _read_events(tmp_path)
    st, err = EXPC.replay_events(recs, manifest_sha256=MANIFEST)
    assert err == "" and st["ended"] is False
    # 공식 verdict 는 complete 가 아니어야 한다
    verdicts = [f for f in os.listdir(str(tmp_path)) if "verdict" in f]
    v = json.loads(open(os.path.join(str(tmp_path), verdicts[0])).read())
    assert v["incomplete_for_training"] is True, "무효 실행이 complete 로 발행됐다"
    assert v["verdict"] == "integrity:session_end_not_durable"
    disk = json.loads(
        open(os.path.join(str(tmp_path), "stationary_session_state.json")).read())
    assert disk["done"] is True
    assert getattr(node, "_collection_fatal", "")

    # 새 프로세스 — 재시작 0회
    s2, node2 = _fresh_process(tmp_path)
    assert not any(e[0] == "SS_TRIAL_START" for e in node2.events)
    assert s2._state == "SS_DONE"


def test_frozen_stats_rows_carry_event_identity_and_legacy_rows_do_not(tmp_path):
    """F5 — 동결 C 의 stats 행은 run_id/segment_id/cell_id 를 가지고, legacy 는
    기본값(빈값/-1)으로 남아 기존 소비자 동작이 바뀌지 않는다."""
    s, node = _real_session(tmp_path)
    s.start_session(30)
    s.abort()                                        # user_abort_SS_STANDSTILL 행 1
    row = node.stats_rows[-1]
    assert row["run_id"] == s._run_id and row["run_id"]
    assert row["segment_id"] == s._segment_id and row["segment_id"]
    assert row["cell_id"] == 0
    assert row["trial_uid"] == 1

    s2, node2 = _real_session(tmp_path / "legacy", schedule="A,B,C")
    os.makedirs(tmp_path / "legacy", exist_ok=True)
    s2.start_session(3)
    s2.abort()
    assert "run_id" not in node2.stats_rows[-1], "legacy 행에 identity 가 생겼다"


# ── A1 정책 정체 게이트 + F4 streak (Codex `20260902_141059` / `141627`) ─────────

def test_session_refuses_to_start_when_checkpoint_is_not_loaded(tmp_path):
    """노드 resume=false 로 checkpoint 를 안 읽은 초기 agent 로는 trial 을 시작할 수 없다."""
    s, node = _real_session(tmp_path)
    node._eval_loaded_ckpt_sha256 = ""            # 로드 안 됨
    s.start_session(30)
    assert any(e == ("SS_SESSION_REFUSED", "ckpt:not_loaded") for e in node.events)
    assert not any(e[0] == "SS_TRIAL_START" for e in node.events)
    assert "로드하지 않았다" in getattr(node, "_collection_fatal", "")
    assert _read_events(tmp_path) == [], "게이트 전에 header 를 썼다"


def test_session_refuses_wrong_or_malformed_checkpoint_pin(tmp_path):
    for pin, needle in ((EXPC.CKPT_SHA256[:-1] + "0", "동결 checkpoint 와 다르다"),
                        ("abc", "64-hex"), ("", "64-hex")):
        d = tmp_path / (pin[:3] or "empty")
        os.makedirs(d, exist_ok=True)
        s, node = _real_session(d)
        node.params["eval_ckpt_sha256"] = pin
        node._eval_loaded_ckpt_sha256 = pin
        s.start_session(30)
        assert any(e == ("SS_SESSION_REFUSED", "ckpt:not_loaded") for e in node.events), pin
        assert needle in getattr(node, "_collection_fatal", ""), pin
        assert not any(e[0] == "SS_TRIAL_START" for e in node.events)


def test_loaded_checkpoint_sha_is_written_into_the_header(tmp_path):
    s, node = _real_session(tmp_path)
    s.start_session(30)
    header = _read_events(tmp_path)[0]
    assert header["kind"] == "session_header"
    assert header["eval_ckpt_sha256"] == EXPC.CKPT_SHA256


def test_resume_streak_direction_rule(tmp_path):
    """F4 — 같은 pos 에서 replay−state ∈ {0,1} 만 허용. state 가 앞서면 거부."""
    def _events_with_one_censor(d):
        recs = _ev_stream(0)
        ident = {"sched_pos": 0, "block": 1, "arm": EXPC.SEQUENCE[0],
                 "condition": EXPC.SEQUENCE[0], "trial_idx": 1, "trial_uid": 1}
        recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "trial_open", "run_id": "run-1",
                     "segment_id": "seg-1", "event_seq": 2, "segment_seq": 2, "ts": 0.0,
                     **ident})
        recs.append({"schema": EXPC.EVENT_SCHEMA, "kind": "trial_final", "run_id": "run-1",
                     "segment_id": "seg-1", "event_seq": 3, "segment_seq": 3, "ts": 0.0,
                     "reason_or_outcome": "sensor_stall", "adopted": False,
                     "transition": "stay", "next_pos": 0, "censor_streak_after": 1,
                     "stats_written": True, "phase": "standstill", "commanded": None,
                     "apply_ok": None, **ident})
        _write_events(d, recs)

    # state streak 0 (final 뒤 저장 전 crash) → 허용, replay 1 복원
    _events_with_one_censor(tmp_path)
    s, node = _frozen_load_session(tmp_path, _frozen_state(
        sched_pos=0, trial_idx=1, trial_uid=1, censor_streak=0, censor_streak_pos=-1))
    s.load_session_state()
    assert not getattr(node, "_collection_fatal", "")
    assert s._censor_streak == 1 and s._censor_streak_pos == 0

    # state streak 2 > replay 1 → 거부
    d2 = tmp_path / "ahead"; os.makedirs(d2)
    _events_with_one_censor(d2)
    s, node = _frozen_load_session(d2, _frozen_state(
        sched_pos=0, trial_idx=2, trial_uid=2, censor_streak=2, censor_streak_pos=0))
    s.load_session_state()
    assert "streak 불일치" in getattr(node, "_collection_fatal", "")
    assert s._sched_pos == 0 and s._censor_streak == 0 and s._trial_idx == 0
