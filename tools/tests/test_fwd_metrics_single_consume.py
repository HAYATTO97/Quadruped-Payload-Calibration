#!/usr/bin/env python3
"""abort 경로의 전진 지표 **단일 소비** 회귀 테스트 (T-A ~ T-G).

정본 결정: `.agents/decisions/20260831_161800_user_authorized_b_recovery_3arms_and_c_seed11.md`

배경 — live `d_lateral_limit` abort 가 `get_forward_phase_metrics()` 를 부르지 않아 R120 v4
P 5행의 `d_lat_bias` 가 결측됐다. 고치는 방향은 "abort 에서 추출" 이지만, **무조건 추출하면
현재 있는 데이터가 파괴된다**:

  - settle abort 는 이미 추출·버퍼 비움 후 abort 로 온다 → 재추출은 빈 dict → uid 37·47 처럼
    지금 유한한 값이 NaN 이 된다 (T-A).
  - lidar 경로는 `_fwd_metrics` 가 `_lidar_trajectory.metrics()` 다 → marker 지표로 덮으면
    다른 센서 값이 같은 stats 열에 섞인다 (T-C).

검사 항목
  T-A settle 경로: 이미 값이 있으면 재추출하지 않고 유한값을 지킨다
  T-B live abort: 정확히 1회 추출, `marker_abort` + `truncated=1`
  T-C lidar 경로: marker 추출이 일어나지 않고 lidar 출처가 유지된다
  T-C2 lidar 모드 early abort(`_fwd_metrics=None`): 센서 출처를 확인해 marker 를 소비하지 않는다
  T-D double consume: 두 번 불러도 tracker 호출은 1회, 값이 덮이지 않는다
  T-E 예외: 추출이 던지면 `stop_collecting()` 으로 물러나고 값을 만들지 않는다
  T-F 프레임 0개: 조용한 0 을 만들지 않는다 (source 빈 문자열, 지표 NaN)
  T-G 재구성 계약: `used_in_average=1` 프레임 평균 == `get_forward_phase_metrics().bias`
      (MAD 경로가 아니라는 것을 고정 — sidecar 복구 도구의 전제)
  T-H `marker_lost_skip` 전체 lifecycle: 지표 1회 소비, buffer·stats 0회, SAC update 0회,
      원장 `marker_lost` closure. drift 경로와 대조한다
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.marker_tracker import MarkerReferenceLineTracker  # noqa: E402
from payload_rl.stationary_fsm import StationarySession  # noqa: E402


class _Logger:
    def __init__(self):
        self.lines: list[tuple[str, str]] = []

    def debug(self, message):
        self.lines.append(("debug", message))

    def warn(self, message):
        self.lines.append(("warn", message))

    def info(self, message):
        self.lines.append(("info", message))

    def error(self, message):
        self.lines.append(("error", message))


class _Tracker:
    """호출 횟수를 세는 tracker. `empty` 면 두 번째 추출처럼 빈 지표를 돌려준다."""

    def __init__(self, *, empty=False, raises=False, n_used=9):
        self.calls = 0
        self.stop_calls = 0
        self.empty = empty
        self.raises = raises
        self.n_used = n_used
        self.limit_arg = None

    def get_forward_phase_metrics(self, max_d_lateral_m=None):
        self.calls += 1
        self.limit_arg = max_d_lateral_m
        if self.raises:
            raise RuntimeError("tracker 고장")
        if self.empty:
            return {"n_used": 0, "rms": float("nan"), "bias": float("nan"),
                    "max_abs": float("nan")}
        return {"n_used": self.n_used, "rms": 0.33, "max_abs": 0.58,
                "bias": -0.27, "resid_sd": 0.02, "drift_cm_per_m": 1.1,
                "d_lat_end": -0.52, "span_m": 2.58,
                "max_consecutive_over_limit": 3}

    def stop_collecting(self):
        self.stop_calls += 1
        return None, None, 0


class _Node:
    def __init__(self, tracker, forward_source="marker"):
        self.marker_tracker = tracker
        self.logger = _Logger()
        # legacy(비동결) 세션 — identity 결속(F5)이 스케줄을 조회하므로 실물처럼 선언한다
        self.params = {"max_d_lateral_m": 0.5,
                       "ss_forward_distance_source": forward_source,
                       "ss_eval_schedule": ""}

    def _p(self, name):
        return self.params[name]

    def get_logger(self):
        return self.logger


def _session(tracker, *, fwd_metrics=None, source="", truncated=False,
             forward_source="marker"):
    session = StationarySession.__new__(StationarySession)
    session.node = _Node(tracker, forward_source=forward_source)
    session._fwd_metrics = fwd_metrics
    session._fwd_metrics_source = source
    session._fwd_truncated = truncated
    return session


# ─────────────────────────────────────────────────────────────────────── T-A
def test_settle_path_metrics_are_not_reextracted():
    """settle abort 는 이미 추출을 끝냈다. 재추출하면 유한값이 NaN 이 된다."""
    already = {"n_used": 26, "rms": 0.12, "bias": -0.03, "max_abs": 0.21,
               "span_m": 2.84}
    tracker = _Tracker(empty=True)      # 재추출하면 빈 dict 가 돌아온다
    session = _session(tracker, fwd_metrics=already,
                       source="marker_normal", truncated=False)

    session._consume_forward_metrics_once()

    assert tracker.calls == 0, "이미 값이 있는데 tracker 를 다시 불렀다"
    assert session._fwd_metrics is already
    assert session._fwd_metrics_source == "marker_normal"
    assert session._fwd_truncated is False
    kwargs = session._stats_metric_kwargs()
    assert kwargs["d_lat_bias"] == -0.03 and math.isfinite(kwargs["d_lat_bias"])
    assert kwargs["fwd_truncated"] is False
    assert kwargs["fwd_metrics_source"] == "marker_normal"


# ─────────────────────────────────────────────────────────────────────── T-B
def test_live_abort_extracts_once_and_marks_truncated():
    tracker = _Tracker()
    session = _session(tracker)

    session._consume_forward_metrics_once()

    assert tracker.calls == 1
    assert tracker.limit_arg == 0.5, "안전 한계를 넘기지 않으면 초과 회계가 어긋난다"
    assert session._fwd_metrics_source == "marker_abort"
    assert session._fwd_truncated is True
    kwargs = session._stats_metric_kwargs()
    assert kwargs["d_lat_bias"] == -0.27
    assert kwargs["d_lat_rms"] == 0.33
    assert kwargs["fwd_truncated"] is True
    assert kwargs["fwd_metrics_source"] == "marker_abort"


# ─────────────────────────────────────────────────────────────────────── T-C
def test_lidar_metrics_are_never_overwritten_by_marker():
    lidar_metrics = {"n_used": 40, "rms": 0.05, "bias": 0.01, "max_abs": 0.09}
    tracker = _Tracker()
    session = _session(tracker, fwd_metrics=lidar_metrics, source="lidar")

    session._consume_forward_metrics_once()

    assert tracker.calls == 0, "lidar 경로에서 marker 추출이 일어났다"
    assert session._fwd_metrics is lidar_metrics
    assert session._stats_metric_kwargs()["fwd_metrics_source"] == "lidar"


# ────────────────────────────────────────────────────────────────────── T-C2
def test_lidar_mode_early_abort_does_not_consume_marker_frames():
    """F1 (Codex `20260831_163652`) — lidar 모드는 metrics 가 채워지기 **전에** abort 로
    들어오는 경로가 있다(`final.action != "success"`, settle 실패, guard/timeout).
    `_fwd_metrics is None` 검사만으로는 막히지 않으므로 센서 출처를 직접 확인해야 한다.
    """
    tracker = _Tracker()
    session = _session(tracker, fwd_metrics=None, forward_source="lidar_wall")

    session._consume_forward_metrics_once()

    assert tracker.calls == 0, "lidar 모드인데 marker 프레임을 지표로 소비했다"
    assert tracker.stop_calls == 1, "수집을 정리하지 않았다"
    assert session._fwd_metrics is None
    assert session._fwd_metrics_source == "", \
        "lidar 모드 trial 이 marker_abort 로 표시됐다"
    assert session._fwd_truncated is False
    kwargs = session._stats_metric_kwargs()
    assert math.isnan(kwargs["d_lat_bias"])
    assert kwargs["fwd_metrics_source"] == ""


# ─────────────────────────────────────────────────────────────────────── T-D
def test_double_consume_does_not_clobber():
    tracker = _Tracker()
    session = _session(tracker)

    session._consume_forward_metrics_once()
    first = session._fwd_metrics
    tracker.empty = True                # 두 번째 추출은 빈 dict 를 돌려줄 것이다
    session._consume_forward_metrics_once()

    assert tracker.calls == 1, "두 번 소비했다"
    assert session._fwd_metrics is first
    assert math.isfinite(session._stats_metric_kwargs()["d_lat_bias"])


# ─────────────────────────────────────────────────────────────────────── T-E
def test_extraction_failure_falls_back_to_stop_collecting():
    tracker = _Tracker(raises=True)
    session = _session(tracker)

    session._consume_forward_metrics_once()      # 예외를 삼켜야 한다

    assert tracker.calls == 1 and tracker.stop_calls == 1
    assert session._fwd_metrics is None
    assert session._fwd_metrics_source == ""
    assert math.isnan(session._stats_metric_kwargs()["d_lat_bias"])


# ─────────────────────────────────────────────────────────────────────── T-F
def test_zero_frames_does_not_fabricate_a_value():
    tracker = _Tracker(empty=True)
    session = _session(tracker)

    session._consume_forward_metrics_once()

    assert tracker.calls == 1
    assert session._fwd_metrics is None, "n_used=0 인데 지표를 채웠다"
    assert session._fwd_metrics_source == ""
    assert session._fwd_truncated is False
    kwargs = session._stats_metric_kwargs()
    assert math.isnan(kwargs["d_lat_bias"]) and math.isnan(kwargs["d_lat_rms"])
    assert kwargs["fwd_truncated"] is False


# ─────────────────────────────────────────────────────────────────────── T-G
def test_used_in_average_mean_equals_forward_metrics_bias():
    """sidecar 복구 도구의 전제 — 지표는 `used_in_average` 프레임의 **단순 평균**이다.

    `stop_collecting()` 은 3σ MAD rejection 을 적용하지만 `get_forward_phase_metrics()` 는
    적용하지 않는다. 이 차이가 없어지면 `tools/recover_p_bias.py` 의 재구성이 무효가 된다.
    """
    tracker = MarkerReferenceLineTracker.__new__(MarkerReferenceLineTracker)
    MarkerReferenceLineTracker.__init__(tracker)

    # 기준선을 잡는다 (init phase 평균이 ref 가 된다)
    tracker.reset_for_new_episode(episode_id=1)
    tracker.start_collecting("init")
    for _ in range(5):
        tracker.update(np.eye(3), np.array([0.0, 0.0, 4.0]), 0.0)
    assert tracker.finalize_reference_line()

    # forward phase — 한 프레임을 크게 튀게 만든다 (MAD 라면 잘려나갈 값)
    tracker.start_collecting("forward")
    offsets = [0.02, 0.04, 0.06, 0.08, 0.90, 0.10, 0.12]
    for k, dx in enumerate(offsets):
        tracker.update(np.eye(3), np.array([-dx, 0.0, 4.0 - 0.1 * k]), float(k))

    logged = [rec for rec in tracker._frame_log
              if rec.phase == "forward" and rec.marker_detected
              and rec.used_in_average]
    assert len(logged) == len(offsets)
    manual = float(np.mean([rec.d_lateral_raw for rec in logged]))

    met = tracker.get_forward_phase_metrics(max_d_lateral_m=0.5)
    assert met["n_used"] == len(offsets)
    assert abs(met["bias"] - manual) < 1e-9, (
        "지표가 used_in_average 프레임의 단순 평균이 아니다 — "
        "MAD rejection 이 끼어들면 sidecar 재구성이 무효다")
    manual_rms = float(np.sqrt(np.mean([rec.d_lateral_raw ** 2 for rec in logged])))
    assert abs(met["rms"] - manual_rms) < 1e-9
    # 튄 프레임이 살아 있어야 한다 (평균에서 잘리지 않았다는 직접 증거)
    assert met["max_abs"] > 0.5


# ─────────────────────────────────────────────────────────────────────── T-H
# C4 (Codex `20260831_210720`) — marker_lost_skip 전체 lifecycle.
# 이 경로는 buffer·stats 를 만들지 않고 원장만 `marker_lost` 로 닫는다. lifecycle 수정
# 이후 유일하게 남아 있던 미검증 경로다.
class _SkipTracker(_Tracker):
    def __init__(self, snapshot):
        super().__init__()
        self.snapshot = snapshot
        self.flushes = []

    def get_last_valid_snapshot(self):
        return self.snapshot

    def flush_frame_log(self, path, append=False):
        self.flushes.append((path, append))
        return 1


class _StepLogger:
    def __init__(self):
        self.pushes = []

    def push(self, **kw):
        self.pushes.append(kw)


class _Mdp:
    def __init__(self):
        self.calls = []

    def compute_reward(self, d_lat, a0, a1, a2):
        self.calls.append((d_lat, a0, a1, a2))
        return -1.5


class _SkipNode(_Node):
    def __init__(self, tracker):
        super().__init__(tracker)
        self.params.update({
            "ss_marker_lost_drift_dlat": 0.30,
            "ss_marker_lost_near_dist": 1.50,
            "d_lateral_terminal_reward": -100.0,
            "ss_checkpoint_every_trials": 0,
            "ss_cell_censor_limit": 2,
            "ss_buffer_success_only": False,
            "eval_mode": False,
            "ss_forward_distance_source": "marker",
        })
        self.mdp = _Mdp()
        self.events = []
        self.stats_writes = []
        self.sac_updates = 0
        self.stop_twist_calls = 0
        self._marker_frames_csv = "/dev/null/marker_frames.csv"

        class _Buffer:
            def __init__(self):
                self.pushes = []

            def push(self, *args):
                self.pushes.append(args)

        self.buffer = _Buffer()
        self._step_logger = _StepLogger()
        self._total_steps = 0
        self._total_episodes = 0
        self.attempts_recorded = []
        self._trial_uid = 7

    def _stop_twist(self):
        self.stop_twist_calls += 1

    def _log_event(self, event, message, **kwargs):
        self.events.append((event, message, kwargs))

    def _write_stats(self, *args, **kwargs):
        self.stats_writes.append((args, kwargs))

    def _do_sac_updates(self):
        self.sac_updates += 1

    def record_attempt(self, outcome, **kw):
        self.attempts_recorded.append((outcome, kw))
        self._attempt_open = False       # 실물과 같이 시도를 닫는다


def _skip_session(snapshot):
    tracker = _SkipTracker(snapshot)
    session = StationarySession.__new__(StationarySession)
    session.node = _SkipNode(tracker)
    session._fwd_metrics = None
    session._fwd_metrics_source = ""
    session._fwd_truncated = False
    session._forward_poll_timer = None
    session._trial_idx = 12
    session._condition = "C"
    session._block_idx = 0
    session._is_warmup = False
    session._prev_obs = None
    session._prev_action = None
    session._prev_raw_obs = None
    session.closed = []
    session.waits = 0
    # 실물처럼 **열려 있을 때만** 닫는다 — 무조건 기록하면 정상 완주도 폐기로 보인다
    def _close_if_open(reason, note=""):
        if getattr(session.node, "_attempt_open", False):
            session.node._attempt_open = False
            session.closed.append((reason, note))

    session._close_attempt_if_open = _close_if_open
    session._sched_pos = 0
    session._censor_streak = 0
    session._censor_streak_pos = -1
    session._block_aborts = []
    session._cell_outcomes = []
    session._cell_consumed = False
    session._abort_stats_ok = True
    session._expected_applied = np.zeros(3, dtype=np.float32)
    session._raw_action = np.zeros(3, dtype=np.float32)
    session._clip_mask = (False, False, False)
    session._pre_trial_offset = (0.0, 0.0, 8.0)
    session._last_commanded = (0.0, 0.0, 0.0)
    session._last_apply_ok = True
    session._condition = "C"
    session._is_warmup = False
    session._block_idx = 1
    session._ref_refreshed = False
    session._ref_n_frames = 20
    session._lidar_stop_command = None
    session._prev_raw_obs = np.zeros(4, dtype=np.float32)
    session._maybe_checkpoint = lambda: None
    session._save_state_durable = lambda what: True
    session.save_session_state = lambda done=False: None
    session._condition = "C"
    session._is_warmup = False
    session._schedule = lambda: ["C"] * 10        # 탐색 C 스케줄이 아니다

    def _to_wait_return():
        session.waits += 1

    session._to_wait_return = _to_wait_return
    return session, session.node, tracker


def test_marker_lost_skip_makes_no_buffer_or_stats_row():
    # 근거리 검출한계 — 마지막 유효 검출이 한계 안이고 가깝다 → drift 아님 → skip
    session, node, tracker = _skip_session(
        {"d_lateral": 0.05, "distance_m": 0.80, "yaw_deg": 1.0, "age_sec": 0.4})
    node._attempt_open = True          # 행동을 뽑은 뒤이므로 시도가 열려 있다

    session._abort_forward_with_penalty("marker_lost", d_lat=float("nan"))

    # 지표는 정확히 한 번 소비된다 (수집 버퍼가 다음 trial 로 새지 않는다)
    assert tracker.calls == 1
    assert session._fwd_metrics_source == "marker_abort"
    # buffer·stats 는 만들지 않는다
    assert node.buffer.pushes == [], "skip 경로가 buffer 에 push 했다"
    assert node.stats_writes == [], "skip 경로가 stats 행을 만들었다"
    # SAC update 도 돌지 않는다
    assert node.sac_updates == 0, "skip 경로에서 SAC update 가 돌았다"
    # 원장은 marker_lost 로 닫힌다
    assert len(session.closed) == 1
    reason, note = session.closed[0]
    assert reason == "marker_lost"
    assert "skip_buffer:marker_lost_skip" in note
    # 상태 전이와 twist 정지, frame log flush 는 한 번씩
    assert session.waits == 1
    assert node.stop_twist_calls == 1
    assert tracker.flushes == [(node._marker_frames_csv, True)]
    # 이벤트는 reward=skip 으로 남는다
    assert [e[0] for e in node.events] == ["SS_ABORT_FORWARD"]
    assert "reward=skip" in node.events[0][1]
    assert math.isnan(node.events[0][2]["reward"])


def test_adopted_failure_completes_end_to_end_and_consumes_one_cell(tmp_path):
    """채택 실패(`marker_lost_drift`)가 **예외 없이 완주**하고 cell 을 정확히 하나 소비한다.

    예전 테스트는 이 경로를 `except Exception: pass` 로 감싸 실제 회귀
    (`AttributeError: ADOPTED_OUTCOMES`)를 성공으로 처리했다(Codex `20260901_135756`).
    협력자를 명시적으로 채우고 광범위 except 를 없앤다.
    """
    session, node, tracker = _skip_session(
        {"d_lateral": 0.90, "distance_m": 3.00, "yaw_deg": 1.0, "age_sec": 0.4})
    session._prev_obs = np.zeros(4, dtype=np.float32)
    session._prev_action = np.zeros(3, dtype=np.float32)
    node._attempt_open = True
    consumed = []
    session._complete_schedule_cell = lambda outcome, stats_written=True: (
        consumed.append((outcome, stats_written)) or True)

    session._abort_forward_with_penalty("marker_lost", d_lat=float("nan"))

    assert tracker.calls == 1
    # drift 는 마지막 유효 d_lat 으로 보상을 계산한다 (skip 은 보상 계산 후 반환한다)
    assert node.mdp.calls and node.mdp.calls[0][0] == 0.90
    assert session.closed == [], "drift 인데 폐기로 닫았다"
    # buffer 에 penalty transition 이 들어가고 stats 가 쓰인다
    assert len(node.buffer.pushes) == 1
    assert len(node.stats_writes) == 1
    # 채택 실패이므로 cell 을 **정확히 하나** 소비한다
    assert consumed == [("marker_lost_drift", True)], consumed
    assert session.waits == 1
    assert node.sac_updates == 1


def test_adopted_failure_uses_the_frozen_outcome_authority():
    """`self.ADOPTED_OUTCOMES` 참조가 남아 있으면 이 경로가 AttributeError 로 끊긴다."""
    session, _node, _tracker = _skip_session(
        {"d_lateral": 0.90, "distance_m": 3.00, "yaw_deg": 1.0, "age_sec": 0.4})
    assert not hasattr(session, "ADOPTED_OUTCOMES"), \
        "클래스 속성이 남아 있다 — 정본은 EXPC.ADOPTED_OUTCOMES 다"
    session._schedule = lambda: ["C"] * 10          # 동결 아님 → legacy 허용집합
    assert "lidar_stop_success" in session._adopted_outcomes()
    import sys as _s
    _s.path.insert(0, os.path.join(PROJ, "payload_rl"))
    from payload_rl import exploratory_c as EXPC
    session._schedule = lambda: list(EXPC.SEQUENCE)  # 동결 → marker 3종만
    assert "lidar_stop_success" not in session._adopted_outcomes()
    assert set(session._adopted_outcomes()) == set(EXPC.ADOPTED_OUTCOMES)


# ── S2 회귀 — marker_lost_skip 도 블록 검열 카운터를 탄다 ───────────────────
def test_marker_lost_skip_feeds_the_block_censor_counter(tmp_path):
    """Codex S2 — 이 경로가 `_censor_and_return()` 을 거치지 않아 카운터를 우회했다."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
    from payload_rl import exploratory_c as EXPC

    near = {"d_lateral": 0.05, "distance_m": 0.80, "yaw_deg": 1.0, "age_sec": 0.4}
    session, node, tracker = _skip_session(near)
    session._condition = "A1"
    session._schedule = lambda: list(EXPC.SEQUENCE)     # 동결 스케줄
    session._sched_pos = 3
    session._session_state_path = lambda: os.path.join(str(tmp_path), "state.json")
    session._block_abort_path = lambda: os.path.join(str(tmp_path),
                                                     "block_aborts.jsonl")
    session.save_session_state = lambda done=False: open(
        session._session_state_path(), "w").write(json.dumps({
            "sched_pos": session._sched_pos,
            "censor_streak": session._censor_streak,
            "censor_streak_pos": session._censor_streak_pos,
            "block_aborts": list(session._block_aborts)}))

    session._abort_forward_with_penalty("marker_lost", d_lat=float("nan"))
    assert session._censor_streak == 1, "첫 skip 이 카운터를 타지 않았다"
    assert session._sched_pos == 3

    # 같은 cell 두 번째 → 블록 중단
    session._fwd_metrics = None
    session._fwd_metrics_source = ""
    session._abort_forward_with_penalty("marker_lost", d_lat=float("nan"))
    assert session._sched_pos == 6, "두 번째 skip 후 블록이 중단되지 않았다"
    assert any(e == "SS_BLOCK_ABORTED" for e, _, _ in node.events)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
