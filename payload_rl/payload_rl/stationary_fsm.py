#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/stationary_fsm.py

정지 보정 bandit SAC 의 FSM + 세션 루프.

SacCalibratorNode (sac_calibrator.py) 의 공통 인프라(센서 snapshot, marker_tracker,
agent, buffer, twist 제어, obs 추출 등)를 그대로 재사용한다. FSM/step 로직만 여기서
따로 관리한다.

Trial 구조 (bandit, horizon=1):
  Trial i:
    1. Standstill       로봇 정지, obs 여러 프레임 평균 수집 (reference line 도 같이)
    2. Decide           policy 로 action 결정, Δoffset 적용 (V60 파라미터 반영)
    3. Forward          walk 모드로 D meter 전진 (시간이 아니라 거리 기준)
    4. Measure          정지+전진 중 모은 d_lateral 의 RMS 로 reward 계산
    5. Buffer push      (obs, action, reward, next_obs=zeros, terminal=True)
    6. SAC update       배치가 쌓였으면 n_updates 회 학습
    7. Wait return      로봇을 수동으로 초기 위치에 복귀시킨 뒤 서비스 재호출 → 다음 trial

세션 (N trials):
  /payload_rl/start_session 서비스 호출로 시작. trial 사이마다 수동 복귀를
  기다린다 (ST_WAIT_RETURN).
"""

import json
import hashlib
import math
import os
import time
from typing import Optional

import numpy as np

from payload_rl.collection_integrity import (
    OUTCOME_RETAINED, check_commanded_action,
)
from payload_rl.mdp import OBS_DIM, ACTION_DIM
from payload_rl.lidar_wall_guard import (
    LidarSettleConfig, LidarSettleMonitor, LidarTrajectoryAccumulator,
    LidarWallConfig, LidarWallGuard, aggregate_lidar_reference,
    marker_matched_endpoint,
)

NAN = float("nan")


# ──────────────────────────────────────────────
# Stationary FSM 상태
# ──────────────────────────────────────────────
SS_IDLE = "SS_IDLE"                  # 세션 대기
SS_STANDSTILL = "SS_STANDSTILL"      # obs 평균 수집 중 (baseline reference + obs)
SS_DECIDE = "SS_DECIDE"              # 순간 상태 (action 결정 + 적용)
SS_FORWARD = "SS_FORWARD"            # 전진 중 (마커 프레임 수집)
SS_MEASURE = "SS_MEASURE"            # 순간 상태 (d_lat RMS + reward + buffer + update)
SS_WAIT_RETURN = "SS_WAIT_RETURN"    # 다음 trial 위해 수동 복귀 대기
SS_EMERGENCY = "SS_EMERGENCY"        # 넘어짐/불안정, 사람 복구 필요
SS_DONE = "SS_DONE"                  # 세션 종료


class StationarySession:
    """SacCalibratorNode 에 attach 되는 세션 manager.

    owner Node 가 제공해야 하는 hook/속성:
      - get_logger(), create_timer(period, cb), destroy_timer(t)
      - _p(name)                       파라미터 조회
      - _get_obs() -> np.ndarray(32D)
      - _apply_action(action)          action 적용 (Δoffset → 누적 → V60 set_param)
      - _start_twist(lin_x), _stop_twist(), _ensure_walk_mode()
      - _select_action(state), _do_sac_updates(), _save_checkpoint()
      - marker_tracker                 MarkerReferenceLineTracker
      - buffer                         ReplayBuffer
      - _step_logger                   StepTransitionLogger
      - mdp                            CalibrationMDP (bandit 설정)
      - _offset_x, _offset_y, _payload_mass
      - _total_steps, _total_episodes
      - _log_event(tag, msg, **kw)

    marker 프레임이 들어올 때마다 Node 가 on_marker_frame() 을 부를 필요는 없다.
    collecting=True 면 marker_tracker 가 알아서 누적한다.
    """

    def __init__(self, node):
        self.node = node
        self._state = SS_IDLE

        # Session state
        self._trial_idx = 0                # 현재 trial (1..N)
        self._session_trials = 0           # 세션 총 trial 수
        self._session_start_time = 0.0

        # Trial-local state
        self._trial_start_time = 0.0
        self._forward_motion_start_monotonic = NAN
        self._forward_motion_start_wall_time = NAN
        self._prev_obs: Optional[np.ndarray] = None   # 35D (obs+zeros action, K=1)
        self._prev_raw_obs: Optional[np.ndarray] = None  # 32D raw obs (for step_logger)
        self._prev_action: Optional[np.ndarray] = None
        self._standstill_buf: list = []
        self._standstill_timer = None
        self._standstill_end_time: float = 0.0   # 명시 초기화
        self._forward_start_fwd: Optional[float] = None
        self._forward_poll_timer = None
        self._marker_lost_count = 0        # 전진 중 마커 연속 미검출 카운터
        self._dlat_over_count = 0          # d_lat 한계 연속 초과 카운터 (outlier 가드)
        self._dlat_last_det_t = 0.0        # 위 카운터가 마지막으로 센 검출 프레임의 시각
        self._last_dlat_log: float = 0.0   # 1Hz 진단 로그 타임스탬프
        self._lidar_wall_guard = None
        self._lidar_phase = "forward"
        self._lidar_settle_monitor = None
        self._lidar_stop_command = None
        self._lidar_final_time = NAN
        self._lidar_initial_yaw_deg = NAN
        self._lidar_initial_dlat = NAN
        self._lidar_trajectory = None
        # Trial 시작 시 offset snapshot — fall 시 revert 용
        self._pre_trial_offset = (0.0, 0.0, 0.0)

        # ── 조건 전환 (RCB 평가) ──
        # 프로세스 시작 후 로봇에 보정값을 한 번이라도 실제로 밀어넣었는가.
        # False 인 동안은 노드의 내부 상태가 로봇의 실제 상태와 일치한다고 믿을 수 없다
        # (노드 기동 시 _offset_* 가 init 파라미터로 세팅되므로 "바뀐 게 없다" 판정이 나서
        #  첫 trial 의 apply 가 스킵됐고, 로봇은 직전 세션 설정을 그대로 들고 측정을 받았다).
        self._offsets_pushed = False
        self._condition = ""               # 이 trial 의 조건 라벨. "" = 조건 모드 off
        self._block_idx = -1               # 스케줄 블록 번호 (1-based). 조건 모드에서만 유효
        self._is_warmup = False
        self._sched_pos = 0                # 스케줄 소비 위치. 측정 성공한 trial 만 소비한다

        # ── 기준선 재고정 결과 (trial 마다 갱신) ──
        # 이 trial 의 d_lateral 이 walk 진입 후 재고정한 기준선 기준인지, standstill 시점
        # 기준선 기준인지. stats CSV 에 남겨 사후 층화 분석이 가능하게 한다.
        self._ref_refreshed = False
        self._ref_n_frames = -1
        # 이 trial 의 전진 구간 지표 dict (marker_tracker.get_forward_phase_metrics)
        # 출처와 절단 여부를 함께 들고 다닌다 — 값만 남기면 정상 4m 측정과 조기종료
        # 측정을 사후에 구별할 수 없다 (2026-08-31 결정). 소비는 **한 번**이다.
        self._fwd_metrics = None
        self._fwd_metrics_source = ""
        self._fwd_truncated = False

    # ═══════════════════════════════════════════
    # Public API — Node 가 호출
    # ═══════════════════════════════════════════

    @property
    def state(self) -> str:
        return self._state

    def start_session(self, n_trials: int, force_new: bool = False) -> None:
        """세션 시작 또는 **재개** — 첫/다음 trial 자동 진입.

        중단([s])·전도 복구 후에도 이 경로로 돌아온다. 그때 스케줄 위치를 0 으로 되돌리면
        조건 순서가 처음부터 반복돼 블록 균형이 깨지므로(같은 block_idx 에 6 trial 이 들어간다),
        진행 중인 세션이 있으면 **리셋하지 않고 이어서 간다.** 처음부터 다시 하려면
        `force_new=True` ([n] 키 두 번 / `/payload_rl/new_session`).
        """
        if self._state not in (SS_IDLE, SS_DONE):
            self.node.get_logger().warn(
                f"start_session 무시 (state={self._state})")
            return
        # 표집 provenance 를 먼저 세운다 — 전량 무작위 세션에서 `ss_action_seed` 가 미지정이면
        # 시작하지 않는다. 기본값을 주면 "seed 없음" 세션이 조용히 통과해 provenance 가 거짓이 된다.
        prov_err = self.node.ensure_collection_provenance()
        if prov_err:
            self.node.get_logger().error(f"세션을 시작하지 않는다 — {prov_err}")
            self.node._log_event("SS_SESSION_REFUSED", f"provenance:{prov_err[:60]}")
            return
        # 기준선은 walk 진입 후 한 번만 정한다(정지 구간 확정은 폐지). 그 단계를 끄면
        # 어느 trial 도 d_lateral 을 낼 수 없으므로, 세션을 시작하기 전에 막는다.
        refresh_sec = float(self.node._p("ss_ref_refresh_sec"))
        if refresh_sec <= 0:
            self.node.get_logger().error(
                f"ss_ref_refresh_sec={refresh_sec} — 세션을 시작하지 않는다. "
                "이 값이 기준선을 정하는 유일한 단계다 (정지 구간 기준선 폐지). "
                "양수로 설정하고 다시 호출할 것")
            self.node._log_event("SS_SESSION_REFUSED",
                f"ss_ref_refresh_sec={refresh_sec}")
            return

        sched = self._schedule()
        # 이미 끝난 세션에서 [f] 를 누른 경우(SS_DONE)는 재개가 아니라 새 세션이다.
        # R120 계약(행동 표)이 있으면 **판정 함수**에 위임한다 — `_trial_idx` 는 폐기를 포함해
        # 올라가므로 "119 valid / 125 시도" 에서 중단 후 재시작하면 새 세션으로 오인됐다
        # (Codex `20260825_180401` 결함 2).
        if getattr(self.node, "_action_schedule", None) is not None:
            has_remaining = (self.session_stop_decision()[0] == "continue")
        elif sched:
            has_remaining = self._sched_pos < len(sched)
        else:
            has_remaining = self._trial_idx < self._session_trials
        resuming = ((not force_new)
                    and (self._sched_pos > 0 or self._trial_idx > 0)
                    and has_remaining)

        # R120 계약에서 force_new 는 원장이 비어 있을 때만 허용한다. 같은 results 디렉토리에서
        # "새" 세션이 이전 n_retained·시도·draw 를 물려받으면 즉시 완료될 수 있다
        # (Codex `20260825_180401` 결함 4).
        if force_new and getattr(self.node, "_action_schedule", None) is not None:
            led = getattr(self.node, "_censor_ledger", None)
            if led is not None and (led.n_attempted > 0 or led.pending):
                # **회전은 제거했다** (Codex `20260825_182521` F3). 원장만 새로 만들어도
                # `node.buffer`·stats/step CSV·checkpoint 같은 세션 산출물이 그대로 남아
                # 120 valid 모집단이 섞일 수 있다. R120 은 **fresh results_dir + fresh 프로세스**
                # 만 허용한다.
                self.node.get_logger().error(
                    f"[STATIONARY] 새 세션을 시작하지 않는다 — 원장에 이미 "
                    f"{led.n_attempted} 시도(보존 {led.n_retained}, 미확정 {len(led.pending)})가 "
                    "있다. **새 results_dir 로 새 프로세스**를 띄울 것 (원장만 비우면 buffer·"
                    "stats·checkpoint 가 섞인다)")
                self.node._log_event("SS_SESSION_REFUSED",
                    f"force_new_with_ledger attempted={led.n_attempted}")
                return

        if force_new and (self._sched_pos > 0 or self._trial_idx > 0):
            self.node.get_logger().warn(
                f"[STATIONARY] 새 세션 시작 — 진행 중이던 위치를 버린다 "
                f"(trial {self._trial_idx}, 스케줄 {self._sched_pos}/{len(sched)})")
            self.node._log_event("SS_SESSION_RESET",
                f"dropped_trial={self._trial_idx} dropped_pos={self._sched_pos}")

        if not resuming:
            self._session_trials = max(1, n_trials)
            self._trial_idx = 0
            self._sched_pos = 0
        else:
            # 재개 시 총 trial 수는 처음 값을 유지한다 (파라미터가 바뀌었어도)
            self._session_trials = max(self._session_trials, 1)
        self._session_start_time = time.time()

        if sched:
            self.node.get_logger().info(
                f"[STATIONARY] 조건 스케줄 {len(sched)}칸: "
                f"{','.join(sched[:12])}{' ...' if len(sched) > 12 else ''} "
                f"(warm-up {int(self.node._p('ss_warmup_trials'))} trial 은 소비하지 않음)")
        if resuming:
            block_now = self._sched_pos // 3 + 1 if sched else -1
            msg = (f"세션 재개 — 다음 trial #{self._trial_idx + 1}, "
                   f"스케줄 {self._sched_pos}/{len(sched)}"
                   + (f" (블록 {block_now})" if sched else ""))
            self.node.get_logger().warn(f"[STATIONARY] {msg}")
            print(f"\n  >>> [STATIONARY] {msg}\n"
                  f"      (처음부터 다시 하려면 [n] 두 번 — 스케줄 위치가 버려진다)\n")
            self.node._log_event("SS_SESSION_RESUME",
                f"trial={self._trial_idx} sched_pos={self._sched_pos}/{len(sched)}")
        else:
            self.node.get_logger().info(
                f"[STATIONARY] 세션 시작 — 총 {self._session_trials} trials")
            self.node._log_event("SS_SESSION_START", f"n_trials={self._session_trials}")
        self._begin_next_trial()

    # ── 검열 원장 배선 (사전등록 §7 T10·T11, 2026-08-25) ────────────────────────
    # 규칙: **행동을 뽑은 순간부터 시도가 존재한다.** `_do_decide` 가 `_prev_action` 을 정하고
    # `_attempt_open=True` 로 표시하며, 보존/폐기 어느 쪽이든 정확히 한 번 기록하고 draw 를
    # 소비한다. decide 이전에 중단된 경로는 표를 소비하지 않았으므로 기록하지 않는다.
    def _close_attempt_if_open(self, reason: str, note: str = "") -> None:
        """열린 attempt 를 **그 종료 지점에서** 원래 메타데이터로 닫는다.

        다음-decide 알람은 backstop 일 뿐이다 — 너무 늦고, 안 돌 수도 있고,
        `trial_idx-1`·다음 조건을 쓰므로 메타데이터가 틀린다
        (Codex `20260825_172600` 결함 3).
        """
        if not getattr(self.node, "_attempt_open", False):
            return
        self.node.record_attempt(reason, trial_idx=self._trial_idx,
                                 condition=self._condition,
                                 commanded=getattr(self, "_last_commanded", None),
                                 apply_ok=getattr(self, "_last_apply_ok", None),
                                 note=note)

    def _censor_and_return(self, reason: str, note: str = "") -> None:
        """폐기 사유를 원장에 남기고 WAIT_RETURN 으로 돌아간다."""
        self.node.record_attempt(reason, trial_idx=self._trial_idx,
                                 condition=self._condition,
                                 commanded=getattr(self, "_last_commanded", None),
                                 apply_ok=getattr(self, "_last_apply_ok", None),
                                 note=note)
        self._to_wait_return()

    def discard_current_trial(self, reason: str = "user_discard") -> str:
        """진행 중인 trial 을 버리고 WAIT_RETURN 으로 간다. 스케줄은 소비하지 않는다.

        용도 두 가지:
          - 휴식·배터리 교체 직후 첫 trial 을 측정에 쓰지 않는다 (프로토콜 §7.1)
          - 측정 중 이상을 발견했을 때 그 trial 만 버린다
        `[s]`(abort) 는 세션을 IDLE 로 되돌리므로 이 용도로 쓸 수 없다 (재개 시 위치는
        보존되지만 세션 상태가 흔들린다). 그래서 별도 경로를 둔다.
        """
        if self._state not in (SS_STANDSTILL, SS_DECIDE, SS_FORWARD, SS_MEASURE):
            return f"버릴 trial 이 없다 (state={self._state})"
        prev_state = self._state
        self._cancel_timers()
        try:
            self.node._stop_twist()
        except Exception as e:
            self.node.get_logger().debug(f"discard: stop_twist 실패: {e}")
        try:
            self.node.marker_tracker.stop_collecting()
        except Exception as e:
            self.node.get_logger().debug(f"discard: stop_collecting 실패: {e}")
        # 수집한 프레임은 남긴다 (검출률 진단 자료)
        try:
            self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"discard: flush_frame_log 실패: {e}")

        # 원장에 폐기를 남긴다 (행동을 뽑은 trial 이면). buffer 에는 넣지 않는다.
        self.node.record_attempt(reason if reason in ("user_discard", "melon_load_changed")
                                 else "other",
                                 trial_idx=self._trial_idx, condition=self._condition,
                                 commanded=getattr(self, "_last_commanded", None),
                                 apply_ok=getattr(self, "_last_apply_ok", None),
                                 note="" if reason in ("user_discard", "melon_load_changed")
                                      else f"discard:{reason}")
        # stats 에는 조건 라벨과 함께 1행 남겨 폐기를 셀 수 있게 한다.
        try:
            self.node._episode_step = 1
            roll = float(self._prev_raw_obs[0]) if self._prev_raw_obs is not None else NAN
            pitch = float(self._prev_raw_obs[1]) if self._prev_raw_obs is not None else NAN
            self.node._write_stats(
                reason=f"{reason}_{prev_state}", ep_reward=0.0,
                d_mean=NAN, d_max=NAN,
                trial_uid=self.node._trial_uid, condition=self._condition,
                block_idx=self._block_idx, warmup=self._is_warmup,
                roll_deg=roll, pitch_deg=pitch,
                ref_refreshed=self._ref_refreshed,
                ref_n_frames=self._ref_n_frames,
                **self._stats_metric_kwargs())
        except Exception as e:
            self.node.get_logger().error(f"stats write (discard) 실패: {e}")

        self.node._log_event("SS_TRIAL_DISCARD",
            f"trial={self._trial_idx} uid={self.node._trial_uid} "
            f"cond={self._condition or '-'} state={prev_state} reason={reason}")
        self.node.get_logger().warn(
            f"[STATIONARY] trial #{self._trial_idx} 폐기 (조건 {self._condition or '-'} "
            f"유지, 스케줄 미소비) — 복귀 후 [f] 로 같은 조건 재시행")
        self._to_wait_return()
        return f"trial {self._trial_idx} 폐기 (스케줄 {self._sched_pos} 유지)"

    def on_service_call(self) -> str:
        """start_session 서비스가 IDLE 이 아닌 state 에서 호출됐을 때:
        - WAIT_RETURN → 다음 trial 시작
        - EMERGENCY → 복구 확인 + IDLE 복귀
        - 그 외 → 경고
        """
        if self._state == SS_WAIT_RETURN:
            self._begin_next_trial()
            return f"trial {self._trial_idx}/{self._session_trials} 시작"
        if self._state == SS_EMERGENCY:
            self.clear_emergency()
            return "EMERGENCY 해제 — IDLE 로 복귀. [f] 로 새 세션 시작."
        return f"무시됨 (state={self._state})"

    def abort(self) -> None:
        """[s] 키: 현재 trial/세션 즉시 중단하고 IDLE 로. 노드는 유지.
        불완전 transition 이라 buffer push 는 안 하고, stats/marker_frames 만 남긴다."""
        if self._state in (SS_IDLE, SS_DONE):
            self.node.get_logger().info("[STATIONARY] 이미 IDLE")
            return
        prev_state = self._state
        self.node.get_logger().warn(
            f"[STATIONARY] 중단 요청 — state={prev_state}, trial={self._trial_idx}")
        self._cancel_timers()
        try:
            self.node._stop_twist()
        except Exception as e:
            self.node.get_logger().debug(f"abort: stop_twist 실패: {e}")
        try:
            self.node.marker_tracker.stop_collecting()
        except Exception as e:
            self.node.get_logger().debug(f"abort: stop_collecting 실패: {e}")

        # marker frame flush (수집한 raw 데이터는 남긴다)
        try:
            self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"abort: flush_frame_log 실패: {e}")

        # stats CSV row 기록 (user_abort 로 표시, reward/d_lat 은 NaN 대신 0)
        try:
            self.node._episode_step = 1
            # 조건 라벨을 같이 남긴다 — 없으면 조건별 성공률 집계에서 이 행의 출처를 알 수 없다
            self.node._write_stats(
                reason=f"user_abort_{prev_state}",
                ep_reward=0.0, d_mean=0.0, d_max=0.0,
                trial_uid=self.node._trial_uid, condition=self._condition,
                block_idx=self._block_idx, warmup=self._is_warmup,
                ref_refreshed=self._ref_refreshed,
                ref_n_frames=self._ref_n_frames,
                **self._stats_metric_kwargs())
        except Exception as e:
            self.node.get_logger().error(f"stats write (abort) 실패: {e}")

        self.node._log_event("SS_ABORT",
            f"state={prev_state} trial={self._trial_idx}")
        self._close_attempt_if_open("user_discard", note="session_abort")
        self._state = SS_IDLE

    def clear_emergency(self) -> None:
        """EMERGENCY → IDLE. 사용자가 로봇 복구 확인 후 호출."""
        if self._state != SS_EMERGENCY:
            return
        self.node.get_logger().info("[STATIONARY] 복구 확인 — IDLE 로 복귀")
        self.node._log_event("SS_RECOVERED",
            f"trial={self._trial_idx}")
        self._state = SS_IDLE

    # ═══════════════════════════════════════════
    # Safety — fall detection + emergency handling
    # ═══════════════════════════════════════════

    def _check_safety(self) -> bool:
        """safety 위반 시 handle_fall 호출. 위반이면 True 반환 (caller 는 즉시 복귀)."""
        if getattr(self, "_melon_trial_ack", None) is not None:
            ready, reason = self._melon_load_ready(require_same_trial=True)
            if not ready:
                self.node.get_logger().error(f"[MELON LOAD CHANGED] {reason} — trial 폐기")
                self.discard_current_trial("melon_load_changed")
                return True
        reason = self.node._check_safety()
        if reason is None:
            return False
        self._handle_fall(reason)
        return True

    def _handle_fall(self, reason: str) -> None:
        """Fall 감지 시 통합 처리:
        1. twist 정지 + 타이머 취소
        2. offset 을 trial 시작 전 값으로 revert
        3. buffer 에 penalty transition push (학습용)
        4. SS_EMERGENCY 진입 후 사람 복구 대기
        """
        prev_state = self._state
        self.node.get_logger().error(
            f"[STATIONARY] FALL DETECTED ({reason}) at {prev_state} "
            f"— 비상 정지")
        self._cancel_timers()
        try:
            self.node._stop_twist()
        except Exception as e:
            self.node.get_logger().debug(f"fall: stop_twist 실패: {e}")

        # offset 을 trial 시작 전 상태로 revert. 값이 그대로면 apply 생략.
        # (standstill 단계 fall 처럼 action 적용 전이면 _apply_offset 3회가 괜한 블로킹이 됨)
        try:
            ox, oy, om = self._pre_trial_offset
            cur = (self.node._offset_x, self.node._offset_y, self.node._payload_mass)
            if cur != (ox, oy, om):
                self.node._offset_x = ox
                self.node._offset_y = oy
                self.node._payload_mass = om
                self.node._apply_offset(ox, oy, om)
                self.node.get_logger().warn(
                    f"  offset revert → ({ox:+.3f}, {oy:+.3f}), mass={om:.2f}kg")
            else:
                self.node.get_logger().warn(
                    "  offset 변화 없음 — revert skip")
        except Exception as e:
            self.node.get_logger().warn(f"offset revert 실패: {e}")

        # Buffer 에 fall transition push (action 이 확정된 이후 단계에서만)
        if (prev_state in (SS_DECIDE, SS_FORWARD)
                and self._prev_obs is not None
                and self._prev_action is not None):
            try:
                fall_reward = float(self.node._p("ss_fall_reward"))
                next_state = np.zeros_like(self._prev_obs)
                record_failure = (not self.node._p("eval_mode") and
                                  not self.node._p("ss_buffer_success_only"))
                if record_failure:
                    self.node.buffer.push(
                        self._prev_obs, self._prev_action, fall_reward,
                        next_state, True, 0.0)
                    self.node._total_steps += 1
                    self.node._total_episodes += 1
                    # fall transition 도 buffer 에 들어가므로 **보존**이다.
                    self.node.record_attempt(
                        OUTCOME_RETAINED, trial_idx=self._trial_idx,
                        condition=self._condition,
                        commanded=getattr(self, "_last_commanded", None),
                        apply_ok=getattr(self, "_last_apply_ok", None),
                        note=f"fall:{reason}")
                self.node.get_logger().warn(
                    f"  fall transition → buffer (reward={fall_reward:+.1f})")

                # step logger mirrors the replay inclusion contract.
                if record_failure:
                    self.node._step_logger.push(
                        ep_id=self._trial_idx, step_idx=1,
                        prev_obs=self._prev_raw_obs,
                        action=self._prev_action,
                        reward=fall_reward,
                        next_obs=np.zeros(OBS_DIM, dtype=np.float32),
                        d_lateral=NAN,
                        terminal=True, truncated=False, success=False,
                        offset_x=self.node._offset_x,
                        offset_y=self.node._offset_y,
                        payload_mass=self.node._payload_mass,
                    )
                    self.node._step_logger.flush_episode(end_reason=f"fall_{reason}")
            except Exception as e:
                self.node.get_logger().warn(f"fall transition push 실패: {e}")

        # 수집 중이던 marker frame 은 진단용으로 저장
        try:
            self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"fall: flush_frame_log 실패: {e}")
        # training_stats row
        try:
            fall_reward = float(self.node._p("ss_fall_reward"))
            self.node._episode_step = 1
            self.node._write_stats(
                reason=f"fall_{reason}", ep_reward=fall_reward,
                d_mean=0.0, d_max=0.0)
        except Exception as e:
            self.node.get_logger().error(f"stats write (fall) 실패: {e}")

        self.node._log_event("SS_FALL",
            f"trial={self._trial_idx} state={prev_state} reason={reason}")

        # fall transition 도 buffer 에 들어갔으니 checkpoint
        self._maybe_checkpoint()

        # fall transition 이 buffer 에 들어갔으면 위 push 경로가 이미 보존으로 기록했다.
        # 안 들어갔으면(eval_mode / success_only) 폐기로 닫는다.
        self._close_attempt_if_open("emergency_abort", note=f"fall:{reason}")
        self._state = SS_EMERGENCY
        self.node.get_logger().error(
            "\n  ============================================\n"
            "  로봇을 세운 뒤 [f]/Enter 또는 서비스 호출\n"
            "  → EMERGENCY 해제 + IDLE 복귀\n"
            "  ============================================\n")

    # ═══════════════════════════════════════════
    # Internal — FSM transitions
    # ═══════════════════════════════════════════

    def _to_wait_return(self) -> None:
        """WAIT_RETURN 진입. 수동 복귀 중 안전을 위해 offset/mass 를 중립으로 되돌린다.

        복귀 도중 전도가 난 적이 있어, trial 의 실험 offset 을 복귀 구간까지 끌고
        가지 않는다 (one-shot bandit 모드 한정. contextual 은 누적 유지가 설계 의도).
        기록(buffer/step_logger/stats)은 이 호출 전에 끝나 있어야 한다.
        """
        if bool(self.node._p("ss_reset_offset_each_trial")):
            ox0 = float(self.node._p("init_offset_x"))
            oy0 = float(self.node._p("init_offset_y"))
            m0 = float(self.node._p("payload_mass"))
            if (self.node._offset_x, self.node._offset_y,
                    self.node._payload_mass) != (ox0, oy0, m0):
                self.node._offset_x = ox0
                self.node._offset_y = oy0
                self.node._payload_mass = m0
                self.node._apply_offset(ox0, oy0, m0)
                self.node.get_logger().info(
                    f"  복귀 안전 — offset 중립 복귀 "
                    f"({ox0:+.3f}, {oy0:+.3f}, {m0:.2f}kg)")
        self._state = SS_WAIT_RETURN

        # 조작자 차례다. 로그가 계속 흐르는 터미널에서 이 순간을 놓치면 세션이 그냥
        # 멈춰 있게 되므로, 다른 줄과 확실히 구별되게 찍는다. 다음 조건도 같이 보여
        # 복귀시키는 동안 준비를 겹칠 수 있게 한다.
        nxt = self._next_condition_preview()
        sched = self._schedule()
        if nxt and sched:
            nxt_sweep = self._sweep_index(nxt)
            mark = ("◈" if nxt_sweep is not None
                    else {"A": "■", "B": "▲", "C": "●"}.get(nxt, "?"))
            what = (f"sweep 수준 {nxt_sweep}" if nxt_sweep is not None
                    else {"A": "무보정", "B": "고정 보정",
                          "C": "RL 보정"}.get(nxt, ""))
            ox, oy, om = self._condition_offsets(nxt)
            done, tot = min(self._sched_pos, len(sched)), len(sched)
            nxt_warm = (self._trial_idx + 1) <= int(
                self.node._p("ss_warmup_trials"))
            self.node.get_logger().info(
                f"\n{'═' * 68}\n"
                f"  ▶ 조작자 차례 — 로봇을 출발점으로 복귀시킨 뒤 [f] 또는 Enter\n"
                f"     다음: {mark} 조건 {nxt} ({what})"
                f"{'  · WARM-UP' if nxt_warm else ''}"
                f"   출발 ({ox:+.3f}, {oy:+.3f}) {om:.1f}kg\n"
                f"     스케줄 {done}/{tot} 완료   남은 {tot - done}칸\n"
                f"{'═' * 68}")
        else:
            self.node.get_logger().info(
                f"\n{'═' * 68}\n"
                f"  ▶ 조작자 차례 — 로봇을 출발점으로 복귀시킨 뒤 [f] 또는 Enter\n"
                f"{'═' * 68}")

    # ═══════════════════════════════════════════
    # 세션 진행 상태 저장/복원 (노드 재시작 대비)
    # ═══════════════════════════════════════════

    def _session_state_path(self) -> str:
        base = os.path.expanduser(str(self.node._p("results_dir")))
        return os.path.join(base, "stationary_session_state.json")

    def save_session_state(self, done: bool = False) -> None:
        """스케줄 위치를 파일에 남긴다. 노드가 죽어도 이어서 갈 수 있게.

        checkpoint 에 얹지 않는 이유 — 평가 모드는 meta/buffer 를 저장·복원하지 않고
        (`_load_checkpoint` 의 `is_eval` 분기), checkpoint 는 5 trial 마다만 쓴다.
        스케줄 위치는 **매 trial** 최신이어야 하므로 작은 JSON 을 따로 쓴다.
        """
        try:
            melon_path = self._melon_schedule_path()
            data = {
                "schedule": str(self.node._p("ss_eval_schedule")).strip(),
                "sched_pos": int(self._sched_pos),
                "trial_idx": int(self._trial_idx),
                "trial_uid": int(self.node._trial_uid),
                "session_trials": int(self._session_trials),
                "warmup_trials": int(self.node._p("ss_warmup_trials")),
                "done": bool(done),
                "updated_at": time.time(),
                "process_ts": getattr(self.node, "_ts", ""),
                "melon_schedule_path": os.path.abspath(melon_path) if melon_path else "",
                "melon_schedule_sha256": self._file_sha256(melon_path),
                # 표 소비 위치와 표 provenance — 재시작 등가성의 핵심이다. seed 만 복원하면
                # draw 0 으로 되돌아가고, 폐기가 draw 를 소비하므로 trial 번호로는 알 수 없다.
                "action_draw_index": int(getattr(self.node, "_action_draw_index", 0)),
                "action_schedule": self.node.action_schedule_provenance(),
            }
            path = self._session_state_path()
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp, path)   # 쓰는 중에 죽어도 반쪽 파일이 남지 않게
        except Exception as e:
            self.node.get_logger().warn(f"세션 상태 저장 실패: {e}")

    def load_session_state(self) -> None:
        """노드 기동 시 호출. 끝나지 않은 세션이 있으면 위치를 복원한다.

        복원해도 곧바로 진행하지 않는다 — state 는 SS_IDLE 이고, 사용자가 [f] 를 누르면
        `start_session` 의 재개 경로로 들어간다. 스케줄 문자열이 다르면 위치가 의미 없으므로
        복원하지 않는다.
        """
        path = self._session_state_path()
        if not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:
            self.node.get_logger().warn(f"세션 상태 읽기 실패: {e}")
            return
        if data.get("done"):
            return
        cur_sched = str(self.node._p("ss_eval_schedule")).strip()
        if str(data.get("schedule", "")) != cur_sched:
            self.node.get_logger().warn(
                "이전 세션 상태가 있지만 ss_eval_schedule 이 다르다 — 위치를 복원하지 않는다. "
                f"(파일 {len(str(data.get('schedule','')).split(','))}칸 vs "
                f"현재 {len(cur_sched.split(',')) if cur_sched else 0}칸)")
            return
        melon_path = self._melon_schedule_path()
        if (str(data.get("melon_schedule_path", "")) !=
                (os.path.abspath(melon_path) if melon_path else "") or
                str(data.get("melon_schedule_sha256", "")) != self._file_sha256(melon_path)):
            self.node.get_logger().warn("이전 세션의 참외 schedule 경로/hash가 달라 복원하지 않는다")
            return
        pos = int(data.get("sched_pos", 0))
        idx = int(data.get("trial_idx", 0))
        if pos <= 0 and idx <= 0:
            return
        # 표 provenance 가 다르면 draw 위치를 복원하지 않는다 — 다른 표의 위치는 의미가 없다.
        saved_sched = data.get("action_schedule") or {}
        cur_prov = self.node.action_schedule_provenance()
        if saved_sched or cur_prov:
            if (saved_sched.get("seed") == cur_prov.get("seed") and
                    saved_sched.get("actions_sha256") == cur_prov.get("actions_sha256")):
                restored = int(data.get("action_draw_index", 0))
                led = getattr(self.node, "_censor_ledger", None)
                # **원장이 진실원**이다. 세션 상태는 trial 시작 시점에 저장되므로, 성공한
                # record 직후 죽으면 state = ledger_next − 1 이 된다 — 이것은 resume 계약이
                # 살려야 하는 **정상 크래시 창**이고 정합성 실패가 아니다
                # (Codex `20260825_180401` 결함 3).
                led_next, gaps = 0, []
                if led is not None:
                    led_idx = [a.draw_index for a in led.attempts]   # `idx`(trial) 와 다른 것
                    if led_idx:
                        led_next = max(led_idx) + 1
                        gaps = led.missing_draw_indices()
                if led is None:
                    self.node._action_draw_index = restored
                    self.node.get_logger().warn(f"행동 표 draw 위치 복원: {restored}")
                elif led.strict_prefix_check(True):
                    # pending 을 **포함해** 0..n−1 인지 먼저 본다 — gap pending 을 닫아버리면
                    # 그 빈틈이 감춰진다 (Codex `20260825_184317` F4).
                    # 0번 prefix 유실도 `missing_draw_indices()` 로는 안 잡힌다 (F2).
                    err = led.strict_prefix_check(True)
                    self.node.get_logger().error(f"원장 무결성 실패 — {err}")
                    self.node._collection_fatal = f"원장 무결성: {err}"
                elif led.verify_against_schedule(self.node._action_schedule):
                    err = led.verify_against_schedule(self.node._action_schedule)
                    self.node.get_logger().error(f"원장·표 불일치 — {err}")
                    self.node._collection_fatal = f"원장·표 불일치: {err}"
                elif gaps:
                    # 기록이 빠진 draw 가 있으면 어떤 시도가 사라졌는지 알 수 없다.
                    self.node.get_logger().error(
                        f"원장에 빠진 draw 가 있다: {gaps[:8]} — 복원하지 않는다 (fail-closed)")
                    self.node._collection_fatal = f"원장 draw 누락: {gaps[:8]}"
                elif restored > led_next:
                    # 상태가 원장보다 앞서 있다 = 기록이 유실됐다. 이건 진짜 정합성 실패다.
                    self.node.get_logger().error(
                        f"세션 상태가 원장보다 앞선다 — state {restored} > 원장 다음 "
                        f"{led_next}. 기록 유실이므로 복원하지 않는다 (fail-closed)")
                    self.node._collection_fatal = (
                        f"draw_index 유실: state={restored} ledger_next={led_next}")
                else:
                    # 원장을 따른다. 정상 창(차이 0~1)은 조용히, 그보다 크면 경고를 남긴다.
                    self.node._action_draw_index = led_next
                    lag = led_next - restored
                    if lag > 1:
                        self.node.get_logger().warn(
                            f"세션 상태가 원장보다 {lag} 뒤처져 있다 — 원장을 따른다 "
                            f"(state {restored} → {led_next})")
                    self.node.get_logger().warn(
                        f"행동 표 draw 위치 복원: {led_next} (원장 기준, 상태 {restored})")
                    # 미확정 pending = 적용됐을 수도 있는 draw. `crash_unresolved` 로 닫고
                    # **다시 쓰지 않는다** (F1).
                    for pa in led.unresolved_pending():
                        try:
                            led.record(pa.draw_index, pa.trial_idx, pa.condition,
                                       pa.requested, "crash_unresolved",
                                       note="pending_without_final",
                                       trial_uid=pa.trial_uid)
                            self.node.get_logger().warn(
                                f"미확정 pending draw {pa.draw_index} 를 crash_unresolved 로 "
                                "닫는다 (재사용 금지)")
                        except Exception as e:
                            self.node.get_logger().error(f"pending 닫기 실패: {e}")
                            self.node._collection_fatal = f"pending 닫기 실패: {e}"
                    # pending 을 닫은 뒤 **다시** 무결성을 검사한다 (F4).
                    post = led.strict_prefix_check(True) or \
                        led.verify_against_schedule(self.node._action_schedule)
                    if post:
                        self.node.get_logger().error(
                            f"pending 확정 후 원장 무결성 실패 — {post}")
                        self.node._collection_fatal = f"원장 무결성(post): {post}"
                    else:
                        self.node._action_draw_index = led.next_draw()
                    # trial 메타데이터도 원장과 맞춘다 — 폐기를 포함한 시도 수가 진실이다.
                    if led.n_attempted and idx < led.n_attempted:
                        self.node.get_logger().warn(
                            f"trial_idx 를 원장 시도 수로 맞춘다: {idx} → {led.n_attempted}")
                        idx = int(led.n_attempted)
            else:
                self.node.get_logger().warn(
                    "이전 세션의 행동 표(seed/sha256)가 현재와 달라 draw 위치를 복원하지 않는다 "
                    f"(기록 seed={saved_sched.get('seed')} vs 현재 {cur_prov.get('seed')})")
        self._sched_pos = pos
        self._trial_idx = idx
        self._session_trials = int(data.get("session_trials", 0)) or self._session_trials
        # trial_uid 는 프로세스 밖에서도 이어져야 한다 — 세 로그의 조인 키이고,
        # 재기동하면 CSV 파일이 새로 생기므로 번호가 겹치면 파일 간 조인이 깨진다.
        self.node._trial_uid = max(int(self.node._trial_uid),
                                   int(data.get("trial_uid", 0)))
        age_h = (time.time() - float(data.get("updated_at", 0))) / 3600.0
        n_sched = len(cur_sched.split(",")) if cur_sched else 0
        msg = (f"이전 세션 진행 상태 복원 — 다음 trial #{idx + 1}, "
               f"스케줄 {pos}/{n_sched}, uid {self.node._trial_uid} "
               f"(기록 {age_h:.1f}시간 전)")
        self.node.get_logger().warn(f"[STATIONARY] {msg}")
        print(f"\n  >>> [STATIONARY] {msg}\n"
              f"      [f] = 이어서 진행 / [n] 두 번 = 처음부터 새 세션\n")
        if age_h > 12.0:
            self.node.get_logger().warn(
                "12시간 넘은 기록이다 — 다른 날 세션이면 [n] 두 번으로 새로 시작할 것")

    def _schedule(self) -> list:
        """ss_eval_schedule 파싱. 빈 리스트면 스케줄 미사용."""
        raw = str(self.node._p("ss_eval_schedule")).strip()
        if not raw:
            return []
        return [t.strip().upper() for t in raw.split(",") if t.strip()]

    def _condition_for_trial(self) -> str:
        """이 trial 의 조건 라벨. "" 면 조건 모드 off (= 기존 동작, 항상 정책 사용).

        warm-up trial 은 스케줄을 소비하지 않고 **A→B→C 를 순환**한다.
        예전에는 A 로 고정했는데, 그러면 warm-up 동안 설정이 한 번도 바뀌지 않아
        정작 점검해야 할 것들이 하나도 돌아가지 않았다 — 조건 전환·전환 후 정착 대기·
        C 의 정책 호출·CSV 의 condition 컬럼. warm-up 은 분석에서 빠지므로(warmup=1)
        여기서 조건이 바뀌어도 결과에는 영향이 없고, 신규 코드 점검 기회만 생긴다.
        """
        sched = self._schedule()
        fixed = str(self.node._p("ss_eval_condition")).strip().upper()
        if not sched and not fixed:
            return ""          # 조건 모드 off — warm-up 도 라벨 없이 기존 동작
        if self._is_warmup:
            if sched:
                return ("A", "B", "C")[(self._trial_idx - 1) % 3]
            return fixed       # 고정 조건 모드에서는 그 조건으로 warm-up
        if sched:
            return sched[self._sched_pos % len(sched)]
        return fixed

    def _next_condition_preview(self) -> str:
        """다음 trial 의 조건 라벨을 상태를 바꾸지 않고 미리 본다 ("" = 알 수 없음).

        복귀 대기 화면에 "다음은 무슨 조건인지" 를 띄우기 위한 것이다. 조작자는 그
        사이에 로봇을 옮기므로, 다음 조건을 미리 알면 준비를 겹쳐서 할 수 있다.

        폐기된 trial 은 `_sched_pos` 를 올리지 않으므로 같은 조건이 다시 나온다 —
        이 함수는 그 경우도 자연히 맞는다 (같은 칸을 다시 읽는다).
        """
        sched = self._schedule()
        if not sched:
            return str(self.node._p("ss_eval_condition")).strip().upper()
        nxt = self._trial_idx + 1
        if nxt <= int(self.node._p("ss_warmup_trials")):
            return ("A", "B", "C")[(nxt - 1) % 3]
        if self._sched_pos >= len(sched):
            return ""          # 스케줄 소진 — 다음 호출에서 세션이 끝난다
        return sched[self._sched_pos]

    # ── offset_y sweep (조건 B 용 자료 수집) ─────────────────────────────
    # 라벨은 "Y0".."Y<n-1>" 이고 `ss_eval_sweep_y` 의 인덱스다. 목록이 비어 있으면
    # sweep 은 꺼진 상태이고 기존 A/B/C 동작에 아무 영향이 없다.
    #
    # 왜 이게 필요했나 — 08-10 수집은 첫 32 step 만 무작위였고 이후 온라인 정책이
    # 탐색을 좁혀서(마지막 1/3 의 offset_y sd 0.044→0.029, 양수 쪽 절단) 설계가 한쪽으로
    # 쏠렸다. 최적점 근방 [-0.04,0) 에 20개, 원거리 y<-0.04 에 45개였고 2차항이 유의해
    # (t=+2.81) 적합이 과대표집 구간에 끌렸다. sweep 은 **정책을 호출하지 않고** 사전 고정한
    # 수준만 적용해서 그 결함을 없앤다.
    SWEEP_PREFIX = "Y"

    def _sweep_levels(self) -> list:
        try:
            return [float(v) for v in list(self.node._p("ss_eval_sweep_y"))]
        except Exception:                       # 파라미터 미선언 구 노드 호환
            return []

    def _sweep_index(self, cond: str):
        """"Y3" → 3. sweep 라벨이 아니면 None."""
        if not cond or cond[0] != self.SWEEP_PREFIX or not cond[1:].isdigit():
            return None
        return int(cond[1:])

    def _condition_offsets(self, cond: str):
        """조건별 trial 시작 보정값 (offset_x, offset_y, mass).

        A/B 는 고정값을 그대로 쓰고 정책을 호출하지 않는다.
        C 는 init_offset_x/y + payload_mass 에서 출발해 정책이 delta 를 얹는다
        (06-12 평가의 C 설정과 동일).
        Y<k> 는 sweep 수준 k 의 offset_y 를 쓰고 x·mass 는 조건 A 와 같게 둔다 —
        오늘의 A 조건과 x·질량이 동일해야 y 축 단독 비교가 성립한다.
        """
        sweep_idx = self._sweep_index(cond)
        if sweep_idx is not None:
            levels = self._sweep_levels()
            if not levels:
                raise ValueError(
                    f"조건 {cond} 는 ss_eval_sweep_y 목록이 필요하다 (현재 비어 있음) — "
                    "임의 기본값을 쓰지 않는다")
            if not 0 <= sweep_idx < len(levels):
                raise ValueError(
                    f"조건 {cond} 의 인덱스가 sweep 범위를 벗어난다 "
                    f"(0..{len(levels) - 1})")
            base = list(self.node._p("ss_eval_offsets_a"))
            return float(base[0]), float(levels[sweep_idx]), float(base[2])
        if cond == "A":
            v = list(self.node._p("ss_eval_offsets_a"))
        elif cond == "B":
            v = list(self.node._p("ss_eval_offsets_b"))
        elif cond in ("P", "O"):
            from payload_rl.melon_models import correction_for, load_artifact
            path = str(self.node._p("ss_melon_model_path")).strip()
            if not path:
                raise ValueError(f"condition {cond} requires ss_melon_model_path")
            cached = getattr(self, "_melon_model_artifact", None)
            if cached is None:
                cached = load_artifact(path)
                self._melon_model_artifact = cached
            # Logging mass is deliberately read only in the privileged O branch.
            added = None
            if cond == "O":
                ack = getattr(self, "_melon_trial_ack", None)
                true_mass = float(ack[1] if ack is not None else self.node._true_mass_kg)
                if not math.isfinite(true_mass):
                    raise ValueError("condition O requires acknowledged true_mass_kg")
                added = true_mass - float(self.node._p("ss_melon_baseline_kg"))
            v = correction_for(cached, cond, added)
        else:
            v = [float(self.node._p("init_offset_x")),
                 float(self.node._p("init_offset_y")),
                 float(self.node._p("payload_mass"))]
        if len(v) != 3:
            self.node.get_logger().error(
                f"조건 {cond} 의 offsets 길이가 3이 아님: {v} — init 값으로 대체")
            v = [float(self.node._p("init_offset_x")),
                 float(self.node._p("init_offset_y")),
                 float(self.node._p("payload_mass"))]
        return float(v[0]), float(v[1]), float(v[2])

    def _condition_uses_policy(self, cond: str) -> bool:
        """Only learned-policy conditions call SAC; fixed conditions never do.

        sweep 라벨(Y*)도 고정 조건이다. 여기서 빠뜨리면 sweep 이 정책 action 을 얹어서
        수집 설계가 무너진다 (08-10 결함의 재발).
        """
        if self._sweep_index(cond) is not None:
            return False
        return cond not in ("A", "B", "P", "O")

    def _schedule_block_size(self) -> int:
        labels = set(self._schedule())
        # sweep 은 한 블록이 곧 전체 수준 한 바퀴다 (수준 수 = 블록 크기).
        sweep = {l for l in labels if self._sweep_index(l) is not None}
        if sweep and sweep == labels:
            return len(sweep)
        return 4 if labels and labels.issubset({"A", "P", "O", "C"}) and \
            bool(labels.intersection({"P", "O"})) else 3

    def _melon_expected_spec(self):
        path = self._melon_schedule_path()
        if not path:
            return None
        from payload_rl.melon_load_contract import load_validation_rows
        rows = getattr(self, "_melon_validation_rows", None)
        if rows is None:
            rows = load_validation_rows(path)
            if [r.condition for r in rows] != self._schedule():
                raise ValueError("melon CSV condition order != ss_eval_schedule")
            self._melon_validation_rows = rows
        if self._sched_pos >= len(rows):
            return None
        return rows[self._sched_pos]

    def _melon_schedule_path(self) -> str:
        try:
            return str(self.node._p("ss_melon_schedule_path")).strip()
        except Exception:
            return ""

    @staticmethod
    def _file_sha256(path: str) -> str:
        if not path:
            return ""
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _melon_load_ready(self, require_same_trial=False) -> tuple[bool, str]:
        spec = self._melon_expected_spec()
        if spec is None:
            return True, "not a melon validation session"
        from payload_rl.melon_load_contract import validate_current_load
        age = time.monotonic() - float(getattr(self.node, "_melon_load_recv_monotonic", 0.0))
        if age > float(self.node._p("ss_melon_heartbeat_max_age_sec")):
            return False, f"melon_load heartbeat stale ({age:.1f}s)"
        ok, reason = validate_current_load(
            spec, getattr(self.node, "_melon_load_ids", ()),
            getattr(self.node, "_true_mass_kg", NAN),
            float(self.node._p("ss_melon_mass_tolerance_kg")))
        if ok and require_same_trial:
            ack = self._melon_trial_ack
            current_ids = tuple(self.node._melon_load_ids)
            current_mass = float(self.node._true_mass_kg)
            tol = float(self.node._p("ss_melon_mass_tolerance_kg"))
            if current_ids != ack[0] or abs(current_mass - ack[1]) > tol:
                return False, "load input changed after trial start"
        return ok, reason

    def collection_progress(self) -> tuple:
        """(valid, attempted, cap) — **원장이 진실원**이다 (사전등록 §1: "120 valid transition").

        이전 판은 `_trial_idx >= _session_trials` 로 끝냈다. `_trial_idx` 는 결과와 무관하게
        매 trial 올라가므로 폐기가 한 번이라도 나면 **valid 가 120 미만**으로 끝났다
        (Codex `20260825_172600` 결함 1). 원장이 없는 세션(평가 등)은 trial 수로 대체한다.
        """
        sched = getattr(self.node, "_action_schedule", None)
        if sched is None:
            # **R120 행동 표가 없으면 레거시 세션**이다 (정책/평가). 원장 객체는 어느 세션에서나
            # 만들어지므로 "원장 유무" 로 갈랐던 이전 판은 평가 세션을 영원히 끝나지 않게 했다
            # (Codex `20260825_180401` 결함 1 — 회귀). 기준은 계약(표) 유무다.
            return int(self._trial_idx), int(self._trial_idx), 0
        led = getattr(self.node, "_censor_ledger", None)
        cap = int(sched.n_draws)
        if led is None:
            return int(self._trial_idx), int(self._trial_idx), cap
        return int(led.n_retained), int(led.n_attempted), cap

    def session_stop_decision(self) -> tuple:
        """정지 판정 — `("continue"|"complete"|"incomplete_cap"|"incomplete_integrity", detail)`.

        `_begin_next_trial` 에서 분리해 **순수 함수로 테스트**할 수 있게 한다.
        판정 근거는 valid 수(원장)와 시도 상한(표 길이)이다. trial 번호가 아니다.
        """
        fatal = getattr(self.node, "_collection_fatal", "")
        if fatal:
            return "incomplete_integrity", fatal
        valid, attempted, cap = self.collection_progress()
        if valid >= self._session_trials:
            return "complete", f"valid={valid}/{self._session_trials}"
        if cap and attempted >= cap:
            return ("incomplete_cap",
                    f"attempted={attempted}/{cap} valid={valid}/{self._session_trials}")
        return "continue", f"valid={valid}/{self._session_trials} attempted={attempted}"

    def _begin_next_trial(self) -> None:
        """다음 trial 진입. standstill 수집 시작."""
        decision, detail = self.session_stop_decision()
        if decision == "incomplete_integrity":
            # 원장 기록 실패는 fail-closed 다 — 더 움직이지 않는다 (결함 2).
            self.node.get_logger().error(
                f"[STATIONARY] 수집 정합성 실패로 세션을 중단한다 — {detail}")
            self.node._log_event("SS_INTEGRITY_ABORT", detail[:80])
            self._finish_session(incomplete=True, verdict=f"integrity:{detail[:60]}")
            return
        if decision == "complete":
            self.node.get_logger().info(f"[STATIONARY] {detail} 달성 — 세션 종료")
            self._finish_session()
            return
        if decision == "incomplete_cap":
            # 표(=최대 시도 횟수)를 다 썼는데 valid 가 모자라다. 표를 늘리지 않는다 —
            # 폐기를 본 뒤 상한을 늘리면 사전등록이 무의미해진다 (결함 7, Codex 권고).
            self.node.get_logger().error(
                f"[STATIONARY] {detail} — 세션을 **학습 부적격**으로 종료한다")
            self.node._log_event("SS_ATTEMPT_CAP", detail)
            self._finish_session(incomplete=True, verdict=f"attempt_cap:{detail}")
            return

        # 스케줄을 다 소비했으면 종료한다. ss_n_trials 는 폐기 trial 재시행 여유를 두고
        # 넉넉히 잡으므로, 조건 모드에서는 스케줄 길이가 실제 종료 조건이다.
        sched = self._schedule()
        n_warm = int(self.node._p("ss_warmup_trials"))
        if sched and self._trial_idx >= n_warm and self._sched_pos >= len(sched):
            self.node.get_logger().info(
                f"[STATIONARY] 스케줄 {len(sched)}칸 모두 소비 — 세션 종료")
            self._finish_session()
            return

        # 공식 평가에서는 재생 증거가 없는 trial을 만들지 않는다. recorder가 시작 후
        # 중간에 죽었더라도 다음 출발 전에 차단한다.
        if bool(self.node._p("eval_mode")) and not self.node._rosbag_alive():
            self._state = SS_WAIT_RETURN
            reason = "rosbag recorder is not running"
            self.node.get_logger().error(
                "[ROSBAG BLOCK] recorder가 종료됨 — 로봇을 움직이지 않는다. "
                "rosbag 로그와 저장 공간을 확인한 뒤 세션을 재기동할 것")
            self.node._log_event("SS_ROSBAG_BLOCK", reason)
            return

        # 참외 검증은 같은 load segment 안에서는 묻지 않고 계속 진행한다. 다만
        # 매 trial 시작 직전 계약을 재검사해, 별도 터미널 값이 바뀌거나 다음 하중을
        # 아직 입력하지 않은 경우 실제 움직임 전에 WAIT_RETURN에서 차단한다.
        ready, reason = self._melon_load_ready()
        if not ready:
            self._state = SS_WAIT_RETURN
            spec = self._melon_expected_spec()
            expected = "+".join(spec.melon_ids) if spec else "?"
            self.node.get_logger().error(
                f"[MELON LOAD BLOCK] {reason}. 다음 하중 {expected}, "
                f"{spec.true_mass_kg:.4f}kg 입력 후 [f]")
            self.node._log_event("SS_MELON_LOAD_BLOCK", reason)
            return
        spec = self._melon_expected_spec()
        self._melon_trial_ack = ((tuple(self.node._melon_load_ids), float(self.node._true_mass_kg))
                                 if spec is not None else None)

        self._trial_idx += 1
        self.node._trial_uid += 1
        self._trial_start_time = time.time()
        self.node._reset_stationary_trajectory_viz()
        self._standstill_buf = []
        # 재고정 결과는 trial 마다 새로 채운다 (전 trial 값이 stats 에 새지 않게)
        self._ref_refreshed = False
        self._ref_n_frames = -1
        self._fwd_metrics = None
        self._fwd_metrics_source = ""
        self._fwd_truncated = False
        self._lidar_trajectory = None

        # ── 이 trial 의 조건 결정 ──
        self._is_warmup = self._trial_idx <= int(self.node._p("ss_warmup_trials"))
        self._condition = self._condition_for_trial()
        self._block_idx = (self._sched_pos // self._schedule_block_size() + 1) if (
            self._condition and not self._is_warmup and self._schedule()) else -1

        # trial 간 offset reset (one-shot bandit)
        # ss_reset_offset_each_trial=true 면 매 trial 시작 시 목표값으로 복귀.
        # false 면 contextual bandit (이전 trial 의 누적 offset 을 그대로 context 로 사용).
        if bool(self.node._p("ss_reset_offset_each_trial")):
            if self._condition:
                ox0, oy0, m0 = self._condition_offsets(self._condition)
            else:
                ox0 = float(self.node._p("init_offset_x"))
                oy0 = float(self.node._p("init_offset_y"))
                m0 = float(self.node._p("payload_mass"))
            cur = (self.node._offset_x, self.node._offset_y, self.node._payload_mass)

            # 아래 두 경우엔 값이 같아 보여도 무조건 전송한다:
            #   1. 프로세스 시작 후 첫 전송 — 노드의 믿음과 로봇의 실제 상태가 다를 수 있다
            #   2. 조건 모드 — 조건에 따라 apply 가 걸리고 안 걸리고 하면 정착 대기가
            #      trial 마다 달라져 조건 간 비교가 깨진다. 항상 걸고 항상 기다린다
            force = (not self._offsets_pushed) or bool(self._condition)
            if force or cur != (ox0, oy0, m0):
                self.node._offset_x = ox0
                self.node._offset_y = oy0
                self.node._payload_mass = m0
                ok = self.node._apply_offset(ox0, oy0, m0)
                self._offsets_pushed = True
                self.node.get_logger().info(
                    f"  offset {'설정' if self._condition else 'reset'} → "
                    f"({ox0:+.3f}, {oy0:+.3f}), mass={m0:.2f}kg"
                    f"{'' if ok else '  [set_param 실패]'}")
                if not ok:
                    self.node.get_logger().error(
                        "trial 시작 offset 전송 실패 — trial 폐기, WAIT_RETURN 복귀")
                    self.node._log_event("SS_SETPARAM_FAIL_START",
                        f"trial={self._trial_idx} uid={self.node._trial_uid}")
                    self._censor_and_return("apply_action_failed", note="setparam_fail_start")
                    return

                # 보정값이 바뀌면 자세가 다시 균형을 잡는 데 시간이 걸린다.
                # 그 전에 측정하면 이전 설정의 자세를 재게 된다.
                settle = float(self.node._p("ss_pre_standstill_settle_sec"))
                if settle > 0.0:
                    self.node.get_logger().info(f"  자세 정착 대기 {settle:.1f}s")
                    time.sleep(settle)

        # fall 시 revert 할 offset snapshot. reset 이후에 찍어야 fall 복구가 init 값으로 돌아간다
        self._pre_trial_offset = (self.node._offset_x,
                                  self.node._offset_y,
                                  self.node._payload_mass)

        # 시작 전 안전 상태 확인
        if self._check_safety():
            return  # SS_EMERGENCY 로 전환됨

        # marker tracker reset + init phase 로 기준선 수집
        self.node.marker_tracker.reset_for_new_episode(episode_id=self.node._trial_uid)
        self.node.marker_tracker.start_collecting("init")

        duration = float(self.node._p("ss_standstill_duration_sec"))
        self._state = SS_STANDSTILL
        if self._condition:
            # 조작자가 로그 스크롤 중에도 조건을 놓치지 않게 한 줄을 통째로 쓴다.
            # 기호는 모니터(marker_monitor.COND_STYLE)와 같은 것을 쓴다 — 두 화면을
            # 번갈아 보므로 표기가 다르면 대조에 부담이 된다.
            sweep_idx = self._sweep_index(self._condition)
            mark = ("◈" if sweep_idx is not None else
                    {"A": "■", "B": "▲", "P": "◆", "O": "◇",
                     "C": "●"}.get(self._condition, "?"))
            what = (f"sweep 수준 {sweep_idx}" if sweep_idx is not None else
                    {"A": "무보정", "B": "고정 보정", "P": "pooled GP",
                     "O": "contextual oracle GP", "C": "RL 보정"}.get(self._condition, ""))
            ox, oy, om = self._condition_offsets(self._condition)
            if self._is_warmup:
                where = "WARM-UP (분석 제외)"
            elif self._schedule():
                where = (f"블록 {self._block_idx}/{len(self._schedule()) // self._schedule_block_size()}"
                         f" · 스케줄 {self._sched_pos}/{len(self._schedule())}")
            else:
                where = ""
            self.node.get_logger().info(
                f"\n{'━' * 68}\n"
                f"  {mark} 조건 {self._condition} ({what})   {where}\n"
                f"     trial #{self._trial_idx} (uid {self.node._trial_uid})"
                f"   출발 offset=({ox:+.3f}, {oy:+.3f}) mass={om:.1f}kg\n"
                f"{'━' * 68}\n"
                f"  standstill {duration}s (obs 평균 + 마커 기준선 수집)")
        else:
            self.node.get_logger().info(
                f"\n>>> [STATIONARY] Trial #{self._trial_idx}/{self._session_trials}"
                f"(uid {self.node._trial_uid}) — "
                f"standstill {duration}s (obs 평균 + 마커 기준선 수집)")
        self.node._log_event("SS_TRIAL_START",
            f"trial={self._trial_idx}/{self._session_trials} "
            f"uid={self.node._trial_uid} cond={self._condition or '-'} "
            f"block={self._block_idx} warmup={int(self._is_warmup)}")
        # 노드가 이 trial 도중에 죽어도 여기까지의 위치는 남는다
        self.save_session_state()

        # obs 평균은 4Hz 로 수집
        sample_period = 1.0 / float(self.node._p("ss_standstill_sample_hz"))
        self._standstill_timer = self.node.create_timer(
            sample_period, self._on_standstill_sample)

        # duration 후 stop
        self._standstill_end_time = time.time() + duration

    def _on_standstill_sample(self) -> None:
        if self._state != SS_STANDSTILL:
            return
        # 정지 중 기울어짐 감지
        if self._check_safety():
            return
        now = time.time()
        if now >= self._standstill_end_time:
            self._standstill_finish()
            return
        obs = self.node._get_obs()
        if obs is not None and not np.any(np.isnan(obs[:29])):
            # agent_state (offset/mass) 는 NaN 이 아니라고 가정
            self._standstill_buf.append(obs.copy())

    def _standstill_finish(self) -> None:
        if self._standstill_timer is not None:
            self.node.destroy_timer(self._standstill_timer)
            self._standstill_timer = None

        # 여기서 기준선을 확정하지 않는다.
        #
        # 예전에는 이 정지 구간 수집분으로 기준선을 고정했고, walk 진입 후 재고정 단계는
        # 나중에 덧붙여진 것이다(걷기 시작 직후 false d_lat_limit 이 40% 나서). 그 결과
        # 기준선이 trial 당 두 번 정해지고, 재고정이 실패하면 조용히 정지 시점 기준선이
        # 쓰였다 — 어느 쪽을 썼는지 로그에도 없었다(06-12 재고정 실패율 65%).
        #
        # 기준선은 "출발 직전 자세에서 그은 직진선" 이어야 의미가 있다. 정지 시점은 아직
        # 미세조정 적용 전이고 walk 진입 전이라(그 사이 몸통이 1.5~4.8cm 움직인다) 그 조건을
        # 만족하지 못한다. 그래서 확정은 walk 진입·정착 후 한 번만 한다
        # (`_refresh_reference_line`). 두 번 정할 여지를 구조적으로 없애는 게 목적이다.
        #
        # 다만 마커가 아예 안 보이는데 걷기 시작하는 건 막아야 하므로, 수집된 검출 수로
        # 가시성만 확인한다(임계 3 = 예전 finalize 최소 조건과 동일 — 폐기 판정을 그대로 유지).
        n_init = self.node.marker_tracker.get_reference_init_frames()
        self.node.marker_tracker.stop_collecting()
        lidar_mode = str(self.node._p("ss_forward_distance_source")) == "lidar_wall"
        if n_init < 3 and not lidar_mode:
            self.node.get_logger().error(
                f"정지 구간 마커 검출 부족 ({n_init}/3) — trial 취소, WAIT_RETURN 으로 복귀")
            self.node._log_event("SS_REF_FAIL",
                f"trial={self._trial_idx} n_init={n_init}")
            self._censor_and_return("low_frames_reference", note="ref_fail")
            return

        if len(self._standstill_buf) < 3:
            self.node.get_logger().error(
                f"standstill obs 부족 ({len(self._standstill_buf)}) — trial 취소")
            self._censor_and_return("low_frames_reference", note="ref_fail")
            return

        # obs 평균. outlier 제거 없이 단순 평균 (IMU/joint 노이즈는 이미 kernel filter 거침)
        obs_avg = np.mean(np.stack(self._standstill_buf, axis=0), axis=0
                          ).astype(np.float32)
        self._prev_raw_obs = obs_avg

        # K=1 state: (obs, zero_action) concat = 35D
        state = np.concatenate([obs_avg, np.zeros(ACTION_DIM, dtype=np.float32)])
        self._prev_obs = state.astype(np.float32)

        self.node.get_logger().info(
            f"  standstill 완료 — n_obs={len(self._standstill_buf)}, "
            f"roll={obs_avg[0]:+.2f}° pitch={obs_avg[1]:+.2f}°")

        self._state = SS_DECIDE
        self._do_decide()

    def _do_decide(self) -> None:
        """Action 선택 + 적용 (순간 상태).

        조건 A/B 는 고정 보정값으로 평가하는 조건이라 정책을 호출하지 않는다 (action=0).
        _apply_action(0) 은 값이 그대로라도 한 번 더 전송해, set_param 경로가 살아 있는지
        확인하는 절차를 조건마다 동일하게 유지한다.
        """
        if self._condition_uses_policy(self._condition):
            action = self.node._select_action(self._prev_obs)
        else:
            action = np.zeros(ACTION_DIM, dtype=np.float32)
        # 미기록 경로 알람 — 이전 trial 이 기록 없이 끝났다면 여기서 잡는다.
        if getattr(self.node, "_attempt_open", False):
            self.node.get_logger().error(
                "이전 trial 이 원장 기록 없이 종료됐다 — 미사상 경로다. other 로 남긴다")
            self.node.record_attempt("other", trial_idx=self._trial_idx - 1,
                                     condition=self._condition,
                                     note="unmapped_exit_path")
        self._prev_action = action.astype(np.float32)
        self.node._attempt_open = True          # 이 순간부터 시도가 존재한다
        self._last_commanded = None
        self._last_apply_ok = None
        # **적용 전에** pending 을 fsync 로 남긴다 — 적용 후 기록 전 크래시에서도 그 draw 가
        # 시도됐음이 남아야 한다 (Codex `20260825_182521` F1).
        if not self.node.begin_attempt(
                draw_index=int(getattr(self.node, "_action_draw_index", 0)),
                trial_idx=self._trial_idx, condition=self._condition,
                requested=self._prev_action):
            self.node.get_logger().error(
                "pending 기록 실패 — 행동을 적용하지 않고 세션을 중단한다")
            self._to_wait_return()
            return
        applied = self.node._apply_action(action)
        self._last_apply_ok = bool(applied)
        if not applied:
            # set_param 실패 = action 이 로봇에 반영 안 됨. 그냥 진행하면
            # "하지 않은 action" 에 reward 가 붙어 buffer 가 오염된다.
            ox, oy, om = self._pre_trial_offset
            self.node._offset_x, self.node._offset_y = ox, oy
            self.node._payload_mass = om
            # best-effort 복원 (부분 적용됐을 수도 있음. 서비스가 죽었으면 이것도 실패하나 무해)
            self.node._apply_offset(ox, oy, om)
            self.node.get_logger().error(
                "set_param 실패 — action 미적용. trial 폐기, WAIT_RETURN 복귀. "
                "/set_param 서비스(ghost manager) 상태 확인 필요")
            self.node._log_event("SS_SETPARAM_FAIL", f"trial={self._trial_idx}")
            self._censor_and_return("apply_action_failed", note="setparam_fail")
            return

        # post-clip **명령 델타** — 노드 자신의 파라미터 상태에서 읽는다.
        # ⚠ 물리 실행의 독립 관측(readback)이 아니다. R120 계약에서는 clip 이 걸릴 수 없으므로
        #   불일치는 재구성 대상이 아니라 **계약 위반**이다 → trial 을 폐기한다.
        ox0, oy0, om0 = self._pre_trial_offset
        self._last_commanded = (self.node._offset_x - ox0,
                                self.node._offset_y - oy0,
                                self.node._payload_mass - om0)
        mism = check_commanded_action([float(v) for v in action], self._last_commanded)
        if mism:
            self.node.get_logger().error(
                "요청 행동과 명령 행동이 다르다 (R120 에서 clip 은 계약 위반) — trial 폐기: "
                + ", ".join(f"{m.axis} {m.requested:+.5f}→{m.commanded:+.5f}" for m in mism))
            self.node._log_event("SS_COMMAND_MISMATCH",
                f"trial={self._trial_idx} " +
                ";".join(f"{m.axis}:{m.delta:+.6f}" for m in mism))
            self._censor_and_return("apply_action_failed",
                                    note=";".join(f"{m.axis}:{m.delta:+.6f}" for m in mism))
            return

        self.node.get_logger().info(
            f"  action = Δ({action[0]:+.3f}m, {action[1]:+.3f}m, {action[2]:+.2f}kg) → "
            f"offset=({self.node._offset_x:+.3f}, {self.node._offset_y:+.3f}) "
            f"mass={self.node._payload_mass:.2f}")
        self.node._log_event("SS_DECIDE",
            f"trial={self._trial_idx} "
            f"dx={action[0]:+.4f} dy={action[1]:+.4f} dm={action[2]:+.3f}")

        # 잠깐 쉬었다가 전진 시작 (param propagation + gait 준비)
        settle = float(self.node._p("ss_post_action_settle_sec"))
        time.sleep(settle)

        # action 적용 후 로봇이 기울어졌는지 확인 (극단 action 대비)
        if self._check_safety():
            return  # fall → SS_EMERGENCY 로 전환됨

        self._begin_forward()

    def _refresh_reference_line(self) -> bool:
        """walk 진입·정착 후 d_lateral 기준선을 확정한다. 전진해도 되면 True.

        **이 trial 의 유일한 기준선이다** (정지 구간에서는 확정하지 않는다).
        검출 프레임이 `ss_ref_refresh_min_frames` 개 모이면 즉시 finalize 하고,
        `ss_ref_refresh_sec` (= 최대 대기) 안에 못 모으면 폐기한다
        (`ss_ref_discard_on_low` = false 면 진행하지만 기준선이 없으므로 그 trial 은
        d_lateral 을 못 낸다 — 그 조합은 쓰지 않는 게 맞다).
        """
        tracker = self.node.marker_tracker
        refresh_sec = float(self.node._p("ss_ref_refresh_sec"))
        if refresh_sec <= 0:
            # 유일한 기준선이므로 끌 수 없다. 세션 시작 때 걸러지지만 파라미터는 런타임에
            # 바뀔 수 있어(_p 는 매번 live 조회) 여기서도 막는다.
            self.node.get_logger().error(
                "ss_ref_refresh_sec <= 0 — 기준선을 정할 단계가 없다. trial 폐기. "
                "정지 구간 기준선은 폐지됐으므로 이 값은 반드시 양수여야 한다")
            self.node._log_event("SS_REF_CONFIG_BAD",
                f"trial={self._trial_idx} refresh_sec={refresh_sec}")
            self._censor_and_return("other", note="ref_config_bad")
            return False

        # walk 진입 직후에는 stand→walk 전이가 남아 있다. 그 상태로 기준선을 잡으면
        # 전이 중 자세가 기준선에 섞이므로 먼저 가라앉기를 기다린다.
        #   주의: walk 모드는 제자리에서도 계속 흔들리므로 "조용해지는" 시점은 없다.
        #   여기서 기다리는 대상은 전이 과도분이고, 남는 sway 는 프레임을 충분히 모아
        #   평균으로 지운다(min_frames — 프로토콜 §6.1).
        walk_settle = float(self.node._p("ss_walk_settle_sec"))
        if walk_settle > 0.0:
            self.node.get_logger().info(f"  walk 정착 대기 {walk_settle:.1f}s")
            time.sleep(walk_settle)
            if self._state != SS_DECIDE:
                self.node.get_logger().warn(
                    f"walk 정착 대기 중 state={self._state} (abort 추정) — 전진 취소")
                return False
            if self._check_safety():
                return False  # fall → SS_EMERGENCY 로 전환됨

        min_n = int(self.node._p("ss_ref_refresh_min_frames"))
        tracker.start_collecting("init")
        deadline = time.time() + refresh_sec
        n = 0
        while time.time() < deadline:
            # abort 가 이 대기 중에 들어오면 state 가 IDLE 로 바뀐다. 그대로 전진하면
            # abort 가 무력화되므로 여기서 빠져나간다 (state 전환은 abort 가 이미 했다).
            if self._state != SS_DECIDE:
                self.node.get_logger().warn(
                    f"ref 재고정 대기 중 state={self._state} (abort 추정) — 전진 취소")
                return False
            n = tracker.get_reference_init_frames()
            if n >= min_n:
                break
            time.sleep(0.05)
        n = max(n, tracker.get_reference_init_frames())
        self._ref_n_frames = n

        if n < min_n and bool(self.node._p("ss_ref_discard_on_low")):
            # 조용히 진행하지 않는다. 수집 상태를 반드시 끄고(안 끄면 다음 phase 프레임이
            # init 으로 섞인다) trial 을 폐기한다. 조건 모드에서는 스케줄을 소비하지 않으므로
            # 같은 조건이 그 블록 안에서 재시행된다.
            try:
                tracker.stop_collecting()
            except Exception as e:
                self.node.get_logger().debug(f"ref low: stop_collecting 실패: {e}")
            self.node.get_logger().error(
                f"ref 재고정 표본 부족 ({n}/{min_n} 프레임, {refresh_sec:.1f}s 대기) "
                f"— trial 폐기, WAIT_RETURN 복귀")
            self.node._log_event("SS_REF_REFRESH_LOW",
                f"trial={self._trial_idx} uid={self.node._trial_uid} "
                f"n={n} min={min_n}")
            # 모아둔 프레임은 남긴다 — 폐기 사유가 곧 마커 검출률 문제라 진단 자료가 된다
            try:
                tracker.flush_frame_log(self.node._marker_frames_csv, append=True)
            except Exception as e:
                self.node.get_logger().debug(f"ref low: flush_frame_log 실패: {e}")
            self._censor_and_return("low_frames_reference", note="ref_refresh_low")
            return False

        ok = bool(tracker.finalize_reference_line())
        self._ref_refreshed = ok
        self.node._log_event("SS_REF_REFRESH",
            f"trial={self._trial_idx} uid={self.node._trial_uid} "
            f"n={n} min={min_n} refreshed={int(ok)}")
        if ok:
            self.node.get_logger().info(f"  기준선 확정 — n={n} 프레임")
            return True

        # 실패 = 수치 문제(3프레임 미만·heading 0), 또는 discard_on_low=false 로 표본 부족을
        # 통과시킨 경우. 정지 구간 기준선을 폐지했으므로 대체할 기준선이 없다 → 폐기한다.
        self.node.get_logger().error(
            f"기준선 확정 실패 (n={n}) — 대체 기준선이 없다. trial 폐기, WAIT_RETURN 복귀")
        self.node._log_event("SS_REF_FAIL",
            f"trial={self._trial_idx} uid={self.node._trial_uid} n={n} stage=refresh")
        try:
            tracker.flush_frame_log(self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"ref fail: flush_frame_log 실패: {e}")
        self._censor_and_return("low_frames_reference", note="ref_fail")
        return False

    def _refresh_lidar_reference_line(self):
        """Mirror Marker baseline timing with five unique post-walk LiDAR frames."""
        walk_settle = float(self.node._p("ss_walk_settle_sec"))
        if walk_settle > 0.0:
            self.node.get_logger().info(
                f"  walk 정착 대기 {walk_settle:.1f}s (LiDAR 기준선)")
            time.sleep(walk_settle)
            if self._state != SS_DECIDE or self._check_safety():
                return None

        min_n = int(self.node._p("ss_ref_refresh_min_frames"))
        refresh_sec = float(self.node._p("ss_ref_refresh_sec"))
        if min_n < 1 or refresh_sec <= 0.0:
            self.node.get_logger().error(
                "LiDAR 기준선 설정 오류 — min_frames와 timeout은 양수여야 한다")
            self._censor_and_return("low_frames_forward", note="forward_start_blocked")
            return None

        samples = []
        last_recv_time = None
        ref_epoch = None
        deadline = time.time() + refresh_sec
        while time.time() < deadline:
            if self._state != SS_DECIDE:
                return None
            snap = self.node._lidar_snapshot()
            if snap is not None and snap.recv_time != last_recv_time:
                last_recv_time = snap.recv_time
                if ref_epoch is None and snap.valid:
                    ref_epoch = snap.ref_epoch
                if snap.valid and ref_epoch is not None and snap.ref_epoch != ref_epoch:
                    self.node.get_logger().error(
                        "LiDAR 기준선 수집 중 ref epoch 변경 — trial 폐기")
                    self.node._log_event(
                        "SS_LIDAR_REF_FAIL", "reason=ref_epoch_changed")
                    self._censor_and_return("sensor_stall", note="lidar_ref_fail")
                    return None
                samples.append(snap)
                estimate = aggregate_lidar_reference(
                    samples, min_frames=min_n,
                    max_wall_rms_m=float(self.node._p("ss_lidar_max_wall_rms_m")))
                if estimate is not None:
                    self._ref_refreshed = True
                    self._ref_n_frames = estimate.n_frames
                    self.node._log_event(
                        "SS_LIDAR_REF_REFRESH",
                        f"trial={self._trial_idx} uid={self.node._trial_uid} "
                        f"n={estimate.n_frames} epoch={estimate.snapshot.ref_epoch}")
                    self.node.get_logger().info(
                        f"  LiDAR 기준선 확정 — n={estimate.n_frames} 프레임")
                    return estimate.snapshot
            time.sleep(0.05)

        self._ref_n_frames = len({s.recv_time for s in samples if s.valid})
        self.node.get_logger().error(
            f"LiDAR 기준선 표본 부족 ({self._ref_n_frames}/{min_n}) — trial 폐기")
        self.node._log_event(
            "SS_LIDAR_REF_FAIL",
            f"reason=low_frames n={self._ref_n_frames} min={min_n}")
        self._censor_and_return("sensor_stall", note="lidar_ref_fail")
        return None

    def _begin_forward(self) -> None:
        # [s] abort 가 DECIDE 체인(sleep ~3s) 도중에 들어오면 state 는 이미
        # SS_IDLE 이다. 그대로 전진하면 abort 가 무력화되므로 막는다.
        if self._state != SS_DECIDE:
            self.node.get_logger().warn(
                f"_begin_forward 진입 시 state={self._state} (abort 추정) — 전진 취소")
            return
        self._marker_lost_count = 0
        self._dlat_over_count = 0
        self._dlat_last_det_t = 0.0
        lin_x = float(self.node._p("ss_forward_lin_x"))

        # 1. Walk mode 진입 (1s 정도 걸리고, 자세 보정으로 marker frame 위치가 바뀜)
        self.node._ensure_walk_mode()
        if not self._motion_evidence_ready():
            return

        lidar_mode = str(self.node._p("ss_forward_distance_source")) == "lidar_wall"
        if lidar_mode:
            control_profile = str(self.node._p("ss_lidar_control_profile"))
            c = LidarWallConfig(
                expected_start_m=float(self.node._p("ss_lidar_expected_start_m")),
                stop_distance_m=float(self.node._p("ss_lidar_stop_distance_m")),
                start_tolerance_m=float(self.node._p("ss_lidar_start_tolerance_m")),
                max_age_sec=float(self.node._p("ss_lidar_max_age_sec")),
                invalid_grace_sec=float(self.node._p("ss_lidar_invalid_grace_sec")),
                stop_confirm_frames=int(self.node._p("ss_lidar_stop_confirm_frames")),
                max_step_m=float(self.node._p("ss_lidar_max_step_m")),
                dlat_limit_m=float(self.node._p("ss_lidar_dlat_limit_m")),
                dlat_confirm_frames=int(self.node._p("ss_lidar_dlat_confirm_frames")),
                backup_margin_m=float(self.node._p("ss_lidar_backup_margin_m")),
                max_wall_rms_m=float(self.node._p("ss_lidar_max_wall_rms_m")),
                slow_distance_m=float(self.node._p("ss_lidar_slow_distance_m")),
                stop_lead_m=float(self.node._p("ss_lidar_stop_lead_m")),
                wall_rms_confirm_frames=int(
                    self.node._p("ss_lidar_wall_rms_confirm_frames")),
                frozen_confirm_frames=int(
                    self.node._p("ss_lidar_frozen_confirm_frames")),
                mount_yaw_deg=float(self.node._p("ss_lidar_mount_yaw_deg")),
                control_profile=control_profile)
            self._lidar_wall_guard = LidarWallGuard(c)
            now = self.node.get_clock().now().nanoseconds * 1e-9
            start_snapshot = (self._refresh_lidar_reference_line()
                              if control_profile == "marker_matched_v1"
                              else self.node._lidar_snapshot())
            if start_snapshot is None:
                return
            now = self.node.get_clock().now().nanoseconds * 1e-9
            decision = self._lidar_wall_guard.start(start_snapshot, now)
            if decision.action != "continue":
                self.node._stop_twist()
                self.node.get_logger().error(
                    f"LiDAR 전진 시작 거부 — {decision.reason}, x={decision.x:.3f}m")
                self.node._log_event("SS_LIDAR_START_REJECT",
                    f"reason={decision.reason} x={decision.x:.4f}")
                self._censor_and_return("other", note="lidar_start_reject")
                return

            self._forward_start_fwd = decision.x
            self._lidar_initial_yaw_deg = (
                start_snapshot.yaw_deg if start_snapshot is not None else NAN)
            self._lidar_initial_dlat = (
                start_snapshot.d_lat if start_snapshot is not None else NAN)
            self._lidar_phase = "forward"
            self._lidar_settle_monitor = None
            self._lidar_stop_command = None
            self._lidar_final_time = NAN
            self._lidar_trajectory = LidarTrajectoryAccumulator(
                self._lidar_wall_guard)
            self._state = SS_FORWARD
            # 마커는 종료 판단에서 완전히 제외하지만 보이는 구간의 대조 로그는 남긴다.
            self.node.marker_tracker.start_collecting("forward", step_idx=1)
            if not self._start_forward_twist_if_evidence(lin_x):
                return
            self.node.get_logger().info(
                f"  LiDAR 벽 전진 시작 — x={decision.x:.2f}m → "
                f"{c.stop_distance_m:.2f}m (epoch={self._lidar_wall_guard.ref_epoch})")
            self.node._log_event("SS_LIDAR_FORWARD_START",
                f"x={decision.x:.4f} target={c.stop_distance_m:.4f} "
                f"epoch={self._lidar_wall_guard.ref_epoch}")
            self._forward_poll_timer = self.node.create_timer(
                0.1, self._on_forward_poll)
            return

        # 2. Ref 재고정. standstill 종료부터 walk 진입 사이의 자세 변화 때문에
        #    d_lat 가 이미 0 이 아닌 채로 forward 가 시작되면 첫 poll 에서 false
        #    d_lat_limit 이 걸린다. 이를 막기 위함.
        #
        #    고정 sleep(1.0s) 이던 시절엔 마커 검출률이 22~35% 뿐이라 finalize 최소 조건인
        #    3프레임을 못 채워 65% 가 실패했고, 실패해도 경고만 찍고 전진했다. 그러면
        #    d_lateral 기준선이 trial 마다 재고정본/standstill 본으로 갈렸고(차이 1.5~4.8cm)
        #    어느 쪽을 썼는지 로그에도 없었다. 그래서 "검출 수 기준 대기 + 미달 시 폐기" 로 바꾼다.
        if not self._refresh_reference_line():
            return  # 표본 미달 → trial 폐기 (WAIT_RETURN 으로 이미 전환됨)
        self.node._publish_reference_line_viz()

        # 3. 재고정된 ref 기준으로 fwd_now 를 스냅샷
        fwd_now = self.node.marker_tracker.get_current_forward_dist()
        if math.isnan(fwd_now):
            self.node.get_logger().warn(
                "전진 시작 시점 fwd_dist NaN — 마커 미검출. WAIT_RETURN 으로 복귀")
            self._censor_and_return("other", note="forward_abort")
            return

        self._forward_start_fwd = fwd_now
        self._state = SS_FORWARD

        # 4. 전진 중 마커 프레임 수집 시작 + twist
        self.node.marker_tracker.start_collecting("forward", step_idx=1)
        if not self._start_forward_twist_if_evidence(lin_x):
            return

        self.node.get_logger().info(
            f"  전진 시작 — fwd_start={fwd_now:+.2f}m, "
            f"target_D={self.node._p('ss_forward_distance_m')}m")

        # 거리 polling (10 Hz)
        self._forward_poll_timer = self.node.create_timer(
            0.1, self._on_forward_poll)

    def _motion_evidence_ready(self) -> bool:
        """준비 구간 중 recorder가 죽었으면 실제 Twist 직전에 다시 차단한다."""
        if bool(self.node._p("eval_mode")) and not self.node._rosbag_alive():
            self.node._stop_twist()
            self.node.get_logger().error(
                "[ROSBAG BLOCK] 전진 직전 recorder가 종료됨 — 이동하지 않는다")
            self.node._log_event(
                "SS_ROSBAG_BLOCK", "recorder died before forward Twist")
            self._censor_and_return("other", note="rosbag_block")
            return False
        return True

    def _start_forward_twist_if_evidence(self, lin_x: float) -> bool:
        """Recorder를 실제 Twist 발행 직전에 재검사하고 출발 시각을 고정한다."""
        if not self._motion_evidence_ready():
            try:
                self.node.marker_tracker.stop_collecting()
            except Exception as e:
                self.node.get_logger().debug(
                    f"rosbag block: stop_collecting 실패: {e}")
            return False
        self._forward_motion_start_monotonic = time.monotonic()
        self._forward_motion_start_wall_time = time.time()
        self.node._start_twist(lin_x)
        return True

    def _lidar_settle_config(self) -> LidarSettleConfig:
        return LidarSettleConfig(
            target_distance_m=float(self.node._p("ss_lidar_stop_distance_m")),
            min_safe_distance_m=float(
                self.node._p("ss_lidar_final_min_distance_m")),
            max_safe_distance_m=float(
                self.node._p("ss_lidar_final_max_distance_m")),
            max_age_sec=float(self.node._p("ss_lidar_max_age_sec")),
            min_settle_sec=float(self.node._p("ss_lidar_settle_min_sec")),
            stable_window_sec=float(
                self.node._p("ss_lidar_settle_window_sec")),
            max_stable_span_m=float(
                self.node._p("ss_lidar_settle_max_span_m")),
            timeout_sec=float(self.node._p("ss_lidar_settle_timeout_sec")),
            dlat_limit_m=float(self.node._p("ss_lidar_dlat_limit_m")),
            max_wall_rms_m=float(self.node._p("ss_lidar_max_wall_rms_m")),
            frozen_confirm_frames=int(
                self.node._p("ss_lidar_frozen_confirm_frames")))

    def _forward_elapsed_sec(self) -> float:
        """실제 첫 forward Twist 이후 경과시간 (trial 준비시간 제외)."""
        if not math.isfinite(self._forward_motion_start_monotonic):
            return math.inf
        return time.monotonic() - self._forward_motion_start_monotonic

    def _handle_lidar_decision(self, decision, now: float) -> bool:
        """Apply a non-terminal LiDAR motion decision. True means caller returns."""
        if decision.action == "slow":
            speed = float(self.node._p("ss_lidar_slow_lin_x"))
            self.node._start_twist(speed)  # 살아 있는 publish thread의 속도만 원자적으로 변경
            self.node._log_event(
                "SS_LIDAR_SLOW",
                f"uid={self.node._trial_uid} x={decision.x:.4f} speed={speed:.3f}")
            self.node.get_logger().info(
                f"LiDAR 감속 — x={decision.x:.3f}m, {speed:.2f}m/s")
            return True
        if decision.action != "finish":
            return False

        if str(self.node._p("ss_lidar_control_profile")) == "marker_matched_v1":
            self._finish_lidar_marker_matched(decision, now)
            return True

        # 여기서의 x는 '정지 명령 위치'이지 endpoint가 아니다. timer/state를 유지해
        # 실제 관성·보행 정착이 끝난 뒤 별도로 final pose를 판정한다.
        self._lidar_phase = "braking"
        self._lidar_stop_command = decision
        self.node._stop_twist()
        self.node._log_event(
            "SS_LIDAR_STOP",
            f"uid={self.node._trial_uid} reason={decision.reason} "
            f"x_command={decision.x:.4f} traveled={decision.traveled:.4f}")
        self.node._log_event(
            "SS_TWIST_STOP",
            f"uid={self.node._trial_uid} zero=1 source=lidar_brake_start")
        self._lidar_settle_monitor = LidarSettleMonitor(self._lidar_settle_config())
        self._lidar_settle_monitor.start(
            initial_x=self._forward_start_fwd,
            initial_d_lat=self._lidar_initial_dlat,
            initial_yaw_deg=self._lidar_initial_yaw_deg,
            ref_epoch=self._lidar_wall_guard.ref_epoch, now=now,
            departure_theta_deg=self._lidar_wall_guard.departure_theta_deg)
        self.node.get_logger().info(
            f"LiDAR 정지 명령 — x={decision.x:.3f}m. endpoint 안정화 감시 시작")
        return True

    def _finish_lidar_marker_matched(self, decision, now: float) -> None:
        """Use the collected Marker contract: zero Twist, fixed 0.5s endpoint."""
        self._lidar_stop_command = decision
        self.node._stop_twist()
        self.node._log_event(
            "SS_LIDAR_STOP",
            f"uid={self.node._trial_uid} reason={decision.reason} "
            f"x_command={decision.x:.4f} traveled={decision.traveled:.4f}")
        self.node._log_event(
            "SS_TWIST_STOP",
            f"uid={self.node._trial_uid} zero=1 source=lidar_marker_matched")
        settle = float(self.node._p("ss_post_forward_settle_sec"))
        time.sleep(settle)
        final_now = self.node.get_clock().now().nanoseconds * 1e-9
        snapshot = self.node._lidar_snapshot()
        final = marker_matched_endpoint(
            self._lidar_wall_guard, snapshot, final_now, settle)
        if final.action != "success":
            self.node._log_event(
                "SS_LIDAR_FINAL_FAIL",
                f"uid={self.node._trial_uid} reason={final.reason} "
                f"x_final={final.x:.4f} d_lat={final.d_lat:.4f}")
            self._abort_forward_with_penalty(
                f"lidar_{final.reason}", d_lat=final.d_lat,
                twist_already_stopped=True, lidar_final=final)
            return

        if self._lidar_trajectory is not None:
            self._lidar_trajectory.add(snapshot)
            self._fwd_metrics = self._lidar_trajectory.metrics()
            self._fwd_metrics_source = "lidar"
            self._fwd_truncated = False
        n_used = int((self._fwd_metrics or {}).get("n_used", 0))
        if n_used < int(self.node._p("ss_min_frames_forward")):
            self.node._log_event(
                "SS_LOW_FRAMES", f"source=lidar n={n_used}")
            self._abort_forward_with_penalty(
                "lidar_low_frames", d_lat=final.d_lat,
                twist_already_stopped=True, lidar_final=final)
            return

        self._lidar_final_time = final_now
        self.node._log_event(
            "SS_LIDAR_FINAL_PASS",
            f"uid={self.node._trial_uid} x_final={final.x:.4f} "
            f"d_lat={final.d_lat:.4f} heading_error_deg="
            f"{final.heading_error_deg:.4f} settle={settle:.3f}")
        self._finish_lidar_trial(final)

    def _poll_lidar_braking(self, now: float) -> None:
        result = self._lidar_settle_monitor.update(
            self.node._lidar_snapshot(), now)
        if result.action == "continue":
            return
        if result.action == "success":
            # `now` is the ROS/system timestamp of the poll that accepted the
            # settled endpoint.  Persist it so marker and LiDAR endpoint
            # windows are anchored to the same physical instant, rather than
            # to the last marker frame (which may be stale if ZED stopped).
            self._lidar_final_time = now
            self.node._log_event(
                "SS_LIDAR_FINAL_PASS",
                f"uid={self.node._trial_uid} x_final={result.x:.4f} "
                f"d_lat={result.d_lat:.4f} heading_error_deg="
                f"{result.heading_error_deg:.4f} span={result.stable_span_m:.4f}")
            self._finish_lidar_trial(result)
            return

        self.node._log_event(
            "SS_LIDAR_FINAL_FAIL",
            f"uid={self.node._trial_uid} reason={result.reason} "
            f"x_final={result.x:.4f} d_lat={result.d_lat:.4f} "
            f"heading_error_deg={result.heading_error_deg:.4f}")
        self._abort_forward_with_penalty(
            f"lidar_{result.reason}", d_lat=result.d_lat,
            twist_already_stopped=True,
            lidar_final=result)

    def _on_forward_poll(self) -> None:
        if self._state != SS_FORWARD:
            return
        # 전진 중 넘어짐 감지
        if self._check_safety():
            return

        # stationary FSM도 일반 episode와 같은 Path/Marker를 발행해야 rosbag 재생에서
        # 실제 이동 궤적이 보인다.
        self.node._publish_episode_trajectory_viz()
        self.node._publish_trajectory()
        viz_dlat = self.node.marker_tracker.get_current_d_lateral()
        if str(self.node._p("ss_forward_distance_source")) == "lidar_wall":
            snap = self.node._lidar_snapshot()
            if snap is not None:
                viz_dlat = snap.d_lat
        self.node._publish_dlat_arrow_viz(viz_dlat)

        if str(self.node._p("ss_forward_distance_source")) == "lidar_wall":
            now = self.node.get_clock().now().nanoseconds * 1e-9
            if self._lidar_phase == "braking":
                self._poll_lidar_braking(now)
                return
            snap = self.node._lidar_snapshot()
            d = self._lidar_wall_guard.update(snap, now)
            if d.action != "abort" and self._lidar_trajectory is not None:
                self._lidar_trajectory.add(snap)
            if self._handle_lidar_decision(d, now):
                return
            if d.action == "abort":
                self.node.get_logger().error(
                    f"LiDAR 안전 중단 — {d.reason}, x={d.x:.3f}m")
                self.node._log_event("SS_LIDAR_ABORT",
                    f"uid={self.node._trial_uid} reason={d.reason} "
                    f"x={d.x:.4f} traveled={d.traveled:.4f}")
                self._abort_forward_with_penalty(d.reason, d_lat=(
                    self.node._lidar_snapshot().d_lat
                    if self.node._lidar_snapshot() is not None else NAN))
                return
            elapsed = self._forward_elapsed_sec()
            max_forward = float(self.node._p("ss_max_forward_sec"))
            if elapsed > max_forward:
                self.node.get_logger().error(
                    f"LiDAR 전진 타임아웃 ({elapsed:.1f}s > {max_forward}s)")
                self._abort_forward_with_penalty("lidar_timeout", d_lat=NAN)
            return

        # 아래 안전/거리 판정은 반드시 같은 검출 프레임을 본다. d_lateral 과
        # detection_time 을 따로 읽으면 marker callback 이 두 호출 사이에 들어와
        # 실제 연속 초과 프레임 하나를 건너뛸 수 있다.
        marker_snap = self.node.marker_tracker.get_current_motion_snapshot()

        # 마커 연속 미검출 체크 (age 기준)
        age = marker_snap["age_sec"]
        max_age = float(self.node._p("ss_marker_forward_max_age"))
        if age > max_age:
            self._marker_lost_count += 1
        else:
            self._marker_lost_count = 0

        grace = int(self.node._p("ss_marker_grace_frames"))
        if self._marker_lost_count >= grace:
            self.node.get_logger().warn(
                f"마커 연속 미검출 {self._marker_lost_count} polls "
                f"(> {grace}) — trial 종료")
            self._abort_forward_with_penalty("marker_lost", d_lat=NAN)
            return

        # 실시간 d_lateral 한계 체크. 연속 N *프레임* 초과일 때만 발동한다.
        # AprilTag pose ambiguity flip 같은 단발 outlier 가 0.5m 급 점프를
        # 만들 수 있어서, 1프레임만으로 발동하면 false abort 위험이 있다.
        #
        # [2026-08-06] 예전에는 이 카운터를 poll 마다 올렸다. 이 poll 은 10Hz 인데
        # 마커 검출은 ~3.5Hz(0.28s 간격)라, get_current_d_lateral() 이 **같은 프레임의
        # 같은 값**을 약 2.8회 돌려준다. 그래서 나쁜 검출 **하나**가 혼자 3 poll 을
        # 채워 가드를 통과했다 — consec=3 이 사실상 consec=1 이었다.
        # 08-05 세션 uid=93 이 이렇게 죽었다: d_lat 이 +0.22 → −1.25 → +0.30 으로
        # 한 프레임만 튀었는데(횡 5.5m/s, 전진 속도의 18배로 물리적으로 불가능)
        # trial 이 종료되고 보상 −132 를 받았다. 나머지 20건은 진짜 초과였다.
        # → 프레임 타임스탬프가 바뀔 때만 센다. 검출/poll Hz 가 어떻게 바뀌어도
        #   "서로 다른 관측 N개" 라는 의미가 유지된다.
        d_lat_now = marker_snap["d_lateral"]
        max_d = float(self.node._p("max_d_lateral_m"))
        if not math.isnan(d_lat_now):
            det_t = marker_snap["detection_time"]
            is_new_frame = det_t != self._dlat_last_det_t
            if abs(d_lat_now) > max_d:
                if is_new_frame:
                    self._dlat_over_count += 1
                    self._dlat_last_det_t = det_t
            else:
                # 한계 아래로 돌아오면 즉시 초기화한다 (같은 프레임이어도 무해).
                self._dlat_over_count = 0
                self._dlat_last_det_t = det_t
            consec = int(self.node._p("ss_dlat_limit_consec_frames"))
            if self._dlat_over_count >= consec:
                self.node.get_logger().warn(
                    f"d_lateral={d_lat_now:+.3f}m > limit {max_d}m "
                    f"(연속 {self._dlat_over_count} 프레임) — trial 종료")
                self._abort_forward_with_penalty("d_lateral_limit", d_lat=d_lat_now)
                return
        # NaN(일시 미검출) 프레임은 카운터를 유지한다. lost 처리는 위 grace 가 담당.
        # 진단용으로 1초마다 현재 d_lat 을 찍어 실시간 체크 동작을 확인한다.
        now = time.time()
        if now - self._last_dlat_log > 1.0:
            self._last_dlat_log = now
            d_str = f"{d_lat_now:+.3f}" if not math.isnan(d_lat_now) else "nan"
            yaw_deg = self.node.marker_tracker.get_live_status()["yaw_marker_deg"]
            y_str = f"{yaw_deg:+.1f}" if not math.isnan(yaw_deg) else "nan"
            self.node.get_logger().info(
                f"  [forward] d_lat={d_str}m yaw={y_str}deg (limit ±{max_d}m)")

        # 마커가 너무 가까우면 충돌 방지로 전진 중지
        dist_m = marker_snap["distance_m"]
        min_dist = float(self.node._p("ss_min_marker_dist_m"))
        if not math.isnan(dist_m) and dist_m < min_dist:
            self.node.get_logger().warn(
                f"마커 {dist_m:.2f}m < 최소거리 {min_dist}m — 전진 중지")
            traveled_est = NAN
            fwd_now = marker_snap["forward_dist"]
            if not math.isnan(fwd_now) and self._forward_start_fwd is not None:
                traveled_est = fwd_now - self._forward_start_fwd
            self._forward_finish(traveled_est)
            return

        fwd_now = marker_snap["forward_dist"]
        if math.isnan(fwd_now):
            # 마커 일시 미검출. 위 grace 체크가 처리한다.
            pass
        else:
            # fwd_dist 는 reference 에서 heading 방향으로 전진한 거리라 증가한다
            traveled = fwd_now - self._forward_start_fwd
            D = float(self.node._p("ss_forward_distance_m"))
            if traveled >= D:
                self._forward_finish(traveled)
                return

        # 안전 타임아웃
        elapsed = self._forward_elapsed_sec()
        max_forward = float(self.node._p("ss_max_forward_sec"))
        if elapsed > max_forward:
            self.node.get_logger().warn(
                f"전진 타임아웃 ({elapsed:.1f}s > {max_forward}s) — 종료")
            self._forward_finish(NAN)

    def _finish_lidar_trial(self, final) -> None:
        """Close a LiDAR-authority trial after the endpoint has settled.

        The zero Twist was already sent when braking started.  Keeping that
        command separate from this final measurement prevents a second stop
        command from hiding how far the robot coasted after the first one.
        """
        if self._forward_poll_timer is not None:
            self.node.destroy_timer(self._forward_poll_timer)
            self._forward_poll_timer = None
        try:
            self.node.marker_tracker.stop_collecting()
            self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"lidar finish marker flush 실패: {e}")
        command = self._lidar_stop_command
        command_x = command.x if command is not None else NAN
        traveled = (self._forward_start_fwd - final.x
                    if self._forward_start_fwd is not None else NAN)
        metrics = self._fwd_metrics or {}
        dlat_mean = metrics.get(
            "mean_abs", abs(final.d_lat) if math.isfinite(final.d_lat) else NAN)
        dlat_rms = metrics.get("rms", dlat_mean)
        stats_written = False
        try:
            self.node._write_stats(
                reason="lidar_stop_success", ep_reward=NAN,
                d_mean=dlat_mean, d_max=dlat_rms,
                trial_uid=self.node._trial_uid, condition=self._condition,
                block_idx=self._block_idx, warmup=self._is_warmup,
                roll_deg=float(self._prev_raw_obs[0]),
                pitch_deg=float(self._prev_raw_obs[1]),
                ref_refreshed=self._ref_refreshed,
                ref_n_frames=self._ref_n_frames,
                **self._stats_metric_kwargs(),
                lidar_start_x=self._forward_start_fwd,
                lidar_start_dlat=self._lidar_initial_dlat,
                lidar_start_yaw_deg=self._lidar_initial_yaw_deg,
                lidar_forward_start_t=self._forward_motion_start_wall_time,
                lidar_final_t=self._lidar_final_time,
                lidar_stop_command_x=command_x,
                lidar_final_x=final.x,
                lidar_final_dlat=final.d_lat,
                lidar_heading_error_deg=final.heading_error_deg)
            stats_written = True
        except Exception as e:
            self.node.get_logger().error(f"LiDAR stats write 실패: {e}")
        if (stats_written and self._condition and not self._is_warmup
                and self._schedule()):
            self._sched_pos += 1
            self.save_session_state()
        self.node._log_event(
            "SS_LIDAR_TRIAL_DONE",
            f"uid={self.node._trial_uid} x_command={command_x:.4f} "
            f"x_final={final.x:.4f} d_lat={final.d_lat:.4f} "
            f"heading_error_deg={final.heading_error_deg:.4f} "
            f"traveled={traveled:.4f}")
        self._to_wait_return()
        self.node.get_logger().info(
            f"\n  === LiDAR trial #{self._trial_idx} 완료: "
            f"x={final.x:.3f}m, d_lat={final.d_lat:+.3f}m, "
            f"heading 오차={final.heading_error_deg:+.2f}deg. "
            "로봇을 출발선으로 복귀한 뒤 [f]/Enter ===\n")

    def _consume_forward_metrics_once(self) -> None:
        """전진 중 모은 marker 프레임을 **한 번만** 지표로 바꾼다 (abort 경로용).

        예전에는 abort 에서 `stop_collecting()` 만 불러 버퍼를 방치했다. 그래서 live abort
        행은 `_fwd_metrics=None` 으로 stats 지표 7개가 전부 NaN 이 됐고, R120 v4 의 P 5행
        (uid 16/20/22/30/42)에서 B 응답이 결측됐다. 프레임 자체는 남아 있었으므로 원인은
        데이터 부재가 아니라 **추출 호출 누락**이었다 (2026-08-31 확인).

        다만 무조건 추출하면 두 경로가 깨진다:
          - settle abort(`_forward_finish`)는 **이미** 추출하고 버퍼를 비운 뒤 abort 로
            온다 → 재추출은 빈 dict 를 돌려주고 **유한한 값을 NaN 으로 파괴**한다.
          - lidar 경로는 `_fwd_metrics` 를 `_lidar_trajectory.metrics()` 로 채운다 →
            marker 지표로 덮으면 다른 센서 값이 같은 열에 섞인다.
        그래서 **이미 값이 있으면 손대지 않고**, 나아가 **marker 모드일 때만** 소비한다.

        보상은 이 지표에서 나오지 않는다 — abort 보상은 인자 `d_lat` 과
        `mdp.compute_reward()` 로 계산된다. 즉 이 메서드는 동결된 보상 계약을 건드리지 않고
        stats 지표 열만 채운다.
        """
        if self._fwd_metrics is not None:
            return
        # **센서 출처 확인이 먼저다.** lidar 모드에서는 `_lidar_trajectory.metrics()` 가
        # 채워지기 **전에** abort 로 들어오는 경로가 있다 (`_finish_lidar_marker_matched`
        # 의 `final.action != "success"`, `_poll_lidar_braking` settle 실패, guard/timeout).
        # 그때 marker 지표로 채우면 lidar 모드 trial 의 stats 열에 marker 값이 들어간다 —
        # `_fwd_metrics is None` 검사만으로는 이 구멍이 막히지 않는다
        # (Codex `20260831_163652` F1). 값을 만들지 않고 수집만 정리한다.
        if str(self.node._p("ss_forward_distance_source")) == "lidar_wall":
            try:
                self.node.marker_tracker.stop_collecting()
            except Exception as e:
                self.node.get_logger().debug(
                    f"abort_forward: stop_collecting 실패: {e}")
            return
        try:
            met = self.node.marker_tracker.get_forward_phase_metrics(
                max_d_lateral_m=float(self.node._p("max_d_lateral_m")))
        except Exception as e:
            self.node.get_logger().debug(
                f"abort_forward: forward metrics 추출 실패: {e}")
            try:
                self.node.marker_tracker.stop_collecting()
            except Exception as e2:
                self.node.get_logger().debug(
                    f"abort_forward: stop_collecting 실패: {e2}")
            return
        if int((met or {}).get("n_used", 0)) > 0:
            self._fwd_metrics = met
            self._fwd_metrics_source = "marker_abort"
            # 조기종료라 관측 구간이 잘렸고 settle 프레임도 없다.
            self._fwd_truncated = True
        # 프레임이 없으면 값을 만들지 않는다 (조용한 0 금지) — source 는 빈 문자열로 남는다.

    def _abort_forward_with_penalty(self, reason: str, d_lat: float, *,
                                    twist_already_stopped: bool = False,
                                    lidar_final=None) -> None:
        """전진 중단 (marker_lost / d_lateral_limit 등). penalty reward 로 buffer push.

        fall 과 달리 사람 개입 없이 WAIT_RETURN 으로 복귀한다 (정상 failure 로 간주).
        """
        if self._forward_poll_timer is not None:
            self.node.destroy_timer(self._forward_poll_timer)
            self._forward_poll_timer = None
        if not twist_already_stopped:
            self.node._stop_twist()

        self._consume_forward_metrics_once()

        # marker_lost 분류
        # 마커 소실 원인은 (a)진짜 횡드리프트 (b)근거리 검출한계 (c)일시 빛반사/블러
        # 로 갈린다. 예전엔 셋 다 max 횡편차 페널티(-cliff)로 똑같이 처리해 buffer 가
        # 오염됐다. 마지막 유효 검출 스냅샷으로 (a) drift 만 페널티를 남기고 (b)(c) 는 제외.
        snap = self.node.marker_tracker.get_last_valid_snapshot()
        snap_str = ""
        skip_buffer = False
        if reason == "marker_lost":
            snap_str = (
                f" last_valid[d_lat={snap['d_lateral']:+.3f}m "
                f"dist={snap['distance_m']:.2f}m "
                f"yaw={snap['yaw_deg']:+.1f}deg "
                f"age={snap['age_sec']:.1f}s]")
            lv_dlat = snap["d_lateral"]
            lv_dist = snap["distance_m"]
            drift_dlat = float(self.node._p("ss_marker_lost_drift_dlat"))
            near_dist = float(self.node._p("ss_marker_lost_near_dist"))
            is_drift = (not math.isnan(lv_dlat) and not math.isnan(lv_dist)
                        and abs(lv_dlat) > drift_dlat and lv_dist >= near_dist)
            if is_drift:
                # 멀리서 횡편차가 누적돼 이탈한 경우. 마지막 유효 d_lat 으로 페널티
                d_lat = abs(lv_dlat)
                reason = "marker_lost_drift"
            else:
                # 근거리 검출한계 / 일시 노이즈. 오염 방지로 buffer·stats 에서 제외
                skip_buffer = True
                reason = "marker_lost_skip"

        # penalty reward 계산 (reward_alpha 기반 + terminal penalty)
        if not math.isnan(d_lat):
            d_lat_for_reward = abs(d_lat)
        else:
            d_lat_for_reward = float(self.node._p("max_d_lateral_m"))  # 안전 fallback
        a = self._prev_action if self._prev_action is not None else np.zeros(3)
        reward = self.node.mdp.compute_reward(
            d_lat_for_reward, a[0], a[1], a[2])
        reward += float(self.node._p("d_lateral_terminal_reward"))

        # Buffer push (terminal=True). marker_lost_skip 은 push/stats 생략
        if skip_buffer:
            self.node.get_logger().warn(
                f"  trial #{self._trial_idx} → marker_lost (buffer 제외, "
                f"drift 아님){snap_str}")
            try:
                self.node.marker_tracker.flush_frame_log(
                    self.node._marker_frames_csv, append=True)
            except Exception as e:
                self.node.get_logger().debug(f"abort_forward: flush 실패: {e}")
            self.node._log_event("SS_ABORT_FORWARD",
                f"trial={self._trial_idx} reason={reason} "
                f"d_lat=nan reward=skip{snap_str}", reward=NAN)
            self._maybe_checkpoint()
            # buffer 에 넣지 않았으므로 **폐기**다 — 종료 지점에서 원장에 남긴다.
            self._close_attempt_if_open("marker_lost", note=f"skip_buffer:{reason}")
            self._to_wait_return()
            self.node.get_logger().info(
                f"\n  === Trial #{self._trial_idx} 종료 ({reason}, buffer 제외). "
                f"로봇 복귀 후 [f]/Enter/서비스 호출 ===\n")
            return

        if (self._prev_obs is not None and self._prev_action is not None and
                not self.node._p("ss_buffer_success_only")):
            next_state = np.zeros_like(self._prev_obs)
            if not self.node._p("eval_mode"):
                self.node.buffer.push(
                    self._prev_obs, self._prev_action, reward,
                    next_state, True, d_lat_for_reward)
                self.node._total_steps += 1
                self.node._total_episodes += 1
                # penalty transition 도 buffer 에 들어가므로 **보존**이다 (폐기가 아니다).
                self.node.record_attempt(OUTCOME_RETAINED, trial_idx=self._trial_idx,
                                         condition=self._condition,
                                         commanded=getattr(self, "_last_commanded", None),
                                         apply_ok=getattr(self, "_last_apply_ok", None),
                                         note=f"penalty:{reason}")

            try:
                if not self.node._p("eval_mode"):
                    self.node._step_logger.push(
                        ep_id=self._trial_idx, step_idx=1,
                        prev_obs=self._prev_raw_obs,
                        action=self._prev_action,
                        reward=reward,
                        next_obs=np.zeros(OBS_DIM, dtype=np.float32),
                        d_lateral=d_lat_for_reward,
                        terminal=True, truncated=False, success=False,
                        offset_x=self.node._offset_x,
                        offset_y=self.node._offset_y,
                        payload_mass=self.node._payload_mass,
                    )
                    self.node._step_logger.flush_episode(end_reason=reason)
            except Exception as e:
                self.node.get_logger().warn(f"step_logger 실패: {e}")

        # marker frame flush
        try:
            self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
        except Exception as e:
            self.node.get_logger().debug(f"abort_forward: flush_frame_log 실패: {e}")
        # training_stats row
        try:
            self.node._episode_step = 1
            # 조기종료 trial 도 조건 라벨을 남긴다. 프로토콜 §6 이 d_lat 한계 조기종료를
            # "폐기 금지, 조건 실패로 집계" 로 사전확정했으므로 조건별 성공률을 stats CSV
            # 만으로 계산할 수 있어야 한다.
            roll = float(self._prev_raw_obs[0]) if self._prev_raw_obs is not None else NAN
            pitch = float(self._prev_raw_obs[1]) if self._prev_raw_obs is not None else NAN
            final_kwargs = {}
            if lidar_final is not None:
                command = self._lidar_stop_command
                final_kwargs = {
                    "lidar_stop_command_x": (
                        command.x if command is not None else NAN),
                    "lidar_final_x": lidar_final.x,
                    "lidar_final_dlat": lidar_final.d_lat,
                    "lidar_heading_error_deg": lidar_final.heading_error_deg,
                }
            self.node._write_stats(
                reason=reason, ep_reward=reward,
                d_mean=d_lat_for_reward, d_max=d_lat_for_reward,
                trial_uid=self.node._trial_uid, condition=self._condition,
                block_idx=self._block_idx, warmup=self._is_warmup,
                roll_deg=roll, pitch_deg=pitch,
                ref_refreshed=self._ref_refreshed,
                ref_n_frames=self._ref_n_frames,
                **self._stats_metric_kwargs(), **final_kwargs)
        except Exception as e:
            self.node.get_logger().error(f"stats write (abort) 실패: {e}")

        # snap_str 은 위 marker_lost 분류부에서 채워진다 (d_lateral_limit 이면 "")
        self.node._log_event("SS_ABORT_FORWARD",
            f"trial={self._trial_idx} reason={reason} "
            f"d_lat={d_lat:.4f} reward={reward:.3f}{snap_str}",
            reward=reward)
        self.node.get_logger().warn(
            f"  trial #{self._trial_idx} → {reason} (reward={reward:+.2f}){snap_str}")

        # SAC update. fall 과 달리 정상 transition 이라 학습을 돌린다
        if not self.node._p("eval_mode"):
            try:
                self.node._do_sac_updates()
            except Exception as e:
                self.node.get_logger().warn(f"SAC update 실패: {e}")

        # 실패 경로에서도 buffer 소실 방지를 위해 checkpoint
        self._maybe_checkpoint()

        # push 가 없었던 경우(eval_mode / ss_buffer_success_only=true)는 보존이 아니다.
        self._close_attempt_if_open("other", note=f"penalty_no_push:{reason}")
        self._to_wait_return()
        self.node.get_logger().info(
            f"\n  === Trial #{self._trial_idx} 종료 ({reason}). "
            f"로봇 복귀 후 [f]/Enter/서비스 호출 ===\n")

    def _forward_finish(self, traveled: float) -> None:
        if self._forward_poll_timer is not None:
            self.node.destroy_timer(self._forward_poll_timer)
            self._forward_poll_timer = None

        self.node._stop_twist()

        # 정지 settle (0.5s). d_lateral 측정 안정화용
        time.sleep(float(self.node._p("ss_post_forward_settle_sec")))

        # 전진 중 모은 프레임 지표 추출 (평균/RMS 외에 치우침·드리프트·종점도 함께)
        max_d = float(self.node._p("max_d_lateral_m"))
        consec = int(self.node._p("ss_dlat_limit_consec_frames"))
        met = self.node.marker_tracker.get_forward_phase_metrics(
            max_d_lateral_m=max_d)
        self._fwd_metrics = met
        self._fwd_metrics_source = "marker_normal"
        self._fwd_truncated = False
        n_used = int(met["n_used"])
        d_lat_mean, d_lat_rms = met["mean_abs"], met["rms"]
        fwd_mean, dist_mean = met["fwd_mean"], met["dist_mean"]

        # poll timer 를 끈 직후에도 marker callback 은 settle 동안 계속 프레임을
        # 수집한다. 전체 검출 순서를 다시 확인해 정지 직전 race 로 놓친 연속 초과를
        # success transition 으로 보존하지 않는다.
        max_over_run = int(met.get("max_consecutive_over_limit", 0))
        if max_over_run >= consec:
            d_lat_peak = float(met["max_abs"])
            self.node.get_logger().warn(
                f"settle 포함 d_lateral > {max_d}m 연속 {max_over_run} 프레임 "
                f"— success 대신 안전 실패로 기록")
            self.node._log_event(
                "SS_DLAT_SETTLE_ABORT",
                f"trial={self._trial_idx} max_run={max_over_run} "
                f"max_abs={d_lat_peak:.4f} limit={max_d:.4f}")
            self._abort_forward_with_penalty(
                "d_lateral_limit", d_lat=d_lat_peak,
                twist_already_stopped=True)
            return

        if n_used < int(self.node._p("ss_min_frames_forward")):
            self.node.get_logger().error(
                f"전진 중 유효 프레임 부족 ({n_used}) — trial 폐기, WAIT_RETURN")
            self.node._log_event("SS_LOW_FRAMES", f"n={n_used}")
            self._censor_and_return("low_frames_forward", note=f"n={n_used}")
            return

        self.node.get_logger().info(
            f"  전진 종료 — traveled={traveled:.2f}m, n_frames={n_used}, "
            f"d_lat_rms={d_lat_rms*100:.1f}cm, d_lat_mean={d_lat_mean*100:.1f}cm, "
            f"fwd_avg={fwd_mean:+.2f}m, dist_avg={dist_mean:.2f}m")
        # 평균만 보면 "치우쳤다" 와 "흔들렸다" 가 구분되지 않아 함께 찍는다
        self.node.get_logger().info(
            f"    치우침={met['bias']*100:+.1f}cm  잔차sd={met['resid_sd']*100:.1f}cm  "
            f"최대={met['max_abs']*100:.1f}cm  드리프트={met['drift_cm_per_m']:+.2f}cm/m  "
            f"종점={met['d_lat_end']*100:+.1f}cm  구간={met['span_m']:.2f}m")

        self._state = SS_MEASURE
        self._do_measure(d_lat_mean, d_lat_rms, traveled, n_used,
                         fwd_mean, dist_mean)

    def _do_measure(self, d_lat_mean: float, d_lat_rms: float,
                    traveled: float, n_used: int,
                    fwd_mean: float, dist_mean: float) -> None:
        """Reward 계산 + buffer push + SAC update."""
        a = self._prev_action
        # reward 는 RMS 로 평가 (노이즈에 강함)
        reward = self.node.mdp.compute_reward(d_lat_rms, a[0], a[1], a[2])

        # Bandit 이라 next_state 는 의미 없음 (terminal=True)
        next_state = np.zeros_like(self._prev_obs)

        # Buffer push (terminal=True). 평가 모드에선 학습 데이터 오염 방지로 skip
        if not self.node._p("eval_mode"):
            self.node.buffer.push(
                self._prev_obs, a, reward, next_state, True, d_lat_rms)
            self.node._total_steps += 1
            self.node._total_episodes += 1
            # 보존 — 원장에 남기고 draw 를 소비한다. `retained` 는 commanded·apply_ok=True 와
            # 요청==명령을 요구하므로(collection_integrity) 계약 위반이면 기록이 거부된다.
            self.node.record_attempt(OUTCOME_RETAINED, trial_idx=self._trial_idx,
                                     condition=self._condition,
                                     commanded=getattr(self, "_last_commanded", None),
                                     apply_ok=getattr(self, "_last_apply_ok", None))

        # Step-level raw log
        try:
            if not self.node._p("eval_mode"):
                self.node._step_logger.push(
                    ep_id=self.node._trial_uid,
                    step_idx=1,
                    prev_obs=self._prev_raw_obs,
                    action=a,
                    reward=reward,
                    next_obs=np.zeros(OBS_DIM, dtype=np.float32),
                    d_lateral=d_lat_rms,
                    terminal=True,
                    truncated=False,
                    success=False,
                    offset_x=self.node._offset_x,
                    offset_y=self.node._offset_y,
                    payload_mass=self.node._payload_mass,
                )
                self.node._step_logger.flush_episode(end_reason="stationary_trial")
        except Exception as e:
            self.node.get_logger().warn(f"step_logger 실패: {e}")

        self.node.get_logger().info(
            f"  reward={reward:+.3f}, buffer={len(self.node.buffer)}")
        self.node._log_event("SS_MEASURE",
            f"trial={self._trial_idx} "
            f"d_lat_rms={d_lat_rms:.4f} d_lat_mean={d_lat_mean:.4f} "
            f"traveled={traveled:.2f} n={n_used} "
            f"fwd_avg={fwd_mean:.2f} dist_avg={dist_mean:.2f} "
            f"reward={reward:.3f}",
            delta_x=a[0], delta_y=a[1], delta_mass=a[2], reward=reward)

        # SAC update
        if not self.node._p("eval_mode"):
            self.node._do_sac_updates()

        # marker frame CSV flush
        try:
            n_mf = self.node.marker_tracker.flush_frame_log(
                self.node._marker_frames_csv, append=True)
            if n_mf > 0:
                self.node.get_logger().debug(
                    f"marker frames saved: {n_mf} rows")
        except Exception as e:
            self.node.get_logger().warn(f"marker frame flush 실패: {e}")

        # training_stats CSV row append (trial 당 1 row)
        try:
            # bandit: ep_steps=1, ep_reward=trial reward, d_lat_mean/max 는 전진 중 프레임의 평균/RMS
            self.node._episode_step = 1
            roll = float(self._prev_raw_obs[0]) if self._prev_raw_obs is not None else NAN
            pitch = float(self._prev_raw_obs[1]) if self._prev_raw_obs is not None else NAN
            self.node._write_stats(
                reason="success", ep_reward=reward,
                d_mean=d_lat_mean, d_max=d_lat_rms,
                trial_uid=self.node._trial_uid, condition=self._condition,
                block_idx=self._block_idx, warmup=self._is_warmup,
                roll_deg=roll, pitch_deg=pitch,
                ref_refreshed=self._ref_refreshed,
                ref_n_frames=self._ref_n_frames,
                **self._stats_metric_kwargs())
        except Exception as e:
            self.node.get_logger().error(f"stats write 실패: {e}")

        # 측정이 성공한 trial 만 스케줄을 소비한다. 폐기(marker_lost/ref_fail)된 trial 은
        # 같은 조건을 그 블록 안에서 다시 시행해야 블록 균형이 유지된다.
        if self._condition and not self._is_warmup and self._schedule():
            self._sched_pos += 1
            self.save_session_state()

        # Checkpoint (옵션)
        self._maybe_checkpoint()

        # 다음 trial 을 위해 수동 복귀를 기다린다
        self._to_wait_return()
        self.node.get_logger().info(
            f"\n  === Trial #{self._trial_idx} 완료. "
            f"로봇을 초기 위치로 복귀시킨 뒤 /payload_rl/start_session 재호출 "
            f"(또는 [f] / Enter) ===\n")

    def _stats_metric_kwargs(self) -> dict:
        """stats CSV 의 확장 지표 컬럼. 측정 전 폐기 trial 은 전부 NaN 으로 남는다."""
        m = self._fwd_metrics or {}
        return {
            "fwd_metrics_source": self._fwd_metrics_source,
            "fwd_truncated": bool(self._fwd_truncated),
            "d_lat_rms": m.get("rms", NAN),
            "d_lat_max_abs": m.get("max_abs", NAN),
            "d_lat_bias": m.get("bias", NAN),
            "d_lat_resid_sd": m.get("resid_sd", NAN),
            "drift_cm_per_m": m.get("drift_cm_per_m", NAN),
            "d_lat_end": m.get("d_lat_end", NAN),
            "span_m": m.get("span_m", NAN),
        }

    def _maybe_checkpoint(self) -> None:
        save_every = int(self.node._p("ss_checkpoint_every_trials"))
        if save_every > 0 and self._trial_idx % save_every == 0:
            try:
                self.node._save_checkpoint()
            except Exception as e:
                self.node.get_logger().warn(f"checkpoint 실패: {e}")

    def _finish_session(self, incomplete: bool = False, verdict: str = "") -> None:
        elapsed = time.time() - self._session_start_time
        valid, attempted, cap = self.collection_progress()
        self.node.get_logger().info(
            f"[STATIONARY] 세션 종료 — valid {valid}/{self._session_trials}, "
            f"시도 {attempted}"+(f"/{cap}" if cap else "")+f", "
            f"{elapsed/60:.1f}분, buffer={len(self.node.buffer)}"
            + ("  ⛔ 학습 부적격" if incomplete else ""))
        self.node._log_event("SS_SESSION_END",
            f"valid={valid} attempted={attempted} cap={cap} "
            f"incomplete={int(bool(incomplete))} elapsed={elapsed:.0f}")
        self._write_session_verdict(incomplete=incomplete, verdict=verdict,
                                    valid=valid, attempted=attempted, cap=cap)
        # done 표시 — 다음 기동이 끝난 세션을 재개하지 않게
        self.save_session_state(done=True)
        try:
            self.node._save_checkpoint()
        except Exception as e:
            self.node.get_logger().warn(f"finish_session: checkpoint 실패: {e}")
        self._state = SS_DONE

    def _write_session_verdict(self, *, incomplete: bool, verdict: str,
                               valid: int, attempted: int, cap: int) -> None:
        """세션 처분을 파일로 남긴다 (사전등록 §1: 표 소진 시 **학습 부적격**).

        `incomplete_for_training` 이 true 면 이 세션은 B/C 학습에 쓰지 않고 진단 자료로만
        보존한다. 폐기를 본 뒤 표를 늘려 다시 채우는 것은 금지다.
        """
        try:
            base = os.path.expanduser(str(self.node._p("results_dir")))
            os.makedirs(base, exist_ok=True)
            led = getattr(self.node, "_censor_ledger", None)
            payload = {
                "valid_transitions": int(valid),
                "planned_valid_trials": int(self._session_trials),
                "attempted": int(attempted),
                "attempt_cap": int(cap),
                "incomplete_for_training": bool(incomplete),
                "verdict": verdict or ("complete" if not incomplete else "incomplete"),
                "action_schedule": self.node.action_schedule_provenance(),
                "censor_ledger": (led.to_dict(include_attempts=False)
                                  if led is not None else None),
                "updated_at": time.time(),
            }
            path = os.path.join(base, "session_verdict.json")
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            os.replace(tmp, path)
        except Exception as e:
            self.node.get_logger().error(f"세션 처분 기록 실패: {e}")

    def _cancel_timers(self) -> None:
        if self._standstill_timer is not None:
            try:
                self.node.destroy_timer(self._standstill_timer)
            except Exception as e:
                self.node.get_logger().debug(f"destroy standstill_timer: {e}")
            self._standstill_timer = None
        if self._forward_poll_timer is not None:
            try:
                self.node.destroy_timer(self._forward_poll_timer)
            except Exception as e:
                self.node.get_logger().debug(f"destroy forward_poll_timer: {e}")
            self._forward_poll_timer = None
