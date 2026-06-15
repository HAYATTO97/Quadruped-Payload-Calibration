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

import math
import time
from typing import Optional

import numpy as np

from payload_rl.mdp import OBS_DIM, ACTION_DIM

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
        self._last_dlat_log: float = 0.0   # 1Hz 진단 로그 타임스탬프
        # Trial 시작 시 offset snapshot — fall 시 revert 용
        self._pre_trial_offset = (0.0, 0.0, 0.0)

    # ═══════════════════════════════════════════
    # Public API — Node 가 호출
    # ═══════════════════════════════════════════

    @property
    def state(self) -> str:
        return self._state

    def start_session(self, n_trials: int) -> None:
        """세션 시작 — 첫 trial 자동 진입."""
        if self._state not in (SS_IDLE, SS_DONE):
            self.node.get_logger().warn(
                f"start_session 무시 (state={self._state})")
            return
        self._session_trials = max(1, n_trials)
        self._trial_idx = 0
        self._session_start_time = time.time()
        self.node.get_logger().info(
            f"[STATIONARY] 세션 시작 — 총 {self._session_trials} trials")
        self.node._log_event("SS_SESSION_START", f"n_trials={self._session_trials}")
        self._begin_next_trial()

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
            self.node._write_stats(
                reason=f"user_abort_{prev_state}",
                ep_reward=0.0, d_mean=0.0, d_max=0.0)
        except Exception as e:
            self.node.get_logger().error(f"stats write (abort) 실패: {e}")

        self.node._log_event("SS_ABORT",
            f"state={prev_state} trial={self._trial_idx}")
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
                if not self.node._p("eval_mode"):
                    self.node.buffer.push(
                        self._prev_obs, self._prev_action, fall_reward,
                        next_state, True, 0.0)
                    self.node._total_steps += 1
                    self.node._total_episodes += 1
                self.node.get_logger().warn(
                    f"  fall transition → buffer (reward={fall_reward:+.1f})")

                # step_logger 에도 같이 기록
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

    def _begin_next_trial(self) -> None:
        """다음 trial 진입. standstill 수집 시작."""
        if self._trial_idx >= self._session_trials:
            self._finish_session()
            return

        self._trial_idx += 1
        self._trial_start_time = time.time()
        self._standstill_buf = []

        # trial 간 offset reset (one-shot bandit)
        # ss_reset_offset_each_trial=true 면 매 trial 시작 시 init 값으로 복귀.
        # false 면 contextual bandit (이전 trial 의 누적 offset 을 그대로 context 로 사용).
        if bool(self.node._p("ss_reset_offset_each_trial")):
            ox0 = float(self.node._p("init_offset_x"))
            oy0 = float(self.node._p("init_offset_y"))
            m0 = float(self.node._p("payload_mass"))
            cur = (self.node._offset_x, self.node._offset_y, self.node._payload_mass)
            if cur != (ox0, oy0, m0):
                self.node._offset_x = ox0
                self.node._offset_y = oy0
                self.node._payload_mass = m0
                self.node._apply_offset(ox0, oy0, m0)
                self.node.get_logger().info(
                    f"  offset reset → ({ox0:+.3f}, {oy0:+.3f}), mass={m0:.2f}kg")

        # fall 시 revert 할 offset snapshot. reset 이후에 찍어야 fall 복구가 init 값으로 돌아간다
        self._pre_trial_offset = (self.node._offset_x,
                                  self.node._offset_y,
                                  self.node._payload_mass)

        # 시작 전 안전 상태 확인
        if self._check_safety():
            return  # SS_EMERGENCY 로 전환됨

        # marker tracker reset + init phase 로 기준선 수집
        self.node.marker_tracker.reset_for_new_episode(episode_id=self._trial_idx)
        self.node.marker_tracker.start_collecting("init")

        duration = float(self.node._p("ss_standstill_duration_sec"))
        self._state = SS_STANDSTILL
        self.node.get_logger().info(
            f"\n>>> [STATIONARY] Trial #{self._trial_idx}/{self._session_trials} — "
            f"standstill {duration}s (obs 평균 + 마커 기준선 수집)")
        self.node._log_event("SS_TRIAL_START",
            f"trial={self._trial_idx}/{self._session_trials}")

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

        # 마커 기준선 확정
        ok = self.node.marker_tracker.finalize_reference_line()
        if not ok:
            self.node.get_logger().error(
                "기준선 설정 실패 — trial 취소, WAIT_RETURN 으로 복귀")
            self.node._log_event("SS_REF_FAIL",
                f"trial={self._trial_idx}")
            self._to_wait_return()
            return

        if len(self._standstill_buf) < 3:
            self.node.get_logger().error(
                f"standstill obs 부족 ({len(self._standstill_buf)}) — trial 취소")
            self._to_wait_return()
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
        """Action 선택 + 적용 (순간 상태)."""
        action = self.node._select_action(self._prev_obs)
        self._prev_action = action.astype(np.float32)
        applied = self.node._apply_action(action)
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
            self._to_wait_return()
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

    def _begin_forward(self) -> None:
        # [s] abort 가 DECIDE 체인(sleep ~3s) 도중에 들어오면 state 는 이미
        # SS_IDLE 이다. 그대로 전진하면 abort 가 무력화되므로 막는다.
        if self._state != SS_DECIDE:
            self.node.get_logger().warn(
                f"_begin_forward 진입 시 state={self._state} (abort 추정) — 전진 취소")
            return
        self._marker_lost_count = 0
        self._dlat_over_count = 0
        lin_x = float(self.node._p("ss_forward_lin_x"))

        # 1. Walk mode 진입 (1s 정도 걸리고, 자세 보정으로 marker frame 위치가 바뀜)
        self.node._ensure_walk_mode()

        # 2. Ref 재고정. standstill 종료부터 walk 진입 사이의 자세 변화 때문에
        #    d_lat 가 이미 0 이 아닌 채로 forward 가 시작되면 첫 poll 에서 false
        #    d_lat_limit 이 걸린다. 이를 막기 위함.
        refresh_sec = float(self.node._p("ss_ref_refresh_sec"))
        if refresh_sec > 0:
            self.node.marker_tracker.start_collecting("init")
            time.sleep(refresh_sec)
            ok = self.node.marker_tracker.finalize_reference_line()
            if not ok:
                self.node.get_logger().warn(
                    "ref 재고정 실패 — standstill 시점 ref 유지")

        # 3. 재고정된 ref 기준으로 fwd_now 를 스냅샷
        fwd_now = self.node.marker_tracker.get_current_forward_dist()
        if math.isnan(fwd_now):
            self.node.get_logger().warn(
                "전진 시작 시점 fwd_dist NaN — 마커 미검출. WAIT_RETURN 으로 복귀")
            self._to_wait_return()
            return

        self._forward_start_fwd = fwd_now
        self._state = SS_FORWARD

        # 4. 전진 중 마커 프레임 수집 시작 + twist
        self.node.marker_tracker.start_collecting("forward", step_idx=1)
        self.node._start_twist(lin_x)

        self.node.get_logger().info(
            f"  전진 시작 — fwd_start={fwd_now:+.2f}m, "
            f"target_D={self.node._p('ss_forward_distance_m')}m")

        # 거리 polling (10 Hz)
        self._forward_poll_timer = self.node.create_timer(
            0.1, self._on_forward_poll)

    def _on_forward_poll(self) -> None:
        if self._state != SS_FORWARD:
            return
        # 전진 중 넘어짐 감지
        if self._check_safety():
            return

        # 마커 연속 미검출 체크 (age 기준)
        age = self.node.marker_tracker.get_detection_age()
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

        # 실시간 d_lateral 한계 체크. 연속 N프레임 초과일 때만 발동한다.
        # AprilTag pose ambiguity flip 같은 단발 outlier 가 0.5m 급 점프를
        # 만들 수 있어서, 1프레임만으로 발동하면 false abort 위험이 있다.
        d_lat_now = self.node.marker_tracker.get_current_d_lateral()
        max_d = float(self.node._p("max_d_lateral_m"))
        if not math.isnan(d_lat_now):
            if abs(d_lat_now) > max_d:
                self._dlat_over_count += 1
            else:
                self._dlat_over_count = 0
            consec = int(self.node._p("ss_dlat_limit_consec_frames"))
            if self._dlat_over_count >= consec:
                self.node.get_logger().warn(
                    f"d_lateral={d_lat_now:+.3f}m > limit {max_d}m "
                    f"(연속 {self._dlat_over_count} polls) — trial 종료")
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
        dist_m = self.node.marker_tracker.get_current_distance_to_marker()
        min_dist = float(self.node._p("ss_min_marker_dist_m"))
        if not math.isnan(dist_m) and dist_m < min_dist:
            self.node.get_logger().warn(
                f"마커 {dist_m:.2f}m < 최소거리 {min_dist}m — 전진 중지")
            traveled_est = NAN
            fwd_now = self.node.marker_tracker.get_current_forward_dist()
            if not math.isnan(fwd_now) and self._forward_start_fwd is not None:
                traveled_est = fwd_now - self._forward_start_fwd
            self._forward_finish(traveled_est)
            return

        fwd_now = self.node.marker_tracker.get_current_forward_dist()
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
        elapsed = time.time() - self._trial_start_time
        max_forward = float(self.node._p("ss_max_forward_sec"))
        if elapsed > max_forward:
            self.node.get_logger().warn(
                f"전진 타임아웃 ({elapsed:.1f}s > {max_forward}s) — 종료")
            self._forward_finish(NAN)

    def _abort_forward_with_penalty(self, reason: str, d_lat: float) -> None:
        """전진 중단 (marker_lost / d_lateral_limit 등). penalty reward 로 buffer push.

        fall 과 달리 사람 개입 없이 WAIT_RETURN 으로 복귀한다 (정상 failure 로 간주).
        """
        if self._forward_poll_timer is not None:
            self.node.destroy_timer(self._forward_poll_timer)
            self._forward_poll_timer = None
        self.node._stop_twist()

        # 수집 중이던 marker 프레임 폐기
        try:
            self.node.marker_tracker.stop_collecting()
        except Exception as e:
            self.node.get_logger().debug(f"abort_forward: stop_collecting 실패: {e}")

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
            self._to_wait_return()
            self.node.get_logger().info(
                f"\n  === Trial #{self._trial_idx} 종료 ({reason}, buffer 제외). "
                f"로봇 복귀 후 [f]/Enter/서비스 호출 ===\n")
            return

        if self._prev_obs is not None and self._prev_action is not None:
            next_state = np.zeros_like(self._prev_obs)
            if not self.node._p("eval_mode"):
                self.node.buffer.push(
                    self._prev_obs, self._prev_action, reward,
                    next_state, True, d_lat_for_reward)
                self.node._total_steps += 1
                self.node._total_episodes += 1

            try:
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
            self.node._write_stats(
                reason=reason, ep_reward=reward,
                d_mean=d_lat_for_reward, d_max=d_lat_for_reward)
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

        # 전진 중 모은 프레임 통계 추출
        d_lat_mean, d_lat_rms, fwd_mean, dist_mean, n_used = \
            self.node.marker_tracker.get_forward_phase_stats()

        if n_used < int(self.node._p("ss_min_frames_forward")):
            self.node.get_logger().error(
                f"전진 중 유효 프레임 부족 ({n_used}) — trial 폐기, WAIT_RETURN")
            self.node._log_event("SS_LOW_FRAMES", f"n={n_used}")
            self._to_wait_return()
            return

        self.node.get_logger().info(
            f"  전진 종료 — traveled={traveled:.2f}m, n_frames={n_used}, "
            f"d_lat_rms={d_lat_rms*100:.1f}cm, d_lat_mean={d_lat_mean*100:.1f}cm, "
            f"fwd_avg={fwd_mean:+.2f}m, dist_avg={dist_mean:.2f}m")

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

        # Step-level raw log
        try:
            self.node._step_logger.push(
                ep_id=self._trial_idx,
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
            self.node._write_stats(
                reason="success", ep_reward=reward,
                d_mean=d_lat_mean, d_max=d_lat_rms)
        except Exception as e:
            self.node.get_logger().error(f"stats write 실패: {e}")

        # Checkpoint (옵션)
        self._maybe_checkpoint()

        # 다음 trial 을 위해 수동 복귀를 기다린다
        self._to_wait_return()
        self.node.get_logger().info(
            f"\n  === Trial #{self._trial_idx} 완료. "
            f"로봇을 초기 위치로 복귀시킨 뒤 /payload_rl/start_session 재호출 "
            f"(또는 [f] / Enter) ===\n")

    def _maybe_checkpoint(self) -> None:
        save_every = int(self.node._p("ss_checkpoint_every_trials"))
        if save_every > 0 and self._trial_idx % save_every == 0:
            try:
                self.node._save_checkpoint()
            except Exception as e:
                self.node.get_logger().warn(f"checkpoint 실패: {e}")

    def _finish_session(self) -> None:
        elapsed = time.time() - self._session_start_time
        self.node.get_logger().info(
            f"[STATIONARY] 세션 종료 — {self._session_trials} trials, "
            f"{elapsed/60:.1f}분, buffer={len(self.node.buffer)}")
        self.node._log_event("SS_SESSION_END",
            f"n_trials={self._session_trials} elapsed={elapsed:.0f}")
        try:
            self.node._save_checkpoint()
        except Exception as e:
            self.node.get_logger().warn(f"finish_session: checkpoint 실패: {e}")
        self._state = SS_DONE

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
