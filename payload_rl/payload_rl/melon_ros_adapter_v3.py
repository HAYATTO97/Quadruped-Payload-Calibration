#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 ROS 어댑터 — 순수 core(AdapterCoreV3) + 얇은 ROS Node. Marker provider 를 core 가 소유·연결한다.

계약 §5·§10, Codex 16:20 결함 1 대응. **pin 9 모듈(sac_calibrator/stationary_fsm/…)을 import 하지 않는다**
(`marker_tracker` 만 import-only). ROS 의존은 `create_ros_adapter()` 안에서만 지연 import 한다.

두 층:
  - `AdapterCoreV3` : IMU/Image 콜백을 duck-typed 메시지로 받아 SafetyMonitor·forward 로거·Marker provider 를 갱신하고,
                     관측 조립·IMU/Marker 게이트·측정을 담당한다. **하나의 monotonic clock** 을 주입받아 IMU·Image·게이트가
                     같은 시간축을 쓴다. 하드웨어 없이 테스트된다.
  - `RosRobotAdapterV3(Node)` : 구독/퍼블리시/service 와 이동 명령만. 콜백은 core 로 위임.

이동(`drive_forward`) 은 ArmedContext(정확 숫자 승인) + IMU 게이트 + **Marker freshness 게이트(`require_fresh`)** 를 모두
통과해야 하며, `--run` 은 완전한 런타임 계약의 독립 검토 전까지 런처에서 rc 4 로 차단된다.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import math
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from payload_rl.melon_collect_v2 import SafetyLimitExceeded
from payload_rl.melon_marker_source_v3 import (DETECTOR_CONFIG, LateralDepartureExceeded, MarkerSourceError, MarkerSourceThresholds,
                                               MelonMarkerSourceV3, raw_image_to_gray)
from payload_rl.melon_sequence_v3 import SequenceStepV3

IMU_TOPIC = "/mcu/state/imu"
JOINT_TOPIC = "/mcu/state/jointURDF"
TWIST_TOPIC = "/mcu/command/manual_twist"
SET_PARAM_SERVICE = "/set_param"
IMAGE_TOPIC_DEFAULT = str(DETECTOR_CONFIG["image_topic"])
FORWARD_LOG_NAME = "forward_proprio_v3.csv"


class NotArmed(RuntimeError):
    """정확한 숫자 승인 없이 이동을 요청했다."""


class AdapterContractError(RuntimeError):
    """어댑터 구성 계약 위반(연결·의존·해상도 등). 기동/이동 전에 실패한다."""


class EvidenceFlushError(RuntimeError):
    """기록(증거 flush) 실패 — 정상 trial 에서는 외생 측정 실패로 회계한다(성공 저장 금지)."""


SENSOR_LOSS_PREFIXES = ("imu_no_sample", "imu_stale", "imu_non_finite")


def classify_monitor_reason(reason: str) -> Exception:
    """SafetyMonitor 사유를 동결 회계로 분류: 센서 결손 = 외생(RuntimeError), 자세 초과 = 안전 terminal(SafetyLimitExceeded).
    pre-drive 게이트와 forward 감시 루프가 **같은** 분류를 쓴다(발생 시점에 따라 회계가 달라지지 않게)."""
    if reason.startswith(SENSOR_LOSS_PREFIXES):
        return RuntimeError(f"imu gate: {reason}")
    return SafetyLimitExceeded(reason)


@dataclass(frozen=True)
class SafetyThresholds:
    hard_abort_roll_deg: float
    hard_abort_pitch_deg: float
    imu_stale_s: float

    def __post_init__(self):
        for k, v in self.__dict__.items():
            if v is None or not math.isfinite(float(v)) or float(v) <= 0:
                raise ValueError(f"{k} 는 승인된 양수여야 한다 (TBD 상태로 실행 불가)")


class SafetyMonitor:
    """roll·pitch 각각 검사 + IMU stale/no-sample fail-closed."""

    def __init__(self, thresholds: SafetyThresholds):
        self.t = thresholds
        self.roll = float("nan")
        self.pitch = float("nan")
        self.last_stamp: Optional[float] = None
        self.peak_roll = 0.0
        self.peak_pitch = 0.0

    def update(self, roll_deg: float, pitch_deg: float, stamp: float) -> None:
        self.roll, self.pitch, self.last_stamp = float(roll_deg), float(pitch_deg), float(stamp)
        if math.isfinite(self.roll):
            self.peak_roll = max(self.peak_roll, abs(self.roll))
        if math.isfinite(self.pitch):
            self.peak_pitch = max(self.peak_pitch, abs(self.pitch))

    def reset_peaks(self) -> None:
        self.peak_roll = self.peak_pitch = 0.0

    def snapshot(self, now: float) -> Tuple[float, float, float]:
        age = float("inf") if self.last_stamp is None else max(0.0, now - self.last_stamp)
        return self.roll, self.pitch, age

    def check(self, now: float) -> Optional[str]:
        roll, pitch, age = self.snapshot(now)
        if self.last_stamp is None:
            return "imu_no_sample"
        if age > self.t.imu_stale_s:
            return f"imu_stale:{age:.2f}s"
        if not (math.isfinite(roll) and math.isfinite(pitch)):
            return "imu_non_finite"
        if abs(roll) > self.t.hard_abort_roll_deg:
            return f"roll_abort:{roll:+.2f}"
        if abs(pitch) > self.t.hard_abort_pitch_deg:
            return f"pitch_abort:{pitch:+.2f}"
        return None


class ForwardProprioLogger:
    """forward 구간 proprio 를 timestamp 와 함께 기록. 같은/역행 stamp 는 버린다. privileged 정보(actor 입력 아님)."""

    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.rows: List[Tuple[float, int, int, str, np.ndarray]] = []
        self._last_stamp: Optional[float] = None
        self.dropped_duplicates = 0
        self.dropped_stale = 0

    def append(self, stamp: float, sequence_id: int, step_idx: int, condition: str, obs: Sequence[float],
               *, max_age_s: Optional[float] = None, now: Optional[float] = None) -> bool:
        if self._last_stamp is not None and stamp <= self._last_stamp:
            self.dropped_duplicates += 1
            return False
        if max_age_s is not None and now is not None and now - stamp > max_age_s:
            self.dropped_stale += 1
            return False
        self._last_stamp = float(stamp)
        self.rows.append((float(stamp), int(sequence_id), int(step_idx), str(condition), np.asarray(obs, dtype=np.float32)))
        return True

    def flush(self) -> Optional[str]:
        if not self.path or not self.rows:
            return None
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["stamp", "sequence_id", "step_idx", "condition"] + [f"obs_{i}" for i in range(len(self.rows[0][4]))])
            for stamp, sid, step, cond, obs in self.rows:
                w.writerow([f"{stamp:.6f}", sid, step, cond] + [f"{v:.6f}" for v in obs])
        self.rows.clear()
        return self.path

    def per_trial_counts(self) -> Dict[Tuple[int, int, str], int]:
        out: Dict[Tuple[int, int, str], int] = {}
        for _, sid, step, cond, _ in self.rows:
            out[(sid, step, cond)] = out.get((sid, step, cond), 0) + 1
        return out


@dataclass
class ArmedContext:
    """실행 직전 정확한 숫자 승인. 승인 문자열이 계산값과 정확히 같아야 arm 된다.

    계약(§4): 모든 물리 point·threshold 는 실행 직전 숫자 승인. 문자열은 anchor/범위/delta/roll/pitch/imu_stale 에
    **marker_stale, min_marker_frames, forward speed/duration/settle, max_melon_count, schedule·config sha** 까지 묶는다.
    """
    approved_text: str = ""
    expected_text: str = ""

    @property
    def armed(self) -> bool:
        return bool(self.expected_text) and self.approved_text.strip() == self.expected_text.strip()

    @staticmethod
    def expected_for(*, anchor_y: float, y_min: float, y_max: float, delta_limit: float, roll_abort: float,
                     pitch_abort: float, imu_stale_s: float, marker_stale_s: float, min_marker_frames: int,
                     forward_speed_mps: float, forward_duration_s: float, settle_s: float, max_melon_count: int,
                     schedule_sha256: str, config_sha256: str, max_d_lateral_m: Optional[float] = None,
                     lateral_departure_frames: Optional[int] = None, lateral_departure_s: Optional[float] = None) -> str:
        if len(schedule_sha256) < 12 or len(config_sha256) < 12:
            raise ValueError("schedule/config sha256 이 필요하다")
        text = (f"anchor_y={anchor_y:+.4f};y_min={y_min:+.4f};y_max={y_max:+.4f};delta={delta_limit:.4f};"
                f"roll={roll_abort:.2f};pitch={pitch_abort:.2f};imu_stale={imu_stale_s:.2f};"
                f"marker_stale={marker_stale_s:.2f};min_marker_frames={int(min_marker_frames)};"
                f"speed={forward_speed_mps:.3f};duration={forward_duration_s:.1f};settle={settle_s:.1f};"
                f"max_melons={int(max_melon_count)};schedule={schedule_sha256[:12]};config={config_sha256[:12]}")
        if max_d_lateral_m is not None:
            text += f";max_dlat={float(max_d_lateral_m):.3f}"
        if lateral_departure_frames is not None and lateral_departure_s is not None:
            text += f";lat_k={int(lateral_departure_frames)};lat_t={float(lateral_departure_s):.2f}"
        return text


def detector_dependency_status(*, do_import: bool = True) -> Dict[str, object]:
    """이 인터프리터가 검출기/ROS 를 돌릴 수 있는가 (설치는 하지 않는다).

    do_import=False 면 `importlib.util.find_spec` 만 써서 **모듈을 import 하지 않고** 존재만 본다(`--check` 용).
    실제 import 검사는 run preflight 에서만 한다.
    """
    import importlib.util
    import sys
    out: Dict[str, object] = {"python": sys.executable, "probe": "import" if do_import else "find_spec(no import)"}
    for mod in ("pupil_apriltags", "cv2", "rclpy"):
        if do_import:
            try:
                __import__(mod)
                out[mod] = True
            except Exception:                            # noqa: BLE001
                out[mod] = False
        else:
            try:
                out[mod] = importlib.util.find_spec(mod) is not None
            except Exception:                            # noqa: BLE001
                out[mod] = False
    out["detector_capable"] = bool(out["pupil_apriltags"] and out["cv2"])
    out["ros_capable"] = bool(out["rclpy"])
    return out


def describe_check() -> Dict[str, object]:
    """`--check` 용 — ROS 를 import 하지 않고 인터페이스 사실과 의존 상태만 돌려준다."""
    return {"imu_topic": IMU_TOPIC, "joint_topic": JOINT_TOPIC, "twist_topic": TWIST_TOPIC, "image_topic": IMAGE_TOPIC_DEFAULT,
            "set_param_service": SET_PARAM_SERVICE, "forward_log": FORWARD_LOG_NAME,
            "pinned_modules_imported": False, "ros_imported": False,
            "safety": "roll and pitch checked separately; IMU stale/no-sample = fail-closed abort; Marker require_fresh before drive",
            "motion_requires": "ArmedContext exact approval (anchor/bounds/delta/roll/pitch/imu/marker/frames/speed/duration/settle/count/sha)",
            "dependency": detector_dependency_status(do_import=False)}


class MarkerRewardSource:
    """Marker 기반 측정 공급자(tracker 측). 기준선·d_lateral 은 pin `marker_tracker.MarkerReferenceLineTracker` **import-only**.

    pose 는 `AdapterCoreV3` 가 소유한 `MelonMarkerSourceV3`(provider) 가 Image 콜백에서 `feed_pose/feed_missed` 로 공급한다.
    `finish_forward` 는 (rms, bias, n_used) 만 돌려주고 reward 를 만들지 않는다(collector 의 RewardSpec). 비유한/프레임 부족은
    예외 = 외생 측정 실패(대체값 없음).
    """

    FRAME_LOG_FIELDS = ("timestamp", "episode_id", "phase", "marker_detected", "d_lateral_raw")

    def __init__(self, min_frames_forward: int, max_d_lateral_m: float, *, lateral_departure_frames: int,
                 lateral_departure_s: float, detection_gap_reset_s: float):
        import dataclasses
        import hashlib as _hl
        from payload_rl import marker_tracker as _mt                      # pin 모듈: import only, no edit
        from payload_rl.marker_tracker import MarkerFrameRecord, MarkerReferenceLineTracker
        self._tracker = MarkerReferenceLineTracker()
        # Codex 14:01 R2: private `_frame_log` 읽기는 silent fallback 금지 — 속성·레코드 필드를 생성 시 명시 검증하고 pin 파일 sha 를 결합한다
        if not isinstance(getattr(self._tracker, "_frame_log", None), list):
            raise AdapterContractError("pin marker_tracker 에 `_frame_log`(list) 가 없다 — 측방 이탈 T 판정을 할 수 없어 시작하지 않는다")
        names = {f.name for f in dataclasses.fields(MarkerFrameRecord)}
        missing = [f for f in self.FRAME_LOG_FIELDS if f not in names]
        if missing:
            raise AdapterContractError(f"pin MarkerFrameRecord 에 필드 {missing} 가 없다 — 측방 이탈 판정 스키마 불일치")
        with open(_mt.__file__, "rb") as fh:
            self.pinned_tracker_sha256 = _hl.sha256(fh.read()).hexdigest()
        self.min_frames_forward = int(min_frames_forward)
        self.max_d_lateral_m = float(max_d_lateral_m)
        if int(lateral_departure_frames) < 1 or not (float(lateral_departure_s) > 0) or not (float(detection_gap_reset_s) > 0):
            raise AdapterContractError("lateral_departure_frames ≥ 1, lateral_departure_s > 0, detection_gap_reset_s > 0 이어야 한다(승인값; 임의 확정 금지)")
        self.lateral_departure_frames = int(lateral_departure_frames)
        self.lateral_departure_s = float(lateral_departure_s)
        self.detection_gap_reset_s = float(detection_gap_reset_s)        # 검출 간격이 이보다 길면 지속 run 을 끊는다(= marker_stale_s)
        self._episode = 0
        self.fed = 0
        self.last_departure_stats: Dict[str, object] = {}

    def feed_pose(self, pose_R, pose_t, stamp: float) -> None:
        self._tracker.update(pose_R, pose_t, stamp)
        self.fed += 1

    def feed_missed(self, stamp: float) -> None:
        self._tracker.note_missed_detection(stamp)

    def begin_trial(self, trial_uid: int) -> None:
        self._episode = trial_uid
        self._tracker.reset_for_new_episode(trial_uid)
        self._tracker.start_collecting("reference")

    def reference_ready(self) -> bool:
        self._tracker.stop_collecting()
        return bool(self._tracker.finalize_reference_line())

    def begin_forward(self, step_idx: int) -> None:
        self._tracker.start_collecting("forward", step_idx)

    def _departure_stats(self, tracker_consecutive: int) -> Dict[str, object]:
        """forward phase 프레임 로그(pin tracker 의 `_frame_log`, 읽기만) 에서 |d_lateral| > limit 의 최대 연속 **검출** 프레임 수·최대 지속 시간을 센다.
        미검출 프레임·비정상 검출 간격은 run 을 끊는다(Codex 14:01 R1). tracker 의 `max_consecutive_over_limit` 는 미검출을 건너뛰므로 감사 기록만."""
        log = getattr(self._tracker, "_frame_log", None)
        if not isinstance(log, list):
            raise AdapterContractError("pin marker_tracker `_frame_log` 가 사라졌다 — 측방 이탈 판정 불가(fail-closed)")
        lim = self.max_d_lateral_m
        best_n, best_dur, cur_n, cur_t0, cur_t1 = 0, 0.0, 0, None, None
        max_abs = 0.0
        n_forward = n_missed = n_gap_resets = 0
        for rec in log:
            if getattr(rec, "phase", "") != "forward" or getattr(rec, "episode_id", None) != self._episode:
                continue
            # Codex 14:01 R1: 미검출 프레임과 비정상 검출 간격은 지속 run 을 **끊는다**(이미 달성한 best 는 보존) — 관측하지 못한 시간은 이탈 지속의 근거가 아니다
            if not getattr(rec, "marker_detected", False):
                n_missed += 1
                cur_n, cur_t0, cur_t1 = 0, None, None
                continue
            d = float(getattr(rec, "d_lateral_raw", float("nan")))
            if not math.isfinite(d):
                cur_n, cur_t0, cur_t1 = 0, None, None
                continue
            if cur_t1 is not None and (rec.timestamp - cur_t1) > self.detection_gap_reset_s:
                n_gap_resets += 1
                cur_n, cur_t0, cur_t1 = 0, None, None
            n_forward += 1
            max_abs = max(max_abs, abs(d))
            if abs(d) > lim:
                cur_n += 1
                cur_t0 = rec.timestamp if cur_t0 is None else cur_t0
                cur_t1 = rec.timestamp
                best_n = max(best_n, cur_n)
                best_dur = max(best_dur, float(cur_t1 - cur_t0))
            else:
                cur_n, cur_t0, cur_t1 = 0, None, None
        # 판정은 프레임 로그 기준(미검출·gap 에서 reset) 만 쓴다. pin tracker 의 자체 카운트는 미검출을 건너뛰어 세므로 감사용으로만 기록.
        return {"max_consecutive_over_limit": int(best_n), "tracker_max_consecutive_over_limit": int(tracker_consecutive), "max_over_duration_s": float(best_dur),
                "max_abs_d_lateral_m": float(max_abs), "n_forward_detections": int(n_forward), "n_forward_missed": int(n_missed),
                "n_gap_resets": int(n_gap_resets), "detection_gap_reset_s": self.detection_gap_reset_s, "limit_m": lim,
                "duration_counts_only_consecutive_detections": True,
                "rule": f"terminal if consecutive ≥ {self.lateral_departure_frames} or duration ≥ {self.lateral_departure_s:.2f}s (detected frames only, run resets on miss/gap); judged after drive (no immediate stop)"}

    def finish_forward(self) -> Tuple[float, float, int]:
        m = self._tracker.get_forward_phase_metrics(max_d_lateral_m=self.max_d_lateral_m)
        stats = self._departure_stats(int(m.get("max_consecutive_over_limit", 0) or 0))
        self._tracker.stop_collecting()                      # phase → "between": 이후 프레임이 forward 로 기록되지 않게
        self.last_departure_stats = stats
        # 지속 이탈 판정은 프레임 부족/비유한 검사보다 **먼저** — 이탈 뒤 marker 상실이 외생 censor 로 결과를 지우지 않게(사용자 결정 09-09)
        if stats["max_consecutive_over_limit"] >= self.lateral_departure_frames or stats["max_over_duration_s"] >= self.lateral_departure_s:
            raise LateralDepartureExceeded(
                f"lateral_departure: consecutive {stats['max_consecutive_over_limit']} (K={self.lateral_departure_frames}) / "
                f"{stats['max_over_duration_s']:.2f}s (T={self.lateral_departure_s:.2f}) over {self.max_d_lateral_m:.3f} m, max |d| {stats['max_abs_d_lateral_m']:.3f}", stats)
        n_used = int(m.get("n_used", 0))
        rms, bias = float(m.get("rms", float("nan"))), float(m.get("bias", float("nan")))
        if n_used < self.min_frames_forward or not (math.isfinite(rms) and math.isfinite(bias)):
            raise RuntimeError(f"marker metrics unusable: n_used={n_used} (min {self.min_frames_forward}), rms={rms}, bias={bias} — 외생 측정 실패")
        return rms, bias, n_used

    def end_collection(self) -> None:
        """성공/실패 어느 경로에서도 수집을 명시적으로 닫는다(멱등). 시험 뒤 영상이 이전 phase 로 기록되는 것을 막는다."""
        self._tracker.stop_collecting()

    def collection_state(self) -> Tuple[bool, str]:
        return bool(getattr(self._tracker, "_collecting", False)), str(getattr(self._tracker, "_current_phase", "?"))

    def flush_frames(self, csv_path: str) -> int:
        return int(self._tracker.flush_frame_log(csv_path, append=True))


# ── 순수 core ───────────────────────────────────────────────────────────────────
class AdapterCoreV3:
    """ROS 없이 동작하는 어댑터 본체. 메시지는 duck-typed(encoding/height/width/step/data; orientation/angular_velocity)."""

    def __init__(self, *, thresholds: SafetyThresholds, marker_thresholds: MarkerSourceThresholds, detector,
                 min_marker_frames_forward: int, max_d_lateral_m: float, result_dir: str, lateral_departure_frames: int,
                 lateral_departure_s: float, clock: Callable[[], float] = time.monotonic, image_topic: str = IMAGE_TOPIC_DEFAULT,
                 marker: Optional[MarkerRewardSource] = None, provider: Optional[MelonMarkerSourceV3] = None):
        self.clock = clock
        self.monitor = SafetyMonitor(thresholds)
        self.logger_fwd = ForwardProprioLogger(os.path.join(result_dir, FORWARD_LOG_NAME) if result_dir else None)
        self.image_topic = image_topic
        # tracker 측과 provider 를 core 가 소유·연결한다. 외부에서 둘을 넘기면 연결을 검증한다.
        self.marker = marker or MarkerRewardSource(min_marker_frames_forward, max_d_lateral_m, lateral_departure_frames=lateral_departure_frames,
                                                   lateral_departure_s=lateral_departure_s, detection_gap_reset_s=float(marker_thresholds.marker_stale_s))
        if (self.marker.lateral_departure_frames, self.marker.lateral_departure_s, self.marker.detection_gap_reset_s) != \
                (int(lateral_departure_frames), float(lateral_departure_s), float(marker_thresholds.marker_stale_s)):
            raise AdapterContractError("marker 의 lateral departure 계약(K/T/gap) 이 core 인자·marker_stale_s 와 다르다")
        self.provider = provider or MelonMarkerSourceV3(self.marker, detector, marker_thresholds)
        if self.provider.reward_source is not self.marker:
            raise AdapterContractError("provider.reward_source 가 core 의 MarkerRewardSource 와 다른 객체다 — 연결이 검증되지 않았다")
        if self.provider.t != marker_thresholds:            # marker_stale_s·grace·detect_hz **전부** 일치해야 한다
            raise AdapterContractError(f"provider thresholds {self.provider.t} 가 core 의 marker thresholds {marker_thresholds} 와 다르다")
        if self.marker.min_frames_forward != int(min_marker_frames_forward):
            raise AdapterContractError("marker.min_frames_forward 가 config 값과 다르다")
        self.result_dir = result_dir
        self.active_trial: Optional[Tuple[int, int, str, int]] = None
        self.lifecycle: List[str] = []                       # 감사/테스트용 이벤트 순서
        self._forward_logging = False                        # forward 구간에서만 proprio 로깅 (기준선 창 제외)
        self.last_flush_errors: List[str] = []
        self._lock = threading.Lock()
        self._obs = np.zeros(35, dtype=np.float32)
        self._obs_stamp = 0.0
        self._joint = np.zeros(24, dtype=np.float32)
        self._offset = (0.0, 0.0, 8.0)
        self._forward_ctx: Optional[Tuple[int, int, str]] = None
        self.dropped_bad_encoding = 0
        self.image_frames = 0

    # ── 콜백 (ROS 층이 위임) ──
    def on_imu(self, msg) -> None:
        from payload_rl.common import quaternion_to_rpy_deg
        q = msg.orientation
        r, p, _ = quaternion_to_rpy_deg(q.x, q.y, q.z, q.w)
        stamp = self.clock()
        with self._lock:
            self.monitor.update(r, p, stamp)
            self._obs[0], self._obs[1] = r, p
            av = msg.angular_velocity
            self._obs[2:5] = (av.x, av.y, av.z)
            self._obs[5:29] = self._joint[:24]
            self._obs[29:32] = self._offset
            self._obs_stamp = stamp
            if self._forward_ctx is not None and self._forward_logging:
                sid, step, cond = self._forward_ctx
                self.logger_fwd.append(stamp, sid, step, cond, self._obs[:29].copy(),
                                       max_age_s=self.monitor.t.imu_stale_s, now=stamp)

    def on_joint(self, msg) -> None:
        pos, vel = list(msg.position)[:12], list(msg.velocity)[:12]
        with self._lock:
            self._joint[:len(pos)] = pos
            self._joint[12:12 + len(vel)] = vel

    def on_image(self, msg) -> str:
        """Image → gray → provider. 반환값은 provider 결과 또는 dropped_bad_encoding. 해상도 변경은 provider 가 fail-closed."""
        self.image_frames += 1
        gray = raw_image_to_gray(str(msg.encoding), int(msg.height), int(msg.width), int(msg.step), bytes(msg.data))
        if gray is None:
            self.dropped_bad_encoding += 1
            return "dropped_bad_encoding"
        return self.provider.on_gray(gray, self.clock())

    # ── RobotAdapterV3 (하드웨어 무관 부분) ──
    def now(self) -> float:
        return self.clock()

    def set_offset_local(self, offset_x: float, offset_y: float, declared_mass_kg: float) -> None:
        with self._lock:
            self._offset = (float(offset_x), float(offset_y), float(declared_mass_kg))

    def observe_raw_state(self) -> np.ndarray:
        with self._lock:
            if self.monitor.last_stamp is None:
                raise RuntimeError("IMU 표본 없음 — 관측 불가 (fail-closed)")
            return self._obs.copy()

    def observation_stamp(self) -> float:
        with self._lock:
            return self._obs_stamp

    def imu_snapshot(self) -> Tuple[float, float, float]:
        with self._lock:
            return self.monitor.snapshot(self.clock())

    # ── trial lifecycle (collector 가 순서를 소유한다) ──
    def begin_trial(self, sequence_id: int, step_idx: int, condition: str, trial_uid: int) -> None:
        """행동 적용·정착 직후, 기준선 창 직전. Marker 기준선 수집을 시작하고 context 를 묶는다. 중첩은 거부."""
        if self.active_trial is not None:
            raise AdapterContractError(f"trial {self.active_trial} 이 열린 채 새 trial 을 시작하려 했다 — abort/finish 먼저")
        # tracker 시작을 **먼저** 하고 성공한 뒤에만 context 를 연다 — 중간 예외(부분 성공·KeyboardInterrupt 포함)에서는
        # tracker 수집을 닫고(멱등) 원래 예외를 그대로 올린다. context 는 열리지 않는다.
        try:
            self.marker.begin_trial(int(trial_uid))
        except BaseException:
            self._forward_logging = False
            try:
                self.marker.end_collection()
            except Exception:                            # noqa: BLE001 — 원래 예외를 보존
                pass
            self.lifecycle.append("begin_trial_failed_closed")
            raise
        self.active_trial = (int(sequence_id), int(step_idx), str(condition), int(trial_uid))
        self._forward_ctx = (int(sequence_id), int(step_idx), str(condition))
        self._forward_logging = False
        self.lifecycle.append("begin_trial")

    def begin_forward(self) -> None:
        """기준선 확정·게이트 통과 뒤 forward 수집 시작."""
        if self.active_trial is None:
            raise AdapterContractError("열린 trial 없이 forward 를 시작하려 했다")
        self.marker.begin_forward(self.active_trial[1])
        self.monitor.reset_peaks()
        self._forward_logging = True                         # 여기부터만 forward proprio 기록
        self.lifecycle.append("begin_forward")

    def _close_and_flush(self) -> List[str]:
        """수집 종료 + 증거 flush. 오류는 모아서 돌려준다(호출자가 회계 결정)."""
        errors: List[str] = []
        self._forward_logging = False
        try:
            self.marker.end_collection()
        except Exception as exc:                        # noqa: BLE001
            errors.append(f"end_collection:{exc}")
        try:
            self.logger_fwd.flush()
        except Exception as exc:                        # noqa: BLE001
            errors.append(f"forward_proprio_flush:{exc}")
        if self.result_dir:
            try:
                self.marker.flush_frames(os.path.join(self.result_dir, "marker_frames_v3.csv"))   # raw frame 감사 자료 (버전 경로)
            except Exception as exc:                    # noqa: BLE001
                errors.append(f"marker_frames_flush:{exc}")
        self.last_flush_errors = errors
        return errors

    def abort_trial(self, reason: str = "") -> List[str]:
        """멱등. 어떤 실패 경로에서도 context 를 남기지 않는다. flush 오류는 **원래 실패 원인을 덮지 않고** 반환·기록만 한다."""
        collecting = False
        try:
            collecting = bool(self.marker.collection_state()[0])
        except Exception:                                # noqa: BLE001
            collecting = True                            # 상태를 알 수 없으면 닫는 쪽으로
        if self.active_trial is None and self._forward_ctx is None and not self._forward_logging and not collecting:
            return []
        self._forward_ctx = None
        self.active_trial = None
        errors = self._close_and_flush()
        self.lifecycle.append(f"abort_trial:{reason}" if reason else "abort_trial")
        if errors:
            self.lifecycle.append("flush_failed_during_abort")
        return errors

    def finish_trial(self) -> None:
        """측정 성공 뒤 정리(멱등). **기록 실패는 성공으로 저장하지 않는다** — EvidenceFlushError(외생) 로 올린다."""
        if self.active_trial is None and self._forward_ctx is None and not self._forward_logging:
            return
        self._forward_ctx = None
        self.active_trial = None
        errors = self._close_and_flush()
        self.lifecycle.append("finish_trial")
        if errors:
            self.lifecycle.append("flush_failed_during_finish")
            raise EvidenceFlushError("evidence_flush_failed: " + "; ".join(errors))

    # 하위 호환 별칭 (구 이름) — 새 코드는 begin_trial/abort_trial/finish_trial 만 쓴다
    def set_forward_context(self, sequence_id: int, step_idx: int, condition: str, trial_uid: int) -> None:
        self.begin_trial(sequence_id, step_idx, condition, trial_uid)

    def clear_forward_context(self) -> None:
        self.abort_trial("clear")

    def pre_drive_gate(self) -> None:
        """이동 직전 게이트: Marker freshness(no-sample/stale/lost) + IMU. 위반은 예외(외생 측정 실패 또는 안전 abort)."""
        now = self.clock()
        self.provider.require_fresh(now)                      # MarkerSourceError → collector 가 측정 실패로 회계
        reason = self.monitor.check(now)
        if reason is not None:
            raise classify_monitor_reason(reason)             # 센서 결손 = 외생 / 자세 = 안전 (forward 루프와 동일 분류)
        self.lifecycle.append("pre_drive_gate_ok")

    def measure_reward(self) -> Tuple[float, float, int]:
        return self.marker.finish_forward()

    @property
    def last_departure_stats(self) -> Dict[str, object]:
        return dict(self.marker.last_departure_stats)

    def manifest(self) -> Dict[str, object]:
        return {"image_topic": self.image_topic, "imu_topic": IMU_TOPIC, "joint_topic": JOINT_TOPIC,
                "marker_source": self.provider.manifest(), "min_marker_frames_forward": self.marker.min_frames_forward,
                "max_d_lateral_m": self.marker.max_d_lateral_m,
                "lateral_departure": {"consecutive_frames": self.marker.lateral_departure_frames, "min_duration_s": self.marker.lateral_departure_s,
                                      "detection_gap_reset_s": self.marker.detection_gap_reset_s, "immediate_stop": False,
                                      "classification": "action_induced_terminal(lateral_departure), judged after drive; precedes marker-lost censor",
                                      "pinned_tracker_sha256": self.marker.pinned_tracker_sha256},
                "clock": "single monotonic clock shared by IMU/Image/gates",
                "safety_thresholds": {"hard_abort_roll_deg": self.monitor.t.hard_abort_roll_deg,
                                      "hard_abort_pitch_deg": self.monitor.t.hard_abort_pitch_deg,
                                      "imu_stale_s": self.monitor.t.imu_stale_s}}


# ── ROS 층 ──────────────────────────────────────────────────────────────────────
def create_ros_adapter(*, core: AdapterCoreV3, armed: ArmedContext, forward_speed_mps: float, forward_duration_s: float,
                       settle_s: float, node_name: str = "melon_v3_adapter"):
    """실제 ROS 어댑터 팩토리. arm 검사·의존 검사 뒤에만 rclpy 를 import 한다. 테스트는 이 함수를 부르지 않는다."""
    if not armed.armed:
        raise NotArmed("정확한 숫자 승인 없이 ROS 어댑터를 만들 수 없다")
    dep = detector_dependency_status()
    if not dep["detector_capable"] or not dep["ros_capable"]:
        raise AdapterContractError(f"이 인터프리터는 검출기/ROS 를 돌릴 수 없다: {dep} — torch_env 로 실행해야 한다 (설치 금지)")
    if not (0 < forward_speed_mps <= 0.3 and 0 < forward_duration_s <= 60 and 0 <= settle_s <= 10):
        raise ValueError("forward_speed/duration/settle 이 허용 범위 밖이다")
    import rclpy
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import Image, Imu, JointState
    from std_msgs.msg import UInt32
    try:
        from ghost_manager_interfaces.srv import SetParam as SetParamSrv
    except Exception:                                        # noqa: BLE001
        SetParamSrv = None

    class RosRobotAdapterV3(Node):
        def __init__(self):
            super().__init__(node_name)
            self.core = core
            self._cbg = ReentrantCallbackGroup()
            self._img_cbg = MutuallyExclusiveCallbackGroup()      # 검출 직렬화 (pinned 와 같은 원칙)
            self.create_subscription(Imu, IMU_TOPIC, core.on_imu, 50, callback_group=self._cbg)
            self.create_subscription(JointState, JOINT_TOPIC, core.on_joint, 25, callback_group=self._cbg)
            self.create_subscription(Image, core.image_topic, core.on_image, 5, callback_group=self._img_cbg)
            self._cli = self.create_client(SetParamSrv, SET_PARAM_SERVICE, callback_group=self._cbg) if SetParamSrv else None
            self.pub_control = self.create_publisher(UInt32, "/command/setControlMode", 10)
            self.pub_action = self.create_publisher(UInt32, "/command/setAction", 10)
            self.pub_twist = self.create_publisher(Twist, TWIST_TOPIC, 10)

        def now(self): return self.core.now()
        def observe_raw_state(self): return self.core.observe_raw_state()
        def observation_stamp(self): return self.core.observation_stamp()
        def imu_snapshot(self): return self.core.imu_snapshot()
        def measure_reward(self): return self.core.measure_reward()
        @property
        def last_departure_stats(self): return self.core.last_departure_stats
        def manifest(self): return self.core.manifest()
        def begin_trial(self, *a): return self.core.begin_trial(*a)
        def abort_trial(self, reason=""): return self.core.abort_trial(reason)
        def finish_trial(self): return self.core.finish_trial()

        def set_offset(self, offset_x, offset_y, declared_mass_kg) -> None:
            if self._cli is None or not self._cli.wait_for_service(timeout_sec=3.0):
                raise RuntimeError("/set_param 서비스 없음 — fail-closed")
            for name, val in (("PC_PEXTB_X", offset_x), ("PC_PEXTB_Y", offset_y), ("PAYLOAD_MASS", declared_mass_kg)):
                req = SetParamSrv.Request(); req.param.name = name; req.param.val = [float(val)]
                fut = self._cli.call_async(req)
                deadline = time.time() + 3.0
                while not fut.done() and time.time() < deadline:
                    time.sleep(0.005)
                if not fut.done():
                    raise RuntimeError(f"/set_param {name} timeout")
                res = fut.result()
                if res is not None and hasattr(res, "result") and not res.result:
                    raise RuntimeError(f"/set_param {name} rejected")
            self.core.set_offset_local(offset_x, offset_y, declared_mass_kg)

        def wait_settled(self) -> None:
            time.sleep(settle_s)

        def drive_forward(self) -> None:
            """기준선 창 → reference_ready → pre_drive_gate → forward. 실패는 예외로 올리고 정리는 collector 의 abort_trial 이 한다
            (이 함수 안의 finally 는 Twist(0) 만 보장). begin_trial 이 먼저 호출돼 있어야 한다."""
            if not armed.armed:
                raise NotArmed("arm 해제 상태에서 이동 요청")
            if self.core.active_trial is None:
                raise AdapterContractError("begin_trial 없이 drive_forward 호출")
            time.sleep(settle_s)                              # 기준선 창 (Image 콜백이 provider 로 pose 를 넣는다)
            if not self.core.marker.reference_ready():
                raise RuntimeError("marker 기준선 확정 실패 — 외생 측정 실패")
            try:
                self.core.pre_drive_gate()                    # Marker require_fresh + IMU
            except MarkerSourceError as exc:
                raise RuntimeError(f"marker gate: {exc}") from exc
            self.core.begin_forward()
            moving = False
            try:
                self.pub_control.publish(UInt32(data=140)); self.pub_action.publish(UInt32(data=1))
                time.sleep(0.5)
                self.pub_action.publish(UInt32(data=2))
                moving = True
                t_end = time.time() + forward_duration_s
                tw = Twist(); tw.linear.x = float(forward_speed_mps)
                while time.time() < t_end:
                    reason = self.core.monitor.check(self.core.clock())
                    if reason is not None:
                        raise classify_monitor_reason(reason)   # pre-drive 게이트와 동일 분류
                    ok, why = self.core.provider.freshness(self.core.clock())
                    if not ok:
                        raise RuntimeError(f"marker lost during forward: {why}")     # 외생 측정 실패 (동결 계약)
                    self.pub_twist.publish(tw)
                    time.sleep(0.05)
            finally:
                if moving:
                    self.pub_twist.publish(Twist())          # V60 규약: Twist(0) 1회

        def prompt_load_input(self, request) -> str:
            """운영 터미널 = 이 collector 터미널. 요청 블록(지금 바구니·넣을 라벨·질량·step) 을 표시하고 입력 문자열을 그대로 돌려준다.
            판정(두 자리 일치·빈 입력·EOF) 은 collector 가 한다. EOF 는 "" 로 돌려 ACK 가 되지 않게 한다."""
            for ln in request.display_lines:
                print(ln, flush=True)
            try:
                return input("입력> ")
            except EOFError:
                return ""

        def confirm(self, message: str) -> bool:
            return input(f"{message} [y/N]: ").strip().lower() == "y"

    rclpy.init()
    return RosRobotAdapterV3()
