#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 전용 Marker 공급 경로 — AprilTag 검출 → `MarkerRewardSource.feed_pose/feed_missed`.

계약 §5·Codex 15:48 조건부 수용. **pin 9 모듈을 import 하지 않는다.** pinned 노드(`sac_calibrator.py`)의 검출 설정을
아래 상수로 **재선언**하고 manifest 에 기록한다(같은 라이브러리 `pupil_apriltags`, 같은 인자, 같은 gray 변환, 같은
하드코딩 ZED2i intrinsics). 시각화 토픽 `/payload_rl/marker_pose`(visualization_msgs/Marker) 는 권위 입력으로 쓰지 않는다.

순수 부분(gray 변환, 소스 상태기, 회계)은 detector 를 주입해 하드웨어 없이 테스트한다. `PupilDetector` 만 pupil_apriltags 를
지연 import 한다(torch_env 에만 설치돼 있다 — pinned 노드와 같은 인터프리터).

회계: no-sample / stale / duplicate stamp / 기준선 미확정(wrong-frame) / 연속 미검출 grace 초과 는 전부 **외생 측정 실패**
(step 미소비) 로 이어지며, 어떤 경우에도 reward 를 다른 양으로 대체하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import threading
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

# ── pinned 노드와 동일한 검출 설정 (재선언; 값 출처 sac_calibrator.py:848-880, 128-137) ──────────
DETECTOR_CONFIG: Dict[str, object] = {
    "library": "pupil_apriltags", "family": "tag36h11", "nthreads": 1,          # nthreads>1 + estimate_tag_pose = heap 손상(08-03)
    "quad_decimate": 1.0, "quad_sigma": {"night": 0.8, "day": 0.8},
    "decode_sharpening": {"night": 0.5, "day": 0.5}, "refine_edges": True,
    "estimate_tag_pose": True, "tag_size_m": 0.50,
    "image_topic": "/zed/zed_node/rgb/image_rect_color", "image_encoding_expected": "bgra8",
    "detect_hz_max": 10.0, "grace_lost_frames": 5,
    "intrinsics_source": "hardcoded ZED2i profile (no CameraInfo subscription) — same as pinned node",
}
ZED2I_PROFILES = {(1920, 1080): {"fx": 1133.28, "fy": 1133.28, "cx": 960.02, "cy": 541.67},
                  (1280, 720): {"fx": 551.14, "fy": 551.14, "cx": 638.00, "cy": 359.73}}
VIZ_TOPIC_NOT_AUTHORITATIVE = "/payload_rl/marker_pose"


class MarkerSourceError(RuntimeError):
    """Marker 공급 계약 위반 — 측정 실패(외생)로 이어진다."""


class LateralDepartureExceeded(RuntimeError):
    """forward 중 측방 이탈(|d_lateral| > max_d_lateral_m) 이 **지속**(연속 K 프레임 또는 T 초) — 행동 원인 performance terminal(−50).

    사용자 결정 2026-09-09 (권고대로): 자세 전도(SafetyLimitExceeded) 와 의미를 분리하되 회계는 같은 action-induced terminal.
    판정은 주행 종료 후(즉시 정지 아님). 이탈 관측 뒤 marker 상실이 겹치면 이탈 terminal 이 외생 censor 보다 우선한다.
    """

    def __init__(self, msg: str, stats: Optional[Dict[str, object]] = None):
        super().__init__(msg)
        self.stats: Dict[str, object] = dict(stats or {})


def resolve_camera_params(w: int, h: int) -> List[float]:
    prof = ZED2I_PROFILES.get((w, h))
    if prof:
        return [prof["fx"], prof["fy"], prof["cx"], prof["cy"]]
    sx, sy = w / 1920, h / 1080
    base = ZED2I_PROFILES[(1920, 1080)]
    return [base["fx"] * sx, base["fy"] * sy, w / 2.0, h / 2.0]


def raw_image_to_gray(encoding: str, height: int, width: int, step: int, data: bytes) -> Optional[np.ndarray]:
    """sensor_msgs/Image raw → gray. pinned `_raw_image_to_gray` 와 같은 규칙(bgra8/rgba8/bgr8/rgb8/mono8)."""
    import cv2
    enc = (encoding or "").lower()
    ch = {"bgra8": 4, "rgba8": 4, "bgr8": 3, "rgb8": 3, "mono8": 1, "8uc1": 1}.get(enc)
    if ch is None:
        return None
    buf = np.frombuffer(data, dtype=np.uint8)
    st = step if step else width * ch
    img = buf.reshape(height, st)[:, :width * ch].reshape(height, width, ch)
    if ch == 1:
        return img.reshape(height, width)
    code = {"bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY, "bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY}[enc]
    return cv2.cvtColor(img, code)


@dataclass(frozen=True)
class Detection:
    tag_id: int
    pose_R: np.ndarray            # (3,3)
    pose_t: np.ndarray            # (3,1) or (3,)
    decision_margin: float
    pose_err: float


class DetectorProtocol(Protocol):
    def detect(self, gray: np.ndarray, camera_params: Sequence[float], tag_size: float) -> List[Detection]: ...


class PupilDetector:
    """pupil_apriltags 래퍼 — pinned 와 같은 인자. 지연 import."""

    def __init__(self, profile: str = "night"):
        from pupil_apriltags import Detector          # torch_env 에만 있음
        self.profile = profile
        self._det = Detector(families=str(DETECTOR_CONFIG["family"]), nthreads=int(DETECTOR_CONFIG["nthreads"]),
                             quad_decimate=float(DETECTOR_CONFIG["quad_decimate"]),
                             quad_sigma=float(DETECTOR_CONFIG["quad_sigma"][profile]),
                             decode_sharpening=float(DETECTOR_CONFIG["decode_sharpening"][profile]),
                             refine_edges=bool(DETECTOR_CONFIG["refine_edges"]))

    def detect(self, gray, camera_params, tag_size):
        res = self._det.detect(gray, estimate_tag_pose=True, camera_params=list(camera_params), tag_size=float(tag_size))
        return [Detection(int(r.tag_id), np.asarray(r.pose_R, float), np.asarray(r.pose_t, float).reshape(-1),
                          float(getattr(r, "decision_margin", float("nan"))), float(getattr(r, "pose_err", float("nan")))) for r in res]


@dataclass
class MarkerSourceThresholds:
    marker_stale_s: float                 # 승인값 (TBD → 없으면 소스 생성 거부)
    grace_lost_frames: int = int(DETECTOR_CONFIG["grace_lost_frames"])
    detect_hz_max: float = float(DETECTOR_CONFIG["detect_hz_max"])

    def __post_init__(self):
        if self.marker_stale_s is None or not math.isfinite(float(self.marker_stale_s)) or float(self.marker_stale_s) <= 0:
            raise MarkerSourceError("marker_stale_s 는 승인된 양수여야 한다 (실측 검출 간격 분포로 정한다; 임의 확정 금지)")


class MelonMarkerSourceV3:
    """이미지 → 검출 → reward source 공급. 상태기: stamp 단조·throttle·lock·grace·stale."""

    def __init__(self, reward_source, detector: DetectorProtocol, thresholds: MarkerSourceThresholds, *,
                 tag_size_m: float = float(DETECTOR_CONFIG["tag_size_m"])):
        self.reward_source = reward_source
        self.detector = detector
        self.t = thresholds
        self.tag_size = float(tag_size_m)
        self._lock = threading.Lock()
        self._last_stamp: Optional[float] = None
        self._last_detect_t: float = -1e18
        self._last_detection_stamp: Optional[float] = None
        self.consec_lost = 0
        self.records: List[Dict[str, object]] = []          # parity/audit 용 (tag_id, pose, margin, stamp)
        self.dropped_busy = self.dropped_throttle = self.dropped_duplicate = 0
        self._camera_params: Optional[List[float]] = None
        self._shape: Optional[Tuple[int, int]] = None

    def manifest(self) -> Dict[str, object]:
        return {"detector": dict(DETECTOR_CONFIG), "intrinsics": {f"{w}x{h}": v for (w, h), v in ZED2I_PROFILES.items()},
                "thresholds": {"marker_stale_s": self.t.marker_stale_s, "grace_lost_frames": self.t.grace_lost_frames,
                               "detect_hz_max": self.t.detect_hz_max}, "tag_size_m": self.tag_size,
                "viz_topic_not_authoritative": VIZ_TOPIC_NOT_AUTHORITATIVE, "pinned_modules_imported": False}

    # ── 프레임 입력 ─────────────────────────────────────────────────────────
    def on_gray(self, gray: np.ndarray, stamp: float, *, now: Optional[float] = None) -> str:
        """한 프레임 처리. 반환: detected | missed | dropped_duplicate | dropped_throttle | dropped_busy."""
        now = stamp if now is None else now
        if self._last_stamp is not None and stamp <= self._last_stamp:
            self.dropped_duplicate += 1
            return "dropped_duplicate"
        if self.t.detect_hz_max > 0 and (now - self._last_detect_t) < 1.0 / self.t.detect_hz_max:
            self.dropped_throttle += 1
            return "dropped_throttle"
        if not self._lock.acquire(blocking=False):          # 동시 진입 금지 — 두 번째 프레임은 버린다
            self.dropped_busy += 1
            return "dropped_busy"
        try:
            self._last_stamp = float(stamp)
            self._last_detect_t = now
            h, w = gray.shape[:2]
            if self._shape is None:
                self._shape = (h, w)
                self._camera_params = resolve_camera_params(w, h)
            elif (h, w) != self._shape:
                # 해상도가 바뀌면 캐시된 intrinsics 가 틀린다 — 조용히 재사용하지 않고 fail-closed
                raise MarkerSourceError(f"resolution_changed:{self._shape}->{(h, w)} — intrinsics 재확인 없이 계속하지 않는다")
            dets = self.detector.detect(gray, self._camera_params, self.tag_size)
            if dets:
                d = dets[0]
                self.reward_source.feed_pose(d.pose_R, d.pose_t, stamp)
                self._last_detection_stamp = float(stamp)
                self.consec_lost = 0
                self.records.append({"stamp": float(stamp), "tag_id": d.tag_id, "pose_t": [float(v) for v in np.asarray(d.pose_t).reshape(-1)],
                                     "pose_R": [[float(v) for v in row] for row in np.asarray(d.pose_R)],
                                     "decision_margin": d.decision_margin, "pose_err": d.pose_err})
                return "detected"
            self.consec_lost += 1
            self.reward_source.feed_missed(stamp)
            return "missed"
        finally:
            self._lock.release()

    # ── 게이트 ──────────────────────────────────────────────────────────────
    def freshness(self, now: float) -> Tuple[bool, str]:
        if self._last_detection_stamp is None:
            return False, "marker_no_sample"
        # 연속 미검출(grace 초과)을 stale 보다 먼저 판정한다 — 더 구체적인 원인을 원장에 남기기 위해
        if self.consec_lost > self.t.grace_lost_frames:
            return False, f"marker_lost:consecutive_missed={self.consec_lost}>{self.t.grace_lost_frames}"
        age = now - self._last_detection_stamp
        if age > self.t.marker_stale_s:
            return False, f"marker_stale:{age:.2f}s>{self.t.marker_stale_s}s"
        return True, "ok"

    def require_fresh(self, now: float) -> None:
        ok, why = self.freshness(now)
        if not ok:
            raise MarkerSourceError(why)


def compare_detections(a: Sequence[Dict[str, object]], b: Sequence[Dict[str, object]], *, atol_t: float = 1e-6,
                       atol_R: float = 1e-6) -> Dict[str, object]:
    """parity 보고 — exact equality 와 tolerance 결과를 **둘 다** 낸다(비트 동일을 성공조건으로 고정하지 않음)."""
    n = min(len(a), len(b))
    exact = tol = 0
    worst_t = worst_R = 0.0
    id_mismatch = 0
    for x, y in zip(a[:n], b[:n]):
        if x["tag_id"] != y["tag_id"]:
            id_mismatch += 1
            continue
        dt = float(np.max(np.abs(np.asarray(x["pose_t"]) - np.asarray(y["pose_t"]))))
        dR = float(np.max(np.abs(np.asarray(x["pose_R"]) - np.asarray(y["pose_R"]))))
        worst_t, worst_R = max(worst_t, dt), max(worst_R, dR)
        exact += int(dt == 0.0 and dR == 0.0)
        tol += int(dt <= atol_t and dR <= atol_R)
    return {"n_compared": n, "n_a": len(a), "n_b": len(b), "tag_id_mismatch": id_mismatch, "exact_equal": exact,
            "within_tolerance": tol, "worst_abs_diff_t_m": worst_t, "worst_abs_diff_R": worst_R,
            "atol_t": atol_t, "atol_R": atol_R}
