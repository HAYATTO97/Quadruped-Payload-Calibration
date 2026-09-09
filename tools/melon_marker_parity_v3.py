#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 Marker 공급 경로 parity 도구 — 같은 이미지에 대해 v3 `MelonMarkerSourceV3`(PupilDetector) 의 검출을 pinned 노드
(`sac_calibrator.py`) 의 `marker_frames_*.csv` 와 대조한다. amendment 2026-09-08 §9 "이미지 기반 Marker parity"(코드 pending) 의 도구.

  # 1) 이미지 bag(또는 npz) 을 v3 경로로 재생 → 검출 기록
  PAYLOAD_RL_RUN_PY(torch_env) tools/melon_marker_parity_v3.py replay --bag IMG_BAG_DIR [--topic /zed/zed_node/rgb/image_rect_color] \\
        --marker-stale-s 0.5 --out RUN/parity/v3_records.json [--profile night]
  # 2) pinned 노드가 같은 bag 을 live 로 받아 남긴 marker_frames CSV 와 대조 (아무 env, numpy 만)
  python tools/melon_marker_parity_v3.py compare --v3 RUN/parity/v3_records.json --reference <marker_frames_*.csv | other_v3_records.json> \\
        --out RUN/parity/report.json [--atol-t 1e-6 --atol-r 1e-6]

왜 pose 로 맞추나: pinned 노드는 프레임 시각을 header stamp 가 아니라 **wall clock**(`time.time()`) 으로 기록하고 wall clock 으로
10 Hz throttle 한다. 그래서 stamp 로는 같은 프레임을 찾을 수 없다. 대신 같은 이미지·같은 검출기·같은 인자면 pose_t 가
**비트 동일**하다는 사실(2026-08-03 재현: nthreads 와 무관하게 코너·pose 차이 0) 을 이용해, 기준 검출마다 v3 기록에서
pose_t 가 가장 가까운 것을 **단조 증가 순서로** 찾는다. v3 재생은 throttle 을 끄고 모든 프레임을 검출하므로(pinned 은 부분집합)
기준 검출 전부가 v3 기록 안에 있어야 한다. 보고는 exact 와 tolerance 결과를 **둘 다** 낸다 — 성공 문턱은 코드가 정하지 않는다
(사용자·Codex 가 report 를 보고 `MELON_V3_RUNTIME_REVIEWED` 판단에 쓴다).

경계: pin 9 모듈을 import 하지 않는다(CSV 파일만 읽는다). 패키지 설치 없음. 결과 파일은 덮어쓰지 않는다.
exit: 0 완료, 3 인자/입력 오류, 5 의존 누락(rosbag2/pupil_apriltags/cv2 — 설치 금지).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import math
import os
import sys
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_marker_source_v3 import (DETECTOR_CONFIG, MarkerSourceThresholds, MelonMarkerSourceV3,  # noqa: E402
                                               compare_detections, raw_image_to_gray)

PARITY_SCHEMA = "payload_rl.melon_marker_parity.v3"


class ParityError(RuntimeError):
    pass


# ── 프레임 소스 ──────────────────────────────────────────────────────────────
def iter_frames_npz(path: str) -> Iterator[Tuple[np.ndarray, float]]:
    """npz: gray (N,H,W) uint8, stamps (N,) float — 하드웨어 없는 재생/테스트용."""
    z = np.load(path)
    if "gray" not in z or "stamps" not in z:
        raise ParityError("npz 에 gray/stamps 가 필요하다")
    gray, stamps = z["gray"], z["stamps"]
    if gray.ndim != 3 or len(stamps) != len(gray):
        raise ParityError(f"npz 형상 불일치 gray{gray.shape} stamps{stamps.shape}")
    for g, st in zip(gray, stamps):
        yield np.ascontiguousarray(g, dtype=np.uint8), float(st)


def iter_frames_bag(bag_dir: str, topic: str) -> Iterator[Tuple[np.ndarray, float]]:
    """rosbag2 (sqlite3/mcap) 의 sensor_msgs/Image → gray, header stamp. rosbag2_py 가 없으면 ImportError (호출자가 rc 5)."""
    import rosbag2_py                                   # torch_env + ROS 환경에서만
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id=""),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if topic not in types:
        raise ParityError(f"bag 에 topic {topic} 이 없다. 있는 topic: {sorted(types)}")
    msg_type = get_message(types[topic])
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    while reader.has_next():
        name, data, _t = reader.read_next()
        if name != topic:
            continue
        msg = deserialize_message(data, msg_type)
        gray = raw_image_to_gray(str(msg.encoding), int(msg.height), int(msg.width), int(msg.step), bytes(msg.data))
        if gray is None:
            continue
        stamp = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        yield gray, stamp


# ── 재생 ─────────────────────────────────────────────────────────────────────
class _RecordingSink:
    """reward source 대역 — feed_pose/feed_missed 호출만 센다(reward 계산 없음)."""

    def __init__(self):
        self.n_pose = 0
        self.n_missed = 0

    def feed_pose(self, R, t, stamp):
        self.n_pose += 1

    def feed_missed(self, stamp):
        self.n_missed += 1


def replay_frames(frames: Iterable[Tuple[np.ndarray, float]], detector, *, marker_stale_s: float,
                  throttle: bool = False) -> Dict[str, object]:
    """프레임을 v3 소스 상태기(on_gray) 로 통과시켜 검출 기록·회계를 돌려준다. throttle=False 가 parity 기본(모든 프레임 검출)."""
    thr = MarkerSourceThresholds(marker_stale_s=float(marker_stale_s),
                                 detect_hz_max=(float(DETECTOR_CONFIG["detect_hz_max"]) if throttle else 0.0))
    sink = _RecordingSink()
    src = MelonMarkerSourceV3(sink, detector, thr)
    outcomes: Dict[str, int] = {}
    n = 0
    for gray, stamp in frames:
        n += 1
        out = src.on_gray(gray, stamp, now=stamp)         # 재생은 메시지 시각을 clock 으로 쓴다(wall clock 아님)
        outcomes[out] = outcomes.get(out, 0) + 1
    return {"schema": PARITY_SCHEMA, "kind": "v3_records", "n_frames": n, "outcomes": outcomes,
            "n_feed_pose": sink.n_pose, "n_feed_missed": sink.n_missed, "throttle": bool(throttle),
            "source_manifest": src.manifest(), "records": list(src.records)}


# ── 기준(pinned) 읽기 ─────────────────────────────────────────────────────────
def read_pinned_frames_csv(path: str) -> List[Dict[str, object]]:
    """pinned `marker_frames_*.csv` → 검출 프레임만. tag_id 는 기록되지 않으므로 None. rvec(회전벡터) 를 가진다."""
    out: List[Dict[str, object]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        need = {"timestamp", "marker_detected", "tvec_x", "tvec_y", "tvec_z", "rvec_x", "rvec_y", "rvec_z"}
        if not need.issubset(set(rd.fieldnames or [])):
            raise ParityError(f"pinned marker_frames CSV 열이 아니다: {rd.fieldnames}")
        for row in rd:
            if str(row.get("marker_detected", "0")).strip() not in ("1", "True", "true"):
                continue
            try:
                t = [float(row["tvec_x"]), float(row["tvec_y"]), float(row["tvec_z"])]
                r = [float(row["rvec_x"]), float(row["rvec_y"]), float(row["rvec_z"])]
            except (TypeError, ValueError):
                continue
            out.append({"stamp": float(row["timestamp"]), "tag_id": None, "pose_t": t, "rvec": r,
                        "episode_id": row.get("episode_id"), "phase": row.get("phase")})
    return out


def rotation_matrix_to_rvec(R: np.ndarray) -> np.ndarray:
    """Rodrigues (cv2 가 있으면 cv2 — pinned 과 같은 구현; 없으면 numpy log-map). 어느 쪽을 썼는지 report 에 남긴다."""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    try:
        import cv2
        rv, _ = cv2.Rodrigues(R)
        return rv.reshape(-1)
    except Exception:                                    # noqa: BLE001
        cos = (np.trace(R) - 1.0) / 2.0
        cos = min(1.0, max(-1.0, cos))
        theta = math.acos(cos)
        if theta < 1e-12:
            return np.zeros(3)
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * math.sin(theta))
        return w * theta


def _rvec_impl() -> str:
    try:
        import cv2  # noqa: F401
        return "cv2.Rodrigues"
    except Exception:                                    # noqa: BLE001
        return "numpy log-map (cv2 없음 — pinned 과 구현이 다르므로 rvec exact 비교는 의미 없음)"


# ── 대조 ─────────────────────────────────────────────────────────────────────
def match_by_pose(reference: Sequence[Mapping[str, object]], v3: Sequence[Mapping[str, object]], *, atol_t: float,
                  atol_r: float, search_window: int = 0) -> Dict[str, object]:
    """기준 검출마다 v3 기록에서 pose_t 가 가장 가까운 것을 **단조 증가 순서로** 찾는다(같은 이미지 → 같은 pose).

    search_window=0 이면 이전 매칭 이후 전체를 본다. 매칭이 tolerance 밖이면 unmatched 로 세고 커서를 옮기지 않는다.
    """
    v3_t = np.array([r["pose_t"] for r in v3], dtype=np.float64).reshape(-1, 3) if v3 else np.zeros((0, 3))
    v3_rvec = [rotation_matrix_to_rvec(np.asarray(r["pose_R"])) if "pose_R" in r else np.asarray(r.get("rvec", [np.nan] * 3)) for r in v3]
    cursor = 0
    exact_t = within_t = within_r = matched = unmatched = 0
    worst_t = worst_r = 0.0
    non_monotonic = 0
    pairs: List[Dict[str, object]] = []
    for i, ref in enumerate(reference):
        if len(v3_t) == 0:
            unmatched += 1
            continue
        rt = np.asarray(ref["pose_t"], dtype=np.float64).reshape(3)
        lo = cursor
        hi = len(v3_t) if search_window <= 0 else min(len(v3_t), cursor + search_window)
        cand = v3_t[lo:hi] if hi > lo else v3_t[:0]
        if len(cand) == 0:                                # 커서가 끝에 닿았다 — 전체에서 다시 찾되 비단조로 표시
            cand, lo = v3_t, 0
        d = np.max(np.abs(cand - rt), axis=1)
        j = int(np.argmin(d)) + lo
        dt = float(d[j - lo])
        if dt > atol_t:
            # 전체 범위에서 한 번 더 — 순서가 어긋났는지, 아예 없는지 구분
            d_all = np.max(np.abs(v3_t - rt), axis=1)
            j_all = int(np.argmin(d_all)); dt_all = float(d_all[j_all])
            if dt_all <= atol_t:
                non_monotonic += 1
                j, dt = j_all, dt_all
            else:
                unmatched += 1
                pairs.append({"ref_index": i, "v3_index": None, "abs_diff_t_m": dt_all})
                continue
        matched += 1
        exact_t += int(dt == 0.0)
        within_t += 1
        worst_t = max(worst_t, dt)
        rr = np.asarray(ref.get("rvec", [np.nan] * 3), dtype=np.float64)
        dr = float(np.max(np.abs(np.asarray(v3_rvec[j]) - rr))) if np.all(np.isfinite(rr)) else float("nan")
        if math.isfinite(dr):
            worst_r = max(worst_r, dr)
            within_r += int(dr <= atol_r)
        pairs.append({"ref_index": i, "v3_index": j, "abs_diff_t_m": dt, "abs_diff_rvec": dr})
        cursor = max(cursor, j + 1)
    return {"n_reference": len(reference), "n_v3": len(v3), "matched": matched, "unmatched_reference": unmatched,
            "exact_equal_t": exact_t, "within_tol_t": within_t, "within_tol_rvec": within_r, "non_monotonic_matches": non_monotonic,
            "worst_abs_diff_t_m": worst_t, "worst_abs_diff_rvec": worst_r, "atol_t": atol_t, "atol_r": atol_r,
            "rvec_impl": _rvec_impl(), "pairs": pairs}


def compare_records(v3_doc: Mapping[str, object], reference: Mapping[str, object] | Sequence[Mapping[str, object]], *,
                    reference_kind: str, atol_t: float, atol_r: float) -> Dict[str, object]:
    v3_recs = list(v3_doc.get("records") or [])
    if reference_kind == "pinned_csv":
        by_pose = match_by_pose(list(reference), v3_recs, atol_t=atol_t, atol_r=atol_r)      # type: ignore[arg-type]
        return {"schema": PARITY_SCHEMA, "kind": "parity_report", "reference_kind": reference_kind, "match_method": "pose_t nearest, monotonic",
                "v3_outcomes": v3_doc.get("outcomes"), "v3_throttle": v3_doc.get("throttle"), "by_pose": by_pose,
                "note": ("pinned CSV 는 wall clock 시각·tag_id 없음 → stamp/tag 대조 불가. exact 와 tolerance 를 둘 다 보고하며 "
                         "성공 문턱은 코드가 정하지 않는다(사용자·Codex 판단)."),
                "acceptance": "user_decision_pending"}
    ref_recs = list(reference.get("records") or [])                                             # type: ignore[union-attr]
    idx = compare_detections(ref_recs, v3_recs, atol_t=atol_t, atol_R=atol_r)
    by_pose = match_by_pose(ref_recs, v3_recs, atol_t=atol_t, atol_r=atol_r)
    stamps_equal = [float(a["stamp"]) for a in ref_recs] == [float(b["stamp"]) for b in v3_recs]
    return {"schema": PARITY_SCHEMA, "kind": "parity_report", "reference_kind": reference_kind, "match_method": "index (compare_detections) + pose",
            "stamps_identical": stamps_equal, "by_index": idx, "by_pose": by_pose,
            "v3_outcomes": v3_doc.get("outcomes"), "reference_outcomes": reference.get("outcomes"),                # type: ignore[union-attr]
            "acceptance": "user_decision_pending"}


# ── CLI ──────────────────────────────────────────────────────────────────────
def _write_json_no_overwrite(path: str, doc: Mapping[str, object]) -> None:
    if os.path.exists(path):
        raise ParityError(f"{path} 가 이미 있다 — 덮어쓰지 않는다")
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, path)


def _now_kst() -> str:
    return _dt.datetime.now(_dt.timezone(_dt.timedelta(hours=9))).isoformat(timespec="seconds")


def cmd_replay(args) -> int:
    if bool(args.bag) == bool(args.frames_npz):
        print("--bag 또는 --frames-npz 중 하나", file=sys.stderr); return 3
    try:
        if args.frames_npz:
            frames: Iterable = iter_frames_npz(args.frames_npz); source = {"kind": "npz", "path": os.path.abspath(args.frames_npz)}
        else:
            frames = iter_frames_bag(args.bag, args.topic); source = {"kind": "rosbag2", "path": os.path.abspath(args.bag), "topic": args.topic}
        from payload_rl.melon_marker_source_v3 import PupilDetector
        det = PupilDetector(args.profile)
    except ImportError as exc:
        print(f"의존 누락({exc}) — 설치하지 말고 PAYLOAD_RL_RUN_PY(torch_env, ROS source) 로 실행", file=sys.stderr); return 5
    except ParityError as exc:
        print(f"입력 오류: {exc}", file=sys.stderr); return 3
    try:
        doc = replay_frames(frames, det, marker_stale_s=args.marker_stale_s, throttle=args.throttle)
    except ImportError as exc:
        print(f"의존 누락({exc})", file=sys.stderr); return 5
    except ParityError as exc:
        print(f"입력 오류: {exc}", file=sys.stderr); return 3
    doc.update({"source": source, "detector": {"impl": "PupilDetector", "profile": args.profile}, "python": sys.executable, "created_kst": _now_kst()})
    try:
        _write_json_no_overwrite(args.out, doc)
    except ParityError as exc:
        print(str(exc), file=sys.stderr); return 3
    print(json.dumps({k: doc[k] for k in ("n_frames", "outcomes", "n_feed_pose", "n_feed_missed")}, ensure_ascii=False))
    print(f"→ {args.out}")
    return 0


def cmd_compare(args) -> int:
    try:
        with open(args.v3, encoding="utf-8") as fh:
            v3_doc = json.load(fh)
        if v3_doc.get("kind") != "v3_records":
            raise ParityError("--v3 는 replay 가 만든 v3_records 문서여야 한다")
        if args.reference.lower().endswith(".csv"):
            ref: object = read_pinned_frames_csv(args.reference); kind = "pinned_csv"
        else:
            with open(args.reference, encoding="utf-8") as fh:
                ref = json.load(fh)
            if not isinstance(ref, dict) or ref.get("kind") != "v3_records":
                raise ParityError("--reference 는 pinned marker_frames CSV 또는 v3_records JSON")
            kind = "v3_records"
        rep = compare_records(v3_doc, ref, reference_kind=kind, atol_t=args.atol_t, atol_r=args.atol_r)   # type: ignore[arg-type]
        rep.update({"v3_path": os.path.abspath(args.v3), "reference_path": os.path.abspath(args.reference), "created_kst": _now_kst()})
        _write_json_no_overwrite(args.out, rep)
    except (ParityError, OSError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr); return 3
    bp = rep["by_pose"]
    print(f"[parity/{kind}] reference {bp['n_reference']} · v3 {bp['n_v3']} · matched {bp['matched']} · unmatched {bp['unmatched_reference']} · "
          f"exact_t {bp['exact_equal_t']} · within_tol_t {bp['within_tol_t']} · within_tol_rvec {bp['within_tol_rvec']} · "
          f"worst |Δt| {bp['worst_abs_diff_t_m']:.3e} m · worst |Δrvec| {bp['worst_abs_diff_rvec']:.3e} · non-monotonic {bp['non_monotonic_matches']}")
    print(f"→ {args.out}  (acceptance: {rep['acceptance']})")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="이미지 → v3 검출 기록")
    r.add_argument("--bag", default=""); r.add_argument("--topic", default=str(DETECTOR_CONFIG["image_topic"]))
    r.add_argument("--frames-npz", default="")
    r.add_argument("--marker-stale-s", type=float, required=True, help="config physical.marker_stale_s 승인값 (기록만; 검출에는 영향 없음)")
    r.add_argument("--profile", default="night", choices=("day", "night"))
    r.add_argument("--throttle", action="store_true", help="pinned 처럼 10 Hz throttle (기본은 모든 프레임 검출)")
    r.add_argument("--out", required=True)
    r.set_defaults(fn=cmd_replay)
    c = sub.add_parser("compare", help="v3 기록 ↔ pinned CSV / 다른 v3 기록")
    c.add_argument("--v3", required=True); c.add_argument("--reference", required=True); c.add_argument("--out", required=True)
    c.add_argument("--atol-t", type=float, default=1e-6); c.add_argument("--atol-r", type=float, default=1e-6)
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
