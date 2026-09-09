#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 (a) runner 중복 실행 차단(RunnerLock) (b) 이미지 기반 Marker parity 도구 — 하드웨어 없음.
검증: 같은 result_dir 에 살아있는 runner 가 있으면 시작 거부, pid 가 죽은 stale lock 은 교체 + 원장 기록, 정상 종료 후 lock 해제,
다른 호스트/손상 lock 은 거부. parity: npz 재생(주입 detector) → 기록, pinned CSV(wall clock·부분집합) 와 pose 매칭, 비트 동일/차이/누락 회계,
v3↔v3 index 비교, 산출물 덮어쓰기 거부, 검출기 없는 env 에서 replay CLI 는 rc 5(설치 금지)."""
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import test_melon_v3_runner as TR                                        # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl import melon_marker_source_v3 as MS                      # noqa: E402
import melon_marker_parity_v3 as P                                       # noqa: E402

PY = sys.executable


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


def _dead_pid() -> int:
    pid = 2 ** 21
    while RN._pid_alive(pid):
        pid -= 1
    return pid


def test_runner_lock_blocks_live_replaces_stale_and_releases():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        # (1) 살아있는 pid 의 lock → 시작 거부, 원장에 아무 것도 안 씀
        os.makedirs(rdir)
        lock_path = os.path.join(rdir, RN.LOCK_NAME)
        with open(lock_path, "w") as fh:
            json.dump({"pid": os.getpid(), "run_id": "other", "host": socket.gethostname(), "started_wall_kst": "x"}, fh)
        s, _ = TR._session(v, rdir, run_id="r1")
        e = _raises(RN.RunnerContractError, RN.run_dev_collection, s, confirm=lambda m: True, stop_after=1)
        assert "이미 실행 중" in str(e) and not os.path.exists(os.path.join(rdir, K.LEDGER_NAME))
        assert os.path.exists(lock_path)                                   # 남의 lock 은 건드리지 않는다
        # (2) 다른 호스트 lock → 거부(살았는지 모름), 손상 lock → 거부
        with open(lock_path, "w") as fh:
            json.dump({"pid": _dead_pid(), "run_id": "far", "host": "other-host", "started_wall_kst": "x"}, fh)
        e = _raises(RN.RunnerContractError, RN.run_dev_collection, s, confirm=lambda m: True, stop_after=1)
        assert "확인할 수 없다" in str(e)
        with open(lock_path, "w") as fh:
            fh.write("{not json")
        e = _raises(RN.RunnerContractError, RN.run_dev_collection, s, confirm=lambda m: True, stop_after=1)
        assert "확인할 수 없다" in str(e)
        # (3) 같은 호스트·죽은 pid → stale 교체 + 원장 기록, 정상 종료 후 lock 해제
        with open(lock_path, "w") as fh:
            json.dump({"pid": _dead_pid(), "run_id": "crashed", "host": socket.gethostname(), "started_wall_kst": "x"}, fh)
        rep = RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        assert rep["done"] == [1]
        recs = K.EventLedgerV3.replay(s.ledger.path)
        tk = [r for r in recs if r["kind"] == "runner_lock_replaced_stale"]
        assert len(tk) == 1 and tk[0]["previous"]["run_id"] == "crashed"
        assert not os.path.exists(lock_path)
        assert K.EventLedgerV3.summary(recs)["lock_takeovers"] == 1
        # (4) 재개(같은 프로세스 순차) 는 막지 않는다; 실행 중에는 lock 파일이 존재한다
        seen = {}
        s2, ad2 = TR._session(v, rdir, run_id="r2")
        orig = ad2.set_offset
        def spy(x, y, m):
            seen["lock_during_run"] = os.path.exists(lock_path)
            return orig(x, y, m)
        ad2.set_offset = spy
        rep2 = RN.run_dev_collection(s2, confirm=lambda m: True, stop_after=1)
        assert rep2["skipped"] == [1] and rep2["done"] == [2] and seen["lock_during_run"] and not os.path.exists(lock_path)
        # (5) 예외로 끝나도 lock 해제
        s3, ad3 = TR._session(v, rdir, run_id="r3")
        ad3.raise_on_drive = KeyboardInterrupt()
        try:
            RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        except BaseException:                                              # noqa: BLE001
            pass
        assert not os.path.exists(lock_path)


def test_runner_lock_paired_eval_and_ledger_kind():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td, role="unseen"); v = TR._verify(paths, role="UNSEEN")
        rdir = os.path.join(td, "res"); os.makedirs(rdir)
        with open(os.path.join(rdir, RN.LOCK_NAME), "w") as fh:
            json.dump({"pid": os.getpid(), "run_id": "o", "host": socket.gethostname()}, fh)
        s, _ = TR._session(v, rdir, run_id="e1", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        _raises(RN.RunnerContractError, RN.run_paired_eval, s, confirm=lambda m: True, stop_after=1)
        os.unlink(os.path.join(rdir, RN.LOCK_NAME))
        rep = RN.run_paired_eval(s, confirm=lambda m: True, stop_after=1)
        assert rep["done"] == [1] and not os.path.exists(os.path.join(rdir, RN.LOCK_NAME))
        assert "runner_lock_replaced_stale" in K.EventLedgerV3.KINDS
        summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(s.ledger.path))
        assert summ["current_sequence"]["arms"] and summ["last_pair_stage"]["arms"] and summ["n_pair_stages"] == 9


# ── parity ────────────────────────────────────────────────────────────────────
class PlanDetector:
    """프레임 index → 검출(pose_t) 또는 None. 같은 프레임엔 항상 같은 결정론적 pose."""

    def __init__(self, poses):
        self.poses = list(poses)
        self.i = 0

    def detect(self, gray, camera_params, tag_size):
        p = self.poses[self.i]; self.i += 1
        if p is None:
            return []
        R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        return [MS.Detection(7, R, np.asarray(p, float), 50.0, 1e-5)]


def _frames(n, h=72, w=128):
    gray = np.random.RandomState(0).randint(0, 255, size=(n, h, w), dtype=np.uint8)
    stamps = 1000.0 + 0.1 * np.arange(n)
    return gray, stamps


def _poses(n):
    return [None if i % 5 == 4 else [0.01 * i, -0.02, 3.0 - 0.05 * i] for i in range(n)]


def test_parity_replay_and_compare_with_pinned_csv_subset():
    n = 20
    gray, stamps = _frames(n); poses = _poses(n)
    doc = P.replay_frames(zip(gray, stamps), PlanDetector(poses), marker_stale_s=0.5)
    assert doc["n_frames"] == n and doc["outcomes"]["detected"] == 16 and doc["outcomes"]["missed"] == 4
    assert doc["n_feed_pose"] == 16 and doc["n_feed_missed"] == 4 and doc["throttle"] is False
    assert doc["source_manifest"]["pinned_modules_imported"] is False
    # pinned CSV: wall clock 시각, 10 Hz throttle 로 절반만, rvec 는 cv2.Rodrigues 와 같은 값(R 이 z 축 +90°)
    with tempfile.TemporaryDirectory() as td:
        csv_path = os.path.join(td, "marker_frames_x.csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["timestamp", "episode_id", "phase", "step_idx", "frame_idx_in_phase", "marker_detected", "tvec_x", "tvec_y", "tvec_z",
                        "rvec_x", "rvec_y", "rvec_z", "robot_pos_marker_x", "robot_pos_marker_y", "robot_pos_marker_z",
                        "robot_heading_marker_x", "robot_heading_marker_y", "robot_heading_marker_z", "d_lateral_raw", "distance_to_marker", "used_in_average"])
            wall = 1.7e9
            for i, p in enumerate(poses):
                if i % 2:
                    continue
                wall += 0.1
                if p is None:
                    w.writerow([f"{wall:.6f}", 1, "FWD", 0, i, 0] + [""] * 6 + [""] * 6 + ["", "", 0]); continue
                w.writerow([f"{wall:.6f}", 1, "FWD", 0, i, 1, *[f"{v:.6f}" for v in p], "0.000000", "0.000000", f"{np.pi/2:.6f}",
                            "0", "0", "0", "0", "0", "0", "0", "3.0", 1])
        ref = P.read_pinned_frames_csv(csv_path)
        assert len(ref) == 8 and ref[0]["tag_id"] is None
        # pinned 는 6 자리 반올림 → exact 는 아니지만 tolerance(1e-6) 안이어야 한다
        rep = P.compare_records(doc, ref, reference_kind="pinned_csv", atol_t=1e-6, atol_r=1e-5)
        bp = rep["by_pose"]
        assert bp["n_reference"] == 8 and bp["matched"] == 8 and bp["unmatched_reference"] == 0 and bp["non_monotonic_matches"] == 0
        assert bp["within_tol_t"] == 8 and bp["worst_abs_diff_t_m"] <= 1e-6 and bp["within_tol_rvec"] == 8
        assert rep["acceptance"] == "user_decision_pending"
        # v3 기록을 흔들면(한 프레임 pose 를 1 mm 이동) 그 기준 검출은 unmatched 로 잡힌다
        doc2 = json.loads(json.dumps(doc, default=float)); doc2["records"][0]["pose_t"][0] += 0.001
        rep2 = P.compare_records(doc2, ref, reference_kind="pinned_csv", atol_t=1e-6, atol_r=1e-5)
        assert rep2["by_pose"]["unmatched_reference"] == 1 and rep2["by_pose"]["matched"] == 7
        # v3 ↔ v3 (같은 프레임·같은 detector) 는 index/stamp/pose 전부 동일
        doc3 = P.replay_frames(zip(gray, stamps), PlanDetector(poses), marker_stale_s=0.5)
        rep3 = P.compare_records(doc, doc3, reference_kind="v3_records", atol_t=1e-9, atol_r=1e-9)
        assert rep3["stamps_identical"] and rep3["by_index"]["exact_equal"] == 16 and rep3["by_pose"]["exact_equal_t"] == 16
        # 파일 CLI compare: 산출물 생성 + 덮어쓰기 거부
        v3p = os.path.join(td, "v3.json"); out = os.path.join(td, "rep.json")
        with open(v3p, "w") as fh:
            json.dump(doc, fh, default=float)
        p = subprocess.run([PY, f"{ROOT}/tools/melon_marker_parity_v3.py", "compare", "--v3", v3p, "--reference", csv_path, "--out", out, "--atol-r", "1e-5"],
                           capture_output=True, text=True)
        assert p.returncode == 0 and os.path.exists(out) and "matched 8" in p.stdout, p.stderr
        p = subprocess.run([PY, f"{ROOT}/tools/melon_marker_parity_v3.py", "compare", "--v3", v3p, "--reference", csv_path, "--out", out],
                           capture_output=True, text=True)
        assert p.returncode == 3 and "덮어쓰지" in p.stderr
        # replay CLI: 검출기 없는 인터프리터면 rc 5 (설치하지 않는다); 있으면 npz 재생이 실제로 돈다
        npz = os.path.join(td, "f.npz"); np.savez(npz, gray=gray, stamps=stamps)
        p = subprocess.run([PY, f"{ROOT}/tools/melon_marker_parity_v3.py", "replay", "--frames-npz", npz, "--marker-stale-s", "0.5", "--out", os.path.join(td, "r.json")],
                           capture_output=True, text=True)
        try:
            import pupil_apriltags  # noqa: F401
            assert p.returncode == 0, p.stderr
        except ImportError:
            assert p.returncode == 5 and "설치하지" in p.stderr, (p.returncode, p.stderr)


def test_parity_replay_fail_closed_on_resolution_change():
    gray, stamps = _frames(3)
    frames = [(gray[0], stamps[0]), (gray[1], stamps[1]), (gray[2][:, :64], stamps[2])]
    try:
        P.replay_frames(frames, PlanDetector(_poses(3)), marker_stale_s=0.5)
    except MS.MarkerSourceError as e:
        assert "resolution_changed" in str(e)
    else:
        raise AssertionError("해상도 변경이 fail-closed 되지 않았다")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
