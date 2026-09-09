#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 (Codex 16:20 반영): production 배선 — 가짜 Image/Imu 메시지 → AdapterCoreV3 → gray → provider → tracker feed;
미지원 encoding·해상도 변경·no-sample/stale/lost 게이트 fail-closed; provider 연결 검증; header 에 marker manifest;
ArmedContext 확장 필드; preflight/런처 인터프리터 게이트(rc 5, 무쓰기); PendingJournalV3 단일 atomic write."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import test_melon_v3_runtime as RT                                # noqa: E402
import test_melon_v3_marker_reward as MR                          # noqa: E402  (StubDetector)
from melon_v3_fixtures import synthetic_config_dict               # noqa: E402
from payload_rl import melon_collect_v3 as K                      # noqa: E402
from payload_rl import melon_marker_source_v3 as MS               # noqa: E402
from payload_rl import melon_ros_adapter_v3 as A                  # noqa: E402
from payload_rl.melon_collect_v2 import SafetyLimitExceeded       # noqa: E402
from payload_rl.melon_pending import PendingJournal, PendingJournalError  # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


class _Q:
    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0): self.x, self.y, self.z, self.w = x, y, z, w


class FakeImu:
    def __init__(self, roll_deg=0.0):
        import math
        r = math.radians(roll_deg)
        self.orientation = _Q(math.sin(r / 2), 0.0, 0.0, math.cos(r / 2))
        self.angular_velocity = _Q(0.01, 0.02, 0.03, 0.0)


class FakeImage:
    def __init__(self, w=1920, h=1080, encoding="bgra8", ch=4, pad=16):
        self.encoding, self.width, self.height = encoding, w, h
        self.step = w * ch + pad                              # stride 패딩
        self.data = bytes(self.step * h)


class Clock:
    def __init__(self, t=100.0): self.t = t
    def __call__(self): return self.t
    def tick(self, dt): self.t += dt


def _core(detector, clock, *, marker_stale_s=0.9, min_frames=14, td=""):
    th = A.SafetyThresholds(4.0, 4.0, 0.5)
    mth = MS.MarkerSourceThresholds(marker_stale_s=marker_stale_s, grace_lost_frames=2, detect_hz_max=10.0)
    return A.AdapterCoreV3(thresholds=th, marker_thresholds=mth, detector=detector, min_marker_frames_forward=min_frames,
                           max_d_lateral_m=0.5, result_dir=td, clock=clock, lateral_departure_frames=3, lateral_departure_s=0.3)


def test_image_callback_feeds_tracker_through_provider_on_shared_clock():
    clk = Clock()
    det = MR.StubDetector([(0, [0.1, -0.2, 4.0]), (0, [0.1, -0.2, 3.9]), None])
    core = _core(det, clk)
    core.marker.begin_trial(1)
    fed0 = core.marker.fed
    assert core.on_image(FakeImage()) == "detected"
    clk.tick(0.3); assert core.on_image(FakeImage()) == "detected"
    assert core.marker.fed == fed0 + 2 and core.image_frames == 2 and det.calls == 2
    assert core.provider.records[-1]["stamp"] == clk.t                  # provider stamp = core clock
    clk.tick(0.3); assert core.on_image(FakeImage()) == "missed"
    # IMU 도 같은 clock: 관측 stamp == clock
    clk.tick(0.1); core.on_imu(FakeImu(0.5)); assert core.observation_stamp() == clk.t
    raw = core.observe_raw_state(); assert raw.shape == (35,) and abs(raw[0] - 0.5) < 1e-6
    assert core.manifest()["marker_source"]["pinned_modules_imported"] is False and core.manifest()["image_topic"].startswith("/zed")


def test_bad_encoding_dropped_and_resolution_change_fail_closed():
    clk = Clock(); det = MR.StubDetector([(0, [0, 0, 4.0])] * 5)
    core = _core(det, clk)
    core.marker.begin_trial(1)
    assert core.on_image(FakeImage(encoding="yuv422", ch=2)) == "dropped_bad_encoding" and core.dropped_bad_encoding == 1
    assert core.marker.fed == 0
    clk.tick(0.3); assert core.on_image(FakeImage()) == "detected"
    clk.tick(0.3)
    e = _raises(MS.MarkerSourceError, core.on_image, FakeImage(w=1280, h=720))     # 해상도 변경 → fail-closed
    assert "resolution_changed" in str(e)


def test_pre_drive_gate_no_sample_stale_lost_and_imu():
    clk = Clock(); det = MR.StubDetector([(0, [0, 0, 4.0]), None, None, None, (0, [0, 0, 4.0])])
    core = _core(det, clk)
    core.on_imu(FakeImu(0.2))
    e = _raises(MS.MarkerSourceError, core.pre_drive_gate); assert "marker_no_sample" in str(e)
    core.marker.begin_trial(1)
    assert core.on_image(FakeImage()) == "detected"
    core.pre_drive_gate()                                                         # fresh + IMU ok
    clk.tick(1.0); core.on_imu(FakeImu(0.2))
    e = _raises(MS.MarkerSourceError, core.pre_drive_gate); assert "marker_stale" in str(e)
    for _ in range(3):
        clk.tick(0.2); core.on_image(FakeImage())
    e = _raises(MS.MarkerSourceError, core.pre_drive_gate); assert "marker_lost" in str(e)
    clk.tick(0.2); core.on_image(FakeImage())                                     # 재검출
    core.on_imu(FakeImu(0.2)); core.pre_drive_gate()
    core.on_imu(FakeImu(6.0))                                                     # roll abort → SafetyLimitExceeded
    _raises(SafetyLimitExceeded, core.pre_drive_gate)
    clk.tick(2.0)                                                                 # IMU stale (마커 fresh 여부와 무관하게 게이트 순서상 marker 먼저)
    _raises(MS.MarkerSourceError, core.pre_drive_gate)


def test_provider_linkage_validated_and_header_carries_marker_manifest():
    clk = Clock(); det = MR.StubDetector([])
    th = A.SafetyThresholds(4.0, 4.0, 0.5); mth = MS.MarkerSourceThresholds(0.9, 2, 10.0)
    foreign = A.MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    prov = MS.MelonMarkerSourceV3(foreign, det, mth)
    mine = A.MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    _raises(A.AdapterContractError, A.AdapterCoreV3, thresholds=th, marker_thresholds=mth, detector=det, min_marker_frames_forward=14,
            max_d_lateral_m=0.5, result_dir="", clock=clk, marker=mine, provider=prov, lateral_departure_frames=3, lateral_departure_s=0.3)
    other_th = MS.MarkerSourceThresholds(0.5, 2, 10.0)
    prov2 = MS.MelonMarkerSourceV3(mine, det, other_th)
    _raises(A.AdapterContractError, A.AdapterCoreV3, thresholds=th, marker_thresholds=mth, detector=det, min_marker_frames_forward=14,
            max_d_lateral_m=0.5, result_dir="", clock=clk, marker=mine, provider=prov2, lateral_departure_frames=3, lateral_departure_s=0.3)
    # header: collector 가 adapter.manifest() 를 기록
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    with tempfile.TemporaryDirectory() as td:
        class AdapterWithManifest(RT.FakeAdapter):
            def manifest(self):
                return _core(det, clk).manifest()
        col, buffer, ledger = RT._collector(td, ccfg, AdapterWithManifest())
        col.open_session(run_id="hdr", role="DEV", n_rows=1)
        hdr = K.EventLedgerV3.replay(ledger.path)[0]
        assert hdr["adapter"]["marker_source"]["detector"]["library"] == "pupil_apriltags"
        assert hdr["adapter"]["image_topic"] == A.IMAGE_TOPIC_DEFAULT and hdr["thresholds"]["marker_stale_s"] == 0.9
    # CollectionConfigV3 는 marker_stale_s 미승인(0) 을 거부
    _raises(ValueError, K.CollectionConfigV3, **{**ccfg.__dict__, "marker_stale_s": 0.0})


def test_armed_context_binds_all_fields():
    kw = dict(anchor_y=-0.028, y_min=-0.06, y_max=0.0, delta_limit=0.02, roll_abort=4.0, pitch_abort=4.0, imu_stale_s=0.5,
              marker_stale_s=0.9, min_marker_frames=14, forward_speed_mps=0.1, forward_duration_s=20.0, settle_s=1.0,
              max_melon_count=13, schedule_sha256="s" * 64, config_sha256="c" * 64)
    base = A.ArmedContext.expected_for(**kw)
    for k in ("marker_stale", "min_marker_frames", "speed", "duration", "settle", "max_melons", "schedule=", "config="):
        assert k in base
    for field, val in (("marker_stale_s", 1.0), ("min_marker_frames", 15), ("forward_speed_mps", 0.11), ("max_melon_count", 12),
                       ("schedule_sha256", "t" * 64)):
        other = A.ArmedContext.expected_for(**{**kw, field: val})
        assert other != base and not A.ArmedContext(approved_text=other, expected_text=base).armed
    _raises(ValueError, A.ArmedContext.expected_for, **{**kw, "schedule_sha256": "short"})


def test_preflight_and_launcher_interpreter_gate_no_writes():
    import yaml
    with tempfile.TemporaryDirectory() as td:
        cfg_path = os.path.join(td, "cfg.yaml")
        yaml.safe_dump(synthetic_config_dict(), open(cfg_path, "w"), allow_unicode=True)
        before = set(os.listdir(td))
        # yolo_env(현 인터프리터) 는 pupil_apriltags 가 없다 → rc 5, 무쓰기
        p = subprocess.run([sys.executable, f"{ROOT}/tools/melon_preflight_v3.py", "--config", cfg_path], capture_output=True, text=True)
        dep = A.detector_dependency_status()
        if not dep["detector_capable"]:
            assert p.returncode == 5, p.stdout + p.stderr
        else:
            assert p.returncode == 0
        assert set(os.listdir(td)) == before
        # 승인 문자열 생성은 READY + sha + speed/duration/settle 필요
        p2 = subprocess.run([sys.executable, f"{ROOT}/tools/melon_preflight_v3.py", "--config", cfg_path, "--expected-approval"],
                            capture_output=True, text=True)
        assert p2.returncode == 3
        p3 = subprocess.run([sys.executable, f"{ROOT}/tools/melon_preflight_v3.py", "--config", cfg_path, "--expected-approval",
                             "--schedule-sha256", "s" * 64, "--speed", "0.1", "--duration", "20", "--settle", "1.0"],
                            capture_output=True, text=True)
        assert p3.returncode == 0 and "marker_stale=0.90" in p3.stdout and "min_marker_frames=14" in p3.stdout
        # 런처 --run: READY=YES 합성 config, 실제 schedule 파일+정확한 hash, 실행 인터프리터를 yolo_env 로 강제 → preflight rc 5, ROS 미호출, 무쓰기
        import hashlib
        sched = os.path.join(td, "dev.csv"); open(sched, "w").write("role\nDEV\n")
        sched_sha = hashlib.sha256(open(sched, "rb").read()).hexdigest()
        before = set(os.listdir(td))
        env = dict(os.environ, PAYLOAD_RL_RUN_PY=sys.executable, MELON_V3_ALLOW_ROS="1")
        p4 = subprocess.run(["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--run", "--config", cfg_path, "--role", "dev", "--schedule", sched,
                             "--schedule-sha256", sched_sha, "--result-dir", td, "--speed", "0.1", "--duration", "20", "--settle", "1.0",
                             "--approve", "x"], cwd=td, capture_output=True, text=True, env=env)
        if not dep["detector_capable"]:
            assert p4.returncode == 5, p4.stdout + p4.stderr
        assert set(os.listdir(td)) == before
        # 필수 인자 누락 → rc 3 (READY 통과 후)
        p5 = subprocess.run(["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--run", "--config", cfg_path, "--role", "dev"],
                            cwd=td, capture_output=True, text=True, env=env)
        assert p5.returncode == 3
        assert subprocess.run(["bash", "-n", f"{ROOT}/scripts/s2_melon_v3.sh"]).returncode == 0


def test_pending_v3_single_atomic_write():
    with tempfile.TemporaryDirectory() as td:
        j = K.PendingJournalV3(td)
        j.write(MR._rec())
        files = os.listdir(td)
        assert files == ["pending_transition.json"], files                     # 임시/중간 파일 없음
        raw = json.load(open(j.path))
        assert raw["schema"] == K.PENDING_SCHEMA_V3
        _raises(PendingJournalError, PendingJournal(td).read)                  # v2 는 거부
        _raises(PendingJournalError, j.write, MR._rec())                       # 중첩 pending 거부
        j.clear(); assert j.read() is None


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 wiring" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
