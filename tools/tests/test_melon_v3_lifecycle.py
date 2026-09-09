#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 (Codex 16:54 반영): collector 가 소유하는 trial lifecycle 순서(action → begin_trial/기준선 → 기준선 확정 → pre-drive gate →
forward → 측정 → finish), 실패 분기(기준선 실패·pre-drive stale·IMU 결손·IMU 자세·측정 실패)에서 context 잔존 0 + 동결 회계 유지,
production core 기반 어댑터(구조 동등 seam)로 header manifest·문턱 결속·불일치 fail-closed, describe_check 무-import, 런처 schedule hash 검증."""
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
import test_melon_v3_marker_reward as MR                          # noqa: E402
import test_melon_v3_wiring as W                                  # noqa: E402  (FakeImu/FakeImage/Clock)
from melon_v3_fixtures import synthetic_config_dict               # noqa: E402
from payload_rl import melon_collect_v3 as K                      # noqa: E402
from payload_rl import melon_features_v3 as F                     # noqa: E402
from payload_rl import melon_marker_source_v3 as MS               # noqa: E402
from payload_rl import melon_ros_adapter_v3 as A                  # noqa: E402
from payload_rl import melon_sequence_v3 as S                     # noqa: E402
from payload_rl.melon_buffer import MelonReplayBufferV2           # noqa: E402
from payload_rl.melon_collect_v2 import SafetyLimitExceeded       # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


class CoreBackedAdapter:
    """production `AdapterCoreV3` 를 그대로 쓰고, ROS 층(set_param/twist/입력)만 시뮬레이션하는 구조 동등 seam.
    drive_forward 는 ROS 래퍼와 **같은 순서**(기준선 창 → reference_ready → pre_drive_gate → begin_forward → 감시 루프)를 밟는다."""

    def __init__(self, core: A.AdapterCoreV3, clock: W.Clock, detector: MR.StubDetector, *, ref_frames=6, fwd_frames=30,
                 bias_fn=lambda y: (y + 0.03) * 2):
        self.core, self.clock, self.det = core, clock, detector
        self.ref_frames, self.fwd_frames, self.bias_fn = ref_frames, fwd_frames, bias_fn
        self.offset = (0.0, 0.0, 8.0)
        self.confirm_answer = True
        self.melon_prompts = []
        self.fail_reference = False
        self.stale_before_gate = False
        self.imu_stale_before_gate = False
        self.roll_abort_in_forward = False
        self.reward_override = None            # (rms, bias, n) 강제

    # RobotAdapterV3
    def now(self): return self.clock()
    def manifest(self): return self.core.manifest()
    def begin_trial(self, *a): return self.core.begin_trial(*a)
    def abort_trial(self, reason=""): return self.core.abort_trial(reason)
    def finish_trial(self): return self.core.finish_trial()
    def observation_stamp(self): return self.core.observation_stamp()
    def imu_snapshot(self): return self.core.imu_snapshot()

    def set_offset(self, x, y, m):
        self.offset = (x, y, m); self.core.set_offset_local(x, y, m)

    def wait_settled(self):
        self.clock.tick(0.5); self.core.on_imu(W.FakeImu(0.2))

    def observe_raw_state(self):
        self.clock.tick(0.05); self.core.on_imu(W.FakeImu(0.2))
        return self.core.observe_raw_state()

    def _frames(self, n, tag_t):
        for _ in range(n):
            self.clock.tick(0.3)
            self.det.plan.append((0, tag_t))
            self.core.on_image(W.FakeImage())
            self.core.on_imu(W.FakeImu(0.2))

    def drive_forward(self):
        if self.core.active_trial is None:
            raise A.AdapterContractError("begin_trial 없이 drive_forward 호출")
        # 기준선 창: 정지 상태 프레임
        if not self.fail_reference:
            self._frames(self.ref_frames, [0.0, 0.0, 4.0])
        if not self.core.marker.reference_ready():
            raise RuntimeError("marker 기준선 확정 실패 — 외생 측정 실패")
        if self.stale_before_gate:
            self.clock.tick(5.0)
        if self.imu_stale_before_gate:
            self.clock.tick(5.0); self.det.plan.append((0, [0.0, 0.0, 4.0])); self.core.on_image(W.FakeImage())   # 마커는 fresh, IMU 만 stale
        try:
            self.core.pre_drive_gate()
        except MS.MarkerSourceError as exc:
            raise RuntimeError(f"marker gate: {exc}") from exc
        self.core.begin_forward()
        # forward: 마커가 y 만큼 옆으로 보이는 프레임들 (d_lateral ≈ bias)
        bias = self.bias_fn(self.offset[1])
        for k in range(self.fwd_frames):
            self.clock.tick(0.3)
            self.det.plan.append((0, [bias, 0.0, 4.0 - 0.1 * k]))
            self.core.on_image(W.FakeImage())
            self.core.on_imu(W.FakeImu(6.0 if (self.roll_abort_in_forward and k == 3) else 0.2))
            if getattr(self, "imu_stale_in_forward", False) and k == 3:
                self.clock.tick(5.0); self.det.plan.append((0, [bias, 0.0, 3.0])); self.core.on_image(W.FakeImage())
            reason = self.core.monitor.check(self.clock())
            if reason is not None:
                raise A.classify_monitor_reason(reason)          # ROS 루프와 동일 분류

    def measure_reward(self):
        if self.reward_override is not None:
            return self.reward_override
        return self.core.measure_reward()

    def prompt_load_input(self, request):
        self.melon_prompts.append(request.melon_id); return request.expected_code

    def confirm(self, msg): return self.confirm_answer


def _build(td, *, marker_stale_s=0.9, ccfg_override=None):
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    base = ccfg                                   # core 는 승인 기본값으로 만들고, override 는 collector config 에만 적용 → 불일치 감지 검사
    if ccfg_override:
        ccfg = K.CollectionConfigV3(**{**ccfg.__dict__, **ccfg_override})
    clk = W.Clock(); det = MR.StubDetector([])
    th = A.SafetyThresholds(base.hard_abort_roll_deg, base.hard_abort_pitch_deg, base.imu_stale_s)
    mth = MS.MarkerSourceThresholds(marker_stale_s=marker_stale_s)
    core = A.AdapterCoreV3(thresholds=th, marker_thresholds=mth, detector=det, min_marker_frames_forward=base.min_marker_frames_forward,
                           max_d_lateral_m=0.5, result_dir=td, clock=clk, lateral_departure_frames=3, lateral_departure_s=0.3)
    ad = CoreBackedAdapter(core, clk, det)
    spec = F.fallback_spec()
    buffer = MelonReplayBufferV2(spec.dim, ccfg.schedule_sha256)
    col = K.MelonCollectorV3(ad, ccfg, spec, buffer, K.PendingJournalV3(td), K.EventLedgerV3(os.path.join(td, K.LEDGER_NAME)),
                             reward_spec=K.RewardSpec.from_config_dict(synthetic_config_dict()["design"]["reward"]))
    return col, buffer, ad, core, dev, ccfg


def test_success_lifecycle_order_and_header_from_production_core():
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        col.open_session(run_id="lc", role="DEV", n_rows=72)
        hdr = K.EventLedgerV3.replay(col.ledger.path)[0]
        assert hdr["adapter"]["marker_source"]["detector"]["library"] == "pupil_apriltags"      # production core manifest
        assert hdr["adapter"]["safety_thresholds"]["imu_stale_s"] == ccfg.imu_stale_s
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        rep = col.run_step(fsm, rows[0], rows[1])
        assert rep.classification == "stored" and rep.outcome.consumed and len(buffer) == 1
        assert core.active_trial is None and core._forward_ctx is None                          # 정리됨
        assert core.lifecycle == ["begin_trial", "pre_drive_gate_ok", "begin_forward", "finish_trial"], core.lifecycle
        recs = K.EventLedgerV3.replay(col.ledger.path)
        kinds = [r["kind"] for r in recs if r["kind"] in ("action_applied", "imu_gate", "trial_open", "trial_result", "step_final")]
        assert kinds == ["action_applied", "imu_gate", "trial_open", "trial_result", "step_final"], kinds
        tr = [r for r in recs if r["kind"] == "trial_result"][0]
        assert tr["n_used"] >= ccfg.min_marker_frames_forward and np.isfinite(tr["d_lat_rms_m"])
        assert os.path.exists(os.path.join(td, "marker_frames_v3.csv"))                          # raw frame 감사 자료 flush
        # 두 번째 step 도 중첩 없이 진행
        rep2 = col.run_step(fsm, rows[1], rows[2])
        assert rep2.outcome.consumed and core.active_trial is None


def test_failure_branches_leave_no_context_and_keep_accounting():
    rows_cache = None
    for mode in ("reference", "stale", "imu_stale", "roll_forward", "measure"):
        with tempfile.TemporaryDirectory() as td:
            col, buffer, ad, core, dev, ccfg = _build(td)
            rows = rows_cache or [r for r in dev if r.sequence_id == 1]; rows_cache = rows
            fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
            RT.ack_l0(col, rows)
            if mode == "reference":
                ad.fail_reference = True
            elif mode == "stale":
                ad.stale_before_gate = True
            elif mode == "imu_stale":
                ad.imu_stale_before_gate = True
            elif mode == "roll_forward":
                ad.roll_abort_in_forward = True
            else:
                ad.reward_override = (float("nan"), 0.0, 30)
            if mode == "roll_forward":
                rep = col.run_step(fsm, rows[0], rows[1])
                assert rep.classification == "safety_terminal" and rep.outcome.terminal and len(buffer) == 1
                assert any(s.startswith("abort_trial:safety") for s in core.lifecycle), core.lifecycle
            else:
                _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
                assert fsm.consumed_steps == 0 and len(buffer) == 0
                assert any(s.startswith("abort_trial:measurement_failed") for s in core.lifecycle), (mode, core.lifecycle)
            assert core.active_trial is None and core._forward_ctx is None, mode
            summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(col.ledger.path))
            if mode == "roll_forward":
                assert summ["safety_terminals"] == 1 and summ["exogenous_censors"] == 0
            else:
                assert summ["exogenous_censors"] == 1 and summ["safety_terminals"] == 0, (mode, summ)
            # 실패 뒤 정상 step 이 가능해야 한다(context 잔존 없음 증명)
            ad.fail_reference = ad.stale_before_gate = ad.imu_stale_before_gate = ad.roll_abort_in_forward = False
            ad.reward_override = None
            if mode != "roll_forward":
                rep = col.run_step(fsm, rows[0], rows[1])
                assert rep.outcome.consumed and core.active_trial is None


def test_imu_stale_before_drive_is_exogenous_not_safety():
    """collector 측 IMU 게이트: stale/non-finite = 외생(미소비), 자세 초과 = 안전 terminal."""
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); ad.imu = (0.5, 1.0, 5.0)
        col, buffer, ledger = RT._collector(td, ccfg, ad)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert fsm.consumed_steps == 0 and getattr(ad, "active", None) is None and not any(s.startswith("begin") for s in getattr(ad, "lifecycle", []))
        ad.imu = (4.5, 0.0, 0.0)
        rep = col.run_step(fsm, rows[0], rows[1])
        assert rep.classification == "safety_terminal"
        gates = [r for r in K.EventLedgerV3.replay(ledger.path) if r["kind"] == "imu_gate"]
        assert gates[0]["reason"].startswith("imu_stale") and gates[0]["gate_kind"] == "exogenous"
        assert gates[1]["reason"].startswith("roll_abort") and gates[1]["gate_kind"] == "safety"


def test_threshold_mismatch_fails_closed_and_nested_trial_rejected():
    with tempfile.TemporaryDirectory() as td:
        # core 의 marker_stale_s(0.5) ≠ config(0.9) → collector 생성 거부
        e = _raises(ValueError, _build, td, marker_stale_s=0.5)
        assert "marker_stale_s" in str(e)
        e = _raises(ValueError, _build, td, ccfg_override={"hard_abort_roll_deg": 3.5})
        assert "hard_abort_roll_deg" in str(e)
        e = _raises(ValueError, _build, td, ccfg_override={"min_marker_frames_forward": 20})
        assert "min_marker_frames_forward" in str(e)
        col, buffer, ad, core, dev, ccfg = _build(td)
        core.begin_trial(1, 0, "B", 1)
        _raises(A.AdapterContractError, core.begin_trial, 1, 0, "B", 2)                    # 중첩 거부
        core.abort_trial("x"); core.abort_trial("x")                                          # 멱등
        assert core.active_trial is None
        # provider 연결 검증은 thresholds **전부** 비교 (grace 만 달라도 거부)
        det = MR.StubDetector([]); clk = W.Clock()
        th = A.SafetyThresholds(4.0, 4.0, 0.5); mth = MS.MarkerSourceThresholds(0.9, 2, 10.0)
        mine = A.MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
        prov = MS.MelonMarkerSourceV3(mine, det, MS.MarkerSourceThresholds(0.9, 3, 10.0))
        _raises(A.AdapterContractError, A.AdapterCoreV3, thresholds=th, marker_thresholds=mth, detector=det, min_marker_frames_forward=14,
                max_d_lateral_m=0.5, result_dir="", clock=clk, marker=mine, provider=prov, lateral_departure_frames=3, lateral_departure_s=0.3)
        # 프로토콜: lifecycle 메서드 없는 어댑터는 collector 가 거부
        class NoLifecycle(RT.FakeAdapter):
            begin_trial = None
        _raises(ValueError, K.MelonCollectorV3, NoLifecycle(), ccfg, F.fallback_spec(), MelonReplayBufferV2(3, ""),
                K.PendingJournalV3(td + "/x"), K.EventLedgerV3(os.path.join(td, "x", K.LEDGER_NAME)),
                reward_spec=K.RewardSpec("rms2"))


def test_ros_wrapper_source_delegates_manifest_and_lifecycle():
    import inspect
    src = inspect.getsource(A.create_ros_adapter)
    for needle in ("def manifest(self): return self.core.manifest()", "def begin_trial(self, *a): return self.core.begin_trial(*a)",
                   "def abort_trial(self, reason=\"\"): return self.core.abort_trial(reason)", "def finish_trial(self): return self.core.finish_trial()",
                   "self.core.begin_forward()", "create_subscription(Image"):
        assert needle in src, needle
    assert "clear_forward_context" not in src.split("def drive_forward")[1]         # 정리는 collector 의 abort/finish 가 소유


def test_describe_check_imports_no_ros_or_detector_modules():
    code = ("import sys; sys.path.insert(0,'payload_rl');"
            "from payload_rl.melon_ros_adapter_v3 import describe_check; d=describe_check();"
            "print(d['dependency']['probe']); print(sorted(m for m in ('rclpy','cv2','pupil_apriltags') if m in sys.modules))")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.strip().splitlines()
    assert lines[0] == "find_spec(no import)" and lines[1] == "[]", p.stdout


def test_launcher_hashes_schedule_file():
    import hashlib, yaml
    with tempfile.TemporaryDirectory() as td:
        cfg_path = os.path.join(td, "cfg.yaml"); yaml.safe_dump(synthetic_config_dict(), open(cfg_path, "w"), allow_unicode=True)
        sched = os.path.join(td, "dev.csv"); open(sched, "w").write("role,x\nDEV,1\n")
        real = hashlib.sha256(open(sched, "rb").read()).hexdigest()
        env = dict(os.environ, PAYLOAD_RL_RUN_PY=sys.executable, MELON_V3_ALLOW_ROS="1")
        base = ["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--run", "--config", cfg_path, "--role", "dev", "--schedule", sched,
                "--result-dir", td, "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--approve", "x"]
        p = subprocess.run(base + ["--schedule-sha256", "0" * 64], cwd=td, capture_output=True, text=True, env=env)
        assert p.returncode == 3 and "실제 파일 hash" in p.stderr                     # 주장 hash ≠ 파일 hash → 거부
        p = subprocess.run(base + ["--schedule-sha256", real], cwd=td, capture_output=True, text=True, env=env)
        assert p.returncode in (5, 3, 4) and "실제 파일 hash" not in p.stderr           # hash 통과 → 다음 게이트(preflight rc5 등)


# ── Codex 17:04 재현 항목 ──────────────────────────────────────────────────────
def test_flush_failure_on_success_is_exogenous_not_stored():
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        def boom(path):
            raise OSError("disk full (injected)")
        core.marker.flush_frames = boom
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert len(buffer) == 0 and fsm.consumed_steps == 0 and core.active_trial is None and core._forward_ctx is None
        assert "flush_failed_during_finish" in core.lifecycle
        recs = K.EventLedgerV3.replay(col.ledger.path)
        ex = [r for r in recs if r["kind"] == "exogenous_censor"]
        assert len(ex) == 1 and "evidence_flush_failed" in ex[0]["reason"]
        assert not any(r["kind"] == "trial_result" for r in recs)                    # 성공으로 기록되지 않았다


def test_flush_failure_during_safety_keeps_safety_accounting():
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        ad.roll_abort_in_forward = True
        def boom(path):
            raise OSError("disk full (injected)")
        core.marker.flush_frames = boom
        rep = col.run_step(fsm, rows[0], rows[1])
        assert rep.classification == "safety_terminal" and len(buffer) == 1 and core.active_trial is None
        recs = K.EventLedgerV3.replay(col.ledger.path)
        kinds = [r["kind"] for r in recs]
        assert "evidence_flush_failed" in kinds and "safety_terminal" in kinds
        summ = K.EventLedgerV3.summary(recs)
        assert summ["safety_terminals"] == 1 and summ["exogenous_censors"] == 0          # 안전 회계가 덮이지 않는다


def test_collection_closed_after_trial_and_forward_only_proprio_logging():
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        col.run_step(fsm, rows[0], rows[1])
        collecting, phase = core.marker.collection_state()
        assert collecting is False and phase == "between", (collecting, phase)
        # 시험 뒤 들어오는 프레임은 forward 로 기록되지 않는다 (tracker 수집 버퍼 비어 있음, phase between 유지)
        for _ in range(3):
            ad.clock.tick(0.3); ad.det.plan.append((0, [0.05, 0.0, 4.0])); core.on_image(W.FakeImage())
        assert core.marker.collection_state() == (False, "between")
        assert core._forward_logging is False
        # forward proprio 파일: 기준선 창(ref_frames) 은 제외되고 forward 프레임 수(≈fwd_frames)만 기록
        import csv
        rows_csv = list(csv.DictReader(open(os.path.join(td, A.FORWARD_LOG_NAME))))
        assert len(rows_csv) == ad.fwd_frames, (len(rows_csv), ad.fwd_frames, ad.ref_frames)
        assert all(r["step_idx"] == "0" and r["condition"] == "BEHAVIOR" for r in rows_csv)
        # 실패(abort) 경로도 수집을 닫는다 (step 0 은 소비됐으므로 step 1 로)
        ad.stale_before_gate = True
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[1], rows[2])
        assert core.marker.collection_state() == (False, "between") and core._forward_logging is False


def test_begin_trial_failure_leaves_no_context_and_interrupt_aborts():
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        orig = core.marker.begin_trial
        def fail_begin(uid):
            raise RuntimeError("tracker begin failed (injected)")
        core.marker.begin_trial = fail_begin
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert core.active_trial is None and core._forward_ctx is None and fsm.consumed_steps == 0
        core.marker.begin_trial = orig
        # KeyboardInterrupt 가 drive 중 발생 → abort_trial 뒤 원인 그대로 전파
        orig_drive = ad.drive_forward
        def interrupt():
            raise KeyboardInterrupt()
        ad.drive_forward = interrupt
        try:
            col.run_step(fsm, rows[0], rows[1])
            raise AssertionError("KeyboardInterrupt 가 전파되지 않았다")
        except KeyboardInterrupt:
            pass
        assert core.active_trial is None and any(s.startswith("abort_trial:interrupted") for s in core.lifecycle)
        ad.drive_forward = orig_drive
        rep = col.run_step(fsm, rows[0], rows[1])                                     # 이후 정상
        assert rep.outcome.consumed


def test_forward_loop_sensor_loss_is_exogenous_same_as_pre_drive():
    assert isinstance(A.classify_monitor_reason("imu_stale:5.00s"), RuntimeError) and not isinstance(A.classify_monitor_reason("imu_stale:5.00s"), SafetyLimitExceeded)
    assert isinstance(A.classify_monitor_reason("imu_no_sample"), RuntimeError)
    assert isinstance(A.classify_monitor_reason("roll_abort:+6.00"), SafetyLimitExceeded)
    import inspect
    src = inspect.getsource(A.create_ros_adapter)
    assert "raise classify_monitor_reason(reason)" in src and "raise SafetyLimitExceeded(reason)" not in src.split("def drive_forward")[1]
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        ad.imu_stale_in_forward = True
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])              # forward 중 IMU stale = 외생
        summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(col.ledger.path))
        assert summ["exogenous_censors"] == 1 and summ["safety_terminals"] == 0 and core.active_trial is None


def test_partial_begin_after_tracker_opened_closes_collection_and_keeps_cause():
    """Codex 17:18 재현: tracker begin 이 실제로 열린 뒤 예외 → 수집이 닫히고(collecting False, phase between) 원인 유지."""
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ad, core, dev, ccfg = _build(td)
        rows = [r for r in dev if r.sequence_id == 1]
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        original = core.marker.begin_trial
        def partial(uid):
            original(uid)
            raise RuntimeError("injected after tracker opened")
        core.marker.begin_trial = partial
        e = _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert "injected after tracker opened" in str(e)
        assert core.active_trial is None and core._forward_ctx is None
        assert core.marker.collection_state() == (False, "between"), core.marker.collection_state()
        assert "begin_trial_failed_closed" in core.lifecycle
        # begin 내부 KeyboardInterrupt: 수집 닫힘 + 원인 전파 + FSM 미소비 복원
        def partial_interrupt(uid):
            original(uid)
            raise KeyboardInterrupt()
        core.marker.begin_trial = partial_interrupt
        try:
            col.run_step(fsm, rows[0], rows[1]); raise AssertionError("전파되지 않았다")
        except KeyboardInterrupt:
            pass
        assert core.marker.collection_state() == (False, "between") and core.active_trial is None and fsm.consumed_steps == 0
        core.marker.begin_trial = original
        assert col.run_step(fsm, rows[0], rows[1]).outcome.consumed
        # abort_trial 은 context 가 없어도 tracker 가 열려 있으면 닫는다(멱등)
        core.marker.begin_trial(99)
        assert core.marker.collection_state()[0] is True
        core.abort_trial("orphan")
        assert core.marker.collection_state() == (False, "between")


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 lifecycle" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
