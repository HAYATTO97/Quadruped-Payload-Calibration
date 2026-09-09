#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""측방 이탈 계약(사용자 결정 2026-09-09 "1번은 권고대로") — 하드웨어 없음.
지속 이탈(|d_lateral| > max_d_lateral_m 이 연속 K 프레임 **또는** T 초) = 행동 원인 terminal(−50), 주행 후 판정(즉시 정지 아님),
marker 상실(프레임 부족) 보다 우선, 원장 terminal_kind=lateral_departure + departure_stats, 그 팔만 structurally_unavailable, 승인 문자열에 K/T,
config 필드 필수(null → READY=NO), adapter manifest ↔ config 결합."""
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import test_melon_v3_eval as EV                                          # noqa: E402
import test_melon_v3_runner as TR                                        # noqa: E402
import test_melon_v3_runtime as RT                                       # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_eval_v3 as E                                # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl.melon_marker_source_v3 import LateralDepartureExceeded   # noqa: E402
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired   # noqa: E402
from payload_rl.melon_ros_adapter_v3 import ArmedContext, MarkerRewardSource   # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


def _feed_trial(src, *, forward_x, n_init=12, dt=0.1):
    """실물 pin tracker: 기준선(정면 4 m) → forward 에서 x 오프셋 열(forward_x, m) 을 순서대로 공급. x 0.8 → |d_lateral| 0.8."""
    R = np.eye(3); t = 0.0
    src.begin_trial(1)
    for _ in range(n_init):
        src.feed_pose(R, np.array([0.0, -0.2, 4.0]), t); t += dt
    assert src.reference_ready() is True
    src.begin_forward(0)
    z = 3.8
    for x in forward_x:
        src.feed_pose(R, np.array([x, -0.2, z]), t); t += dt; z -= 0.05
    return t


def test_sustained_departure_by_frames_precedes_marker_lost_and_by_duration():
    # K=3 연속 초과 (T 는 크게) — 프레임 5개 뿐이라 원래는 '프레임 부족(외생)' 인데 이탈 terminal 이 우선한다
    src = MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=99.0, detection_gap_reset_s=0.9)
    _feed_trial(src, forward_x=[0.0, 0.8, 0.8, 0.8, 0.0])
    e = _raises(LateralDepartureExceeded, src.finish_forward)
    assert e.stats["max_consecutive_over_limit"] >= 3 and e.stats["max_abs_d_lateral_m"] > 0.5 and "no immediate stop" in e.stats["rule"]
    # 연속 2회만 → K 미달·T 미달 → 이탈 아님 → (프레임 부족) 외생 RuntimeError
    src2 = MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=99.0, detection_gap_reset_s=0.9)
    _feed_trial(src2, forward_x=[0.0, 0.8, 0.8, 0.0, 0.0])
    e2 = _raises(RuntimeError, src2.finish_forward); assert not isinstance(e2, LateralDepartureExceeded)
    assert src2.last_departure_stats["max_consecutive_over_limit"] == 2
    # T 경로: K=100(프레임으로는 불가), T=0.3 — 4 프레임 × 0.1 s = 0.3 s 지속 → terminal
    src3 = MarkerRewardSource(14, 0.5, lateral_departure_frames=100, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    _feed_trial(src3, forward_x=[0.8, 0.8, 0.8, 0.8, 0.0])
    e3 = _raises(LateralDepartureExceeded, src3.finish_forward); assert e3.stats["max_over_duration_s"] >= 0.3 - 1e-9
    # 정상 주행(충분한 프레임, 한계 안) 은 metrics 반환
    src4 = MarkerRewardSource(5, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    _feed_trial(src4, forward_x=[0.1] * 8)
    rms, bias, n = src4.finish_forward(); assert n == 8 and abs(bias - 0.1) < 0.05
    _raises(Exception, MarkerRewardSource, 14, 0.5, lateral_departure_frames=0, lateral_departure_s=0.3, detection_gap_reset_s=0.9)   # K<1 거부


def test_collector_records_lateral_departure_terminal_and_eval_marks_arm_dead():
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EV.EvalAdapter()
        first = [r for r in unseen if r.sequence_id == 1]; order = first[0].pair_order
        target = 3 + order.index("C") + 1                                  # stage1 의 C drive
        orig = ad.measure_reward
        def measure():
            if ad.drive_calls == target:
                raise LateralDepartureExceeded("lateral_departure: consecutive 4 (K=3)", {"max_consecutive_over_limit": 4, "max_over_duration_s": 0.31})
            return orig()
        ad.measure_reward = measure
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, ad)
        o1 = [s for s in ev.stages if s.sequence_id == 1]
        assert o1[1].arms["C"]["status"] == "safety_terminal" and all(s.arms["C"]["status"] == "structurally_unavailable" for s in o1[2:])
        assert all(s.arms["B"]["status"] == "ok" and s.arms["G"]["status"] == "ok" for s in o1[1:])
        recs = K.EventLedgerV3.replay(ledger.path)
        st = [r for r in recs if r["kind"] == "safety_terminal"]
        assert len(st) == 1 and st[0]["terminal_kind"] == "lateral_departure" and st[0]["departure_stats"]["max_consecutive_over_limit"] == 4
        assert st[0]["is_censor"] is False and K.EventLedgerV3.summary(recs)["exogenous_censors"] == 0
        rep = E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)
        assert rep["accounting"]["per_arm_action_failure_orders"]["C"] == [1]
    # DEV 수집: −50 행이 durable/buffer 에 저장되고 reason 에 kind 가 남는다
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        s, ad = TR._session(v, os.path.join(td, "res"), run_id="ld")
        ad.measure_reward = lambda: (_ for _ in ()).throw(LateralDepartureExceeded("lateral_departure: 0.35s (T=0.30)", {"max_over_duration_s": 0.35}))
        rep = RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        assert rep["n_buffer_rebuilt"] == 1
        row = json.loads(open(os.path.join(td, "res", RN.TRANSITIONS_NAME)).readline())
        assert row["reward"] == -50.0 and row["reason"].startswith("safety_terminal:lateral_departure:")
        st = [r for r in K.EventLedgerV3.replay(s.ledger.path) if r["kind"] == "safety_terminal"][0]
        assert st["terminal_kind"] == "lateral_departure" and st["stored"] is True
        # 자세 전도는 terminal_kind=posture
        s2, ad2 = TR._session(v, os.path.join(td, "res2"), run_id="po")
        ad2.raise_on_drive = EV.SafetyLimitExceeded("roll 9 (injected)")
        RN.run_dev_collection(s2, confirm=lambda m: True, stop_after=1)
        assert [r for r in K.EventLedgerV3.replay(s2.ledger.path) if r["kind"] == "safety_terminal"][0]["terminal_kind"] == "posture"


def test_config_fields_required_and_approval_string_carries_k_t():
    d = synthetic_config_dict()
    for k in ("lateral_departure_consecutive_frames", "lateral_departure_min_duration_s"):
        d2 = json.loads(json.dumps(d)); d2["physical"][k] = None
        assert not C.config_from_dict(d2).ready_report().ready
    bad = json.loads(json.dumps(d)); bad["physical"]["lateral_departure_consecutive_frames"] = 2.5
    _raises(C.ConfigError, C.config_from_dict(bad).validate_physical)
    bad = json.loads(json.dumps(d)); bad["physical"]["lateral_departure_min_duration_s"] = 0.0
    _raises(C.ConfigError, C.config_from_dict(bad).validate_physical)
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    rp = real.raw["physical"]                                                          # 사용자 결정 09-09 17:1x: 0.5 / K 3 / T 1.0 기입; READY 는 commissioning 만 남음
    assert (rp["max_d_lateral_m"], rp["lateral_departure_consecutive_frames"], rp["lateral_departure_min_duration_s"]) == (0.5, 3, 1.0) and not real.ready_report().ready
    txt = ArmedContext.expected_for(anchor_y=-0.028, y_min=-0.06, y_max=0.0, delta_limit=0.02, roll_abort=8, pitch_abort=8, imu_stale_s=0.5,
                                    marker_stale_s=0.9, min_marker_frames=14, forward_speed_mps=0.1, forward_duration_s=20, settle_s=1.0,
                                    max_melon_count=13, schedule_sha256="a" * 64, config_sha256="b" * 64, max_d_lateral_m=0.5,
                                    lateral_departure_frames=3, lateral_departure_s=0.3)
    assert txt.endswith(";max_dlat=0.500;lat_k=3;lat_t=0.30")
    # adapter manifest 의 K/T 가 config 와 다르면 collector 생성 fail-closed
    class M:
        def manifest(self):
            return {"safety_thresholds": {"hard_abort_roll_deg": 4.0, "hard_abort_pitch_deg": 4.0, "imu_stale_s": 0.5},
                    "marker_source": {"thresholds": {"marker_stale_s": 0.9}}, "min_marker_frames_forward": 14, "max_d_lateral_m": 0.5,
                    "lateral_departure": {"consecutive_frames": 5, "min_duration_s": 0.3}}
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    with tempfile.TemporaryDirectory() as td:
        _raises(ValueError, RT._collector, td, ccfg, M())


def test_r1_miss_and_gap_reset_duration_and_r2_frame_log_contract():
    """Codex 14:01 R1: 미검출 구간은 지속시간에 합산되지 않는다(이탈 1 → 미검출 30(3 s) → 이탈 1, K=99/T=1.0 → terminal 아님)."""
    src = MarkerRewardSource(14, 0.5, lateral_departure_frames=99, lateral_departure_s=1.0, detection_gap_reset_s=0.9)
    R = np.eye(3); t = 0.0
    src.begin_trial(1)
    for _ in range(12):
        src.feed_pose(R, np.array([0.0, -0.2, 4.0]), t); t += 0.1
    assert src.reference_ready()
    src.begin_forward(0)
    src.feed_pose(R, np.array([0.8, -0.2, 3.8]), t); t += 0.1
    for _ in range(30):
        src.feed_missed(t); t += 0.1
    src.feed_pose(R, np.array([0.8, -0.2, 3.7]), t); t += 0.1
    e = _raises(RuntimeError, src.finish_forward)                                  # 프레임 부족(외생) — 이탈 terminal 아님
    assert not isinstance(e, LateralDepartureExceeded)
    st = src.last_departure_stats
    assert st["max_over_duration_s"] < 1e-9 and st["max_consecutive_over_limit"] <= 1 and st["n_forward_missed"] == 30
    # 이미 K 를 충족한 뒤 marker 가 사라지면 terminal 우선(best 보존)
    src2 = MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=99.0, detection_gap_reset_s=0.9)
    t = _feed_trial(src2, forward_x=[0.8, 0.8, 0.8])
    for _ in range(30):
        src2.feed_missed(t); t += 0.1
    _raises(LateralDepartureExceeded, src2.finish_forward)
    # 비정상 검출 간격(> detection_gap_reset_s) 도 run 을 끊는다: 0.8 @t, 0.8 @t+2.0 → 연속 1·지속 0
    src3 = MarkerRewardSource(14, 0.5, lateral_departure_frames=2, lateral_departure_s=1.5, detection_gap_reset_s=0.9)
    t = 0.0; src3.begin_trial(1)
    for _ in range(12):
        src3.feed_pose(R, np.array([0.0, -0.2, 4.0]), t); t += 0.1
    assert src3.reference_ready(); src3.begin_forward(0)
    src3.feed_pose(R, np.array([0.8, -0.2, 3.8]), t); t += 2.0
    src3.feed_pose(R, np.array([0.8, -0.2, 3.7]), t)
    e3 = _raises(RuntimeError, src3.finish_forward); assert not isinstance(e3, LateralDepartureExceeded)
    assert src3.last_departure_stats["n_gap_resets"] == 1 and src3.last_departure_stats["max_over_duration_s"] < 1e-9
    # R2: pin tracker 의 _frame_log 가 없으면 생성 거부(silent fallback 금지); pin sha 결합
    from payload_rl import melon_ros_adapter_v3 as A
    src4 = MarkerRewardSource(14, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    assert len(src4.pinned_tracker_sha256) == 64
    src4._tracker._frame_log = None
    _raises(A.AdapterContractError, src4._departure_stats, 0)
    _raises(Exception, MarkerRewardSource, 14, 0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.0)


def test_r4_two_phase_terminal_recovery_and_block_never_auto_reruns():
    """Codex 14:01 R4: detected → durable → committed. 어느 사이에서 중단돼도 자동 정상 재실행 없음."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        # (a) durable 뒤·commit 원장 앞 중단: committed 원장만 지운다 → 운영자 확인 뒤 commit 복구 → failed=true 종결, penalty 보존
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="t1")
        ad.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines()
        kinds = [json.loads(l)["kind"] for l in lines]
        i_det, i_com = kinds.index("safety_terminal_detected"), kinds.index("safety_terminal")
        assert i_det < i_com
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:i_com]) + "\n")          # commit 원장·이후 전부 제거
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        pr = RN.progress_from_ledger(K.EventLedgerV3.replay(lp), schedule_sha256=s.ccfg.schedule_sha256)[1]
        assert pr.detected_uncommitted is not None and pr.open_terminal_step < 0
        assert K.EventLedgerV3.summary(K.EventLedgerV3.replay(lp))["terminals_detected_uncommitted"] == 1
        s2, ad2 = TR._session(v, rdir, run_id="t2")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: False, stop_after=1)   # 거절 → 중단, 장치 호출 0
        assert ad2.set_calls == []
        s3, ad3 = TR._session(v, rdir, run_id="t3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        recs = K.EventLedgerV3.replay(lp)
        com = [r for r in recs if r["kind"] == "safety_terminal" and r["sequence_id"] == 1]
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1]
        assert len(com) == 1 and com[0]["recovered_by_runner"] and com[0]["committed"] and end1 and end1[0]["failed"] is True
        assert rep["finalized"] == [1] and rep["done"] == [2] and rep["n_buffer_rebuilt"] == 10 and RN.accepted_trials(recs)[(1, 0)][::2] == ("t1", False)
        # (b) detected 뒤·durable 앞 중단: durable 행도 없다 → 차단(confirm True 여도), 장치 호출 0, sequence 1 재실행 없음
        rdir2 = os.path.join(td, "res2")
        s4, ad4 = TR._session(v, rdir2, run_id="u1")
        ad4.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s4, confirm=lambda m: True, stop_after=1)
        lp2 = s4.ledger.path
        l2 = open(lp2, encoding="utf-8").read().splitlines(); k2 = [json.loads(l)["kind"] for l in l2]
        open(lp2, "w", encoding="utf-8").write("\n".join(l2[:k2.index("safety_terminal")]) + "\n")
        os.remove(os.path.join(rdir2, RN.TRANSITIONS_NAME)); os.remove(os.path.join(rdir2, RN.BUFFER_NAME))
        s5, ad5 = TR._session(v, rdir2, run_id="u2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s5, confirm=lambda m: True, stop_after=1)
        assert "detected 만 기록" in str(e) and ad5.set_calls == []
        assert not any(r["kind"] == "sequence_open" and r["sequence_id"] == 1 and r.get("event_seq", 0) > len(l2) for r in K.EventLedgerV3.replay(lp2))


def test_r3_summary_and_analysis_separate_terminal_kinds():
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EV.EvalAdapter()
        first = [r for r in unseen if r.sequence_id == 1]; order = first[0].pair_order
        ad.safety_at_call = {3 + order.index("G") + 1}                                   # stage1 G: 자세 전도
        orig = ad.measure_reward
        def measure():
            if ad.drive_calls == 3 + order.index("C") + 1:                                # stage1 C: 측방 이탈
                raise LateralDepartureExceeded("lateral_departure", {"max_consecutive_over_limit": 3})
            return orig()
        ad.measure_reward = measure
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, ad)
        recs = K.EventLedgerV3.replay(ledger.path)
        summ = K.EventLedgerV3.summary(recs)
        assert summ["safety_terminals"] == 2 and summ["posture_safety_terminals"] == 1 and summ["lateral_performance_terminals"] == 1
        assert summ["terminals_detected_uncommitted"] == 0
        rep = E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)
        kinds = rep["accounting"]["per_arm_action_failure_kinds"]
        assert list(kinds["G"]) == ["posture"] and list(kinds["C"]) == ["lateral_departure"] and kinds["B"] == {}
        import subprocess
        p = subprocess.run([sys.executable, f"{ROOT}/tools/melon_monitor_v3.py", "--result-dir", td, "--once"], capture_output=True, text=True)
        assert p.returncode == 0 and "자세 1 / 측방 이탈 1" in p.stdout


def test_blocker_a_paired_eval_intent_blocks_without_rerun():
    """Codex 14:43 A: 평가(store=False) terminal 의 detected intent 가 commit 없이 남으면 L0 재실행하지 않고 차단(장치 호출 0)."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td, role="unseen"); v = TR._verify(paths, role="UNSEEN")
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="e1", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        ad.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        try:
            RN.run_paired_eval(s, confirm=lambda m: True, stop_after=1)
        except Exception:                                                        # noqa: BLE001  (모든 팔 terminal → 어떤 형태든 종료)
            pass
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines(); kinds = [json.loads(l)["kind"] for l in lines]
        assert "safety_terminal_detected" in kinds
        i = kinds.index("safety_terminal")                                        # 첫 commit 직전에서 crash
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:i]) + "\n")
        pr = RN.progress_from_ledger(K.EventLedgerV3.replay(lp), schedule_sha256=s.ccfg.schedule_sha256)[1]
        assert pr.detected_uncommitted is not None and pr.detected_uncommitted["store"] is False
        s2, ad2 = TR._session(v, rdir, run_id="e2", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        e = _raises(OperatorConfirmationRequired, RN.run_paired_eval, s2, confirm=lambda m: False, stop_after=1)     # 거절 → 차단
        assert "복구 미확인" in str(e) and ad2.set_calls == []
        recs = K.EventLedgerV3.replay(lp)
        assert sum(1 for r in recs if r["kind"] == "sequence_open" and r["sequence_id"] == 1) == 1     # 재실행 없음
        # 규약(2) 수락: commit 복구(stored=False, recovered) → 해당 팔 실패로 확정 종결, 남은 stage 재실행 없음, 다음 order 로 진행
        s3, ad3 = TR._session(v, rdir, run_id="e3", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        rep = RN.run_paired_eval(s3, confirm=lambda m: True, stop_after=1)
        recs = K.EventLedgerV3.replay(lp)
        com = [r for r in recs if r["kind"] == "safety_terminal" and r["sequence_id"] == 1]
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1]
        assert len(com) == 1 and com[0]["recovered_by_runner"] and com[0]["stored"] is False
        assert rep["finalized"] == [1] and rep["done"] == [2] and end1 and end1[0]["failed"] and end1[0]["arms_failed"] == [com[0]["condition"]]
        assert sum(1 for r in recs if r["kind"] == "sequence_open" and r["sequence_id"] == 1) == 1


def test_blocker_b_failure_recovery_requires_exact_trial_uid_and_stats_preserved():
    """Codex 14:43 B + stats: durable 실패행의 trial_uid 가 intent 와 다르면 복구·finalize 거부(장치 호출 0); lateral intent 의 departure_stats 는 복구 commit 에 그대로."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="t1")
        stats = {"max_consecutive_over_limit": 4, "max_over_duration_s": 0.41, "max_abs_d_lateral_m": 0.77}
        ad.measure_reward = lambda: (_ for _ in ()).throw(LateralDepartureExceeded("lateral_departure: injected", stats))
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines(); kinds = [json.loads(l)["kind"] for l in lines]
        i_com = kinds.index("safety_terminal")
        det = json.loads(lines[kinds.index("safety_terminal_detected")])
        assert det["departure_stats"] == stats and det["terminal_kind"] == "lateral_departure"
        # (1) uid 변조: intent 의 trial_uid 를 999 로 → durable 행(uid 1) 과 불일치 → 차단, 장치 호출 0
        bad = dict(det); bad["trial_uid"] = 999
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:kinds.index("safety_terminal_detected")] + [json.dumps(bad, ensure_ascii=False, sort_keys=True)]) + "\n")
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        s2, ad2 = TR._session(v, rdir, run_id="t2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: True, stop_after=1)
        assert "trial_uid 999" in str(e) and ad2.set_calls == []
        assert not any(r["kind"] == "sequence_end" for r in K.EventLedgerV3.replay(lp))
        # (2) 원래 uid 로 되돌리면 복구 commit 이 stats·kind 를 보존하고 failed=true 종결
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:i_com]) + "\n")
        s3, _ = TR._session(v, rdir, run_id="t3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        recs = K.EventLedgerV3.replay(lp)
        com = [r for r in recs if r["kind"] == "safety_terminal" and r["sequence_id"] == 1][0]
        assert com["recovered_by_runner"] and com["terminal_kind"] == "lateral_departure" and com["departure_stats"] == stats and com["trial_uid"] == det["trial_uid"]
        assert rep["finalized"] == [1] and RN.accepted_trials(recs)[(1, 0)] == ("t1", det["trial_uid"], False) and rep["n_buffer_rebuilt"] == 10
        # (3) 열린(committed) terminal 도 durable uid 가 다르면 종결 거부
        rdir2 = os.path.join(td, "res2")
        s4, ad4 = TR._session(v, rdir2, run_id="u1")
        ad4.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s4, confirm=lambda m: True, stop_after=1)
        lp2 = s4.ledger.path
        l2 = open(lp2, encoding="utf-8").read().splitlines(); open(lp2, "w", encoding="utf-8").write("\n".join(l2[:-2]) + "\n")
        dp = os.path.join(rdir2, RN.TRANSITIONS_NAME)
        rows = [json.loads(l) for l in open(dp, encoding="utf-8").read().splitlines() if l.strip()]
        rows[0]["trial_uid"] = 4242
        open(dp, "w", encoding="utf-8").write("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows) + "\n")
        os.remove(os.path.join(rdir2, RN.BUFFER_NAME))
        s5, ad5 = TR._session(v, rdir2, run_id="u2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s5, confirm=lambda m: True, stop_after=1)
        assert "durable log 에 −50 행이 없다" in str(e) and ad5.set_calls == []


def test_paired_committed_terminal_unclosed_never_reruns():
    """Codex 15:07: 평가 committed terminal(store=False) 뒤 sequence_end 전 crash — 직후든, 다른 팔/stage 가 더 진행된 뒤든 L0 재실행 금지."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td, role="unseen"); v = TR._verify(paths, role="UNSEEN")
        rows1 = [r for r in v.rows if r.sequence_id == 1]; order = rows1[0].pair_order
        for case in ("right_after_commit", "after_more_progress"):
            rdir = os.path.join(td, case)
            s, ad = TR._session(v, rdir, run_id="e1", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
            # stage1 의 C 팔 drive 에서만 자세 전도 → 다른 팔·이후 stage 는 계속 진행되고 order 는 정상 종결된다
            n = {"k": 0}; orig = ad.drive_forward
            def drive():
                n["k"] += 1
                if n["k"] == 3 + order.index("C") + 1:
                    raise EV.SafetyLimitExceeded("roll 9.0 (injected)")
                return orig()
            ad.drive_forward = drive
            RN.run_paired_eval(s, confirm=lambda m: True, stop_after=1)
            lp = s.ledger.path
            lines = open(lp, encoding="utf-8").read().splitlines(); kinds = [json.loads(l)["kind"] for l in lines]
            i_com = kinds.index("safety_terminal")
            assert json.loads(lines[i_com])["stored"] is False
            cut = i_com + 1 if case == "right_after_commit" else kinds.index("sequence_end")      # 직후 / 이후 stage 진행 뒤(종결 직전)
            open(lp, "w", encoding="utf-8").write("\n".join(lines[:cut]) + "\n")
            pr = RN.progress_from_ledger(K.EventLedgerV3.replay(lp), schedule_sha256=s.ccfg.schedule_sha256)[1]
            assert pr.committed_eval_terminal_unclosed is not None and pr.committed_eval_terminal_unclosed["condition"] == "C" and not pr.ended
            s2, ad2 = TR._session(v, rdir, run_id="e2", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
            e = _raises(OperatorConfirmationRequired, RN.run_paired_eval, s2, confirm=lambda m: False, stop_after=1)      # 거절 → 차단
            assert "확정 종결 미확인" in str(e) and ad2.set_calls == []
            recs = K.EventLedgerV3.replay(lp)
            assert sum(1 for r in recs if r["kind"] == "sequence_open" and r["sequence_id"] == 1) == 1
            assert sum(1 for r in recs if r["kind"] == "safety_terminal") == 1
            # 규약(2) 수락: 확정 종결(failed, arms_failed=[C]), 남은 stage 재실행 없음; terminal stage pair_stage 없으면 합성
            n_stage_before = sum(1 for r in recs if r["kind"] == "pair_stage" and r["sequence_id"] == 1)
            s3, ad3 = TR._session(v, rdir, run_id="e3", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
            rep = RN.run_paired_eval(s3, confirm=lambda m: True, stop_after=1)
            recs = K.EventLedgerV3.replay(lp)
            end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1]
            assert rep["finalized"] == [1] and rep["done"] == [2] and end1[0]["failed"] and end1[0]["arms_failed"] == ["C"]
            assert end1[0]["finalize_evidence"]["remaining_stages_not_rerun"] == list(range(2, 9))
            st1 = [r for r in recs if r["kind"] == "pair_stage" and r["sequence_id"] == 1]
            if case == "right_after_commit":
                assert len(st1) == n_stage_before + 1 and st1[-1]["synthesized_by_runner"] and st1[-1]["arms"]["C"]["status"] == "safety_terminal"
                assert all(st1[-1]["arms"][a]["status"] in ("ok", "not_run_after_crash") for a in order if a != "C")
            else:
                assert len(st1) == n_stage_before                                   # 이미 기록된 stage 는 합성하지 않는다
            assert sum(1 for r in recs if r["kind"] == "sequence_open" and r["sequence_id"] == 1) == 1
            stages = E.stages_from_ledger(recs); rep_a = E.analyze_pairs(stages, role="UNSEEN", records=recs)
            assert 1 in rep_a["accounting"]["per_arm_action_failure_orders"]["C"]


def test_dev_abandon_attempt_contract():
    """규약(1): 증거 없는 terminal 시도는 --abandon-attempt(사유) 로만 공식 포기 → attempt_abandoned 기록 → L0 재시작, 과거 채택 절단. 차단 상태 아니면 거부."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="u1")
        ad.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        l2 = open(lp, encoding="utf-8").read().splitlines(); k2 = [json.loads(l)["kind"] for l in l2]
        open(lp, "w", encoding="utf-8").write("\n".join(l2[:k2.index("safety_terminal")]) + "\n")            # intent 만 남음
        os.remove(os.path.join(rdir, RN.TRANSITIONS_NAME)); os.remove(os.path.join(rdir, RN.BUFFER_NAME))       # durable 없음
        # 포기 지시 없음 → 차단 유지
        s2, ad2 = TR._session(v, rdir, run_id="u2")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: True, stop_after=1); assert ad2.set_calls == []
        # 차단 상태 아닌 sequence 포기 → 거부(정상 미시작 2)
        s3, _ = TR._session(v, rdir, run_id="u3")
        _raises(RN.RunnerContractError, RN.run_dev_collection, s3, confirm=lambda m: True, stop_after=1, abandon={2: "실수"})
        _raises(RN.RunnerContractError, RN.run_dev_collection, s3, confirm=lambda m: True, stop_after=1, abandon={99: "없는 seq"})
        # 포기 지시 + 운영자 거절 → 중단
        s4, ad4 = TR._session(v, rdir, run_id="u4")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s4, confirm=lambda m: False, stop_after=1, abandon={1: "증거 없음"}); assert ad4.set_calls == []
        # 포기 지시 + 수락 → attempt_abandoned 기록, L0 재시작, 새 시도만 채택(9), 이전 intent 는 원장에 그대로 남는다
        s5, ad5 = TR._session(v, rdir, run_id="u5")
        rep = RN.run_dev_collection(s5, confirm=lambda m: True, stop_after=1, abandon={1: "terminal 증거 없음 — 운영자 포기"})
        recs = K.EventLedgerV3.replay(lp)
        ab = [r for r in recs if r["kind"] == "attempt_abandoned"]
        assert rep["abandoned"] == [1] and rep["restarted"] == [1] and rep["done"] == [1] and rep["n_buffer_rebuilt"] == 9
        assert len(ab) == 1 and ab[0]["blocked_state"]["state"] == "detected_terminal_without_durable" and ab[0]["reason"].startswith("terminal 증거 없음")
        assert all(uid[0] == "u5" and uid[2] for uid in (RN.accepted_trials(recs)[(1, k)] for k in range(9)))
        assert sum(1 for r in recs if r["kind"] == "safety_terminal_detected") == 1
        # 종결된 sequence 포기 → 거부
        s6, _ = TR._session(v, rdir, run_id="u6")
        _raises(RN.RunnerContractError, RN.run_dev_collection, s6, confirm=lambda m: True, stop_after=1, abandon={1: "다시"})


class _ArmAwareAdapter(EV.EvalAdapter):
    """drive 시점의 offset y 로 팔을 식별해 (팔, 그 팔의 몇 번째 drive) 에 안전 terminal 을 주입. B=anchor, C=anchor−0.002k, G=anchor−0.00071k."""

    def __init__(self, targets):
        super().__init__()
        self.targets = set(targets); self.count = {"B": 0, "G": 0, "C": 0}

    def _arm(self):
        d = -0.028 - self.offset[1]                       # 누적 감소량
        if abs(d) < 1e-9:
            return "B"
        kc = d / 0.002
        return "C" if abs(kc - round(kc)) < 1e-6 else "G"

    def drive_forward(self):
        a = self._arm(); self.count[a] += 1
        self.drive_calls += 1; self.t += 20.0
        if (a, self.count[a]) in self.targets:
            raise EV.SafetyLimitExceeded(f"roll 9.0 (injected {a})")


def _run_eval_until_crash(td, v, targets, cut_kind_index):
    s, ad = TR._session(v, os.path.join(td, "res"), run_id="e1", adapter=_ArmAwareAdapter(targets),
                        policy=lambda st: -0.002, policies={"G": lambda st: -0.00071})
    RN.run_paired_eval(s, confirm=lambda m: True, stop_after=1)
    lp = s.ledger.path
    lines = open(lp, encoding="utf-8").read().splitlines(); kinds = [json.loads(l)["kind"] for l in lines]
    cut = cut_kind_index(kinds)
    open(lp, "w", encoding="utf-8").write("\n".join(lines[:cut]) + "\n")
    return s, lp


def test_multi_terminal_recovery_same_stage_and_different_stages():
    """Codex 16:10 R1: order 안 복수 terminal(같은 stage / 다른 stage) 뒤 crash → 모든 실패 팔 보존(합성 pair_stage·arms_failed·분석 일치)."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td, role="unseen"); v = TR._verify(paths, role="UNSEEN")
        rows1 = [r for r in v.rows if r.sequence_id == 1]; order = rows1[0].pair_order
        # (a) 같은 stage(1) 에서 G 와 C 가 차례로 terminal → 두 번째 commit 직후(pair_stage 전) crash
        s, lp = _run_eval_until_crash(td, v, {("G", 2), ("C", 2)},
                                      lambda kinds: [i for i, k in enumerate(kinds) if k == "safety_terminal"][1] + 1)
        recs = K.EventLedgerV3.replay(lp)
        assert [r["condition"] for r in recs if r["kind"] == "safety_terminal"] in (["G", "C"], ["C", "G"])
        pr = RN.progress_from_ledger(recs, schedule_sha256=s.ccfg.schedule_sha256)[1]
        assert {t["condition"] for t in pr.eval_terminals_unclosed} == {"G", "C"}
        s2, ad2 = TR._session(v, os.path.join(td, "res"), run_id="e2", policy=lambda st: -0.002, policies={"G": lambda st: -0.00071})
        rep = RN.run_paired_eval(s2, confirm=lambda m: True, stop_after=1)
        recs = K.EventLedgerV3.replay(lp)
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1][0]
        st1 = [r for r in recs if r["kind"] == "pair_stage" and r["sequence_id"] == 1 and r["step_idx"] == 1][0]
        assert rep["finalized"] == [1] and end1["arms_failed"] == ["C", "G"] and st1["synthesized_by_runner"]
        assert st1["arms"]["G"]["status"] == "safety_terminal" and st1["arms"]["C"]["status"] == "safety_terminal"
        assert st1["arms"]["B"]["status"] in ("ok", "not_run_after_crash")
        rep_a = E.analyze_pairs(E.stages_from_ledger(recs), role="UNSEEN", records=recs)
        acc = rep_a["accounting"]
        assert acc["per_arm_action_failure_orders"]["G"] == [1] and acc["per_arm_action_failure_orders"]["C"] == [1]
        assert set(acc["per_arm_action_failure_kinds"]["G"]) == {"posture"} and set(acc["per_arm_action_failure_kinds"]["C"]) == {"posture"}
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td, role="unseen"); v = TR._verify(paths, role="UNSEEN")
        # (b) G 는 stage 1 에서 terminal(pair_stage 기록됨), C 는 stage 3 에서 terminal → 그 commit 직후 crash
        s, lp = _run_eval_until_crash(td, v, {("G", 2), ("C", 4)},
                                      lambda kinds: [i for i, k in enumerate(kinds) if k == "safety_terminal"][1] + 1)
        recs = K.EventLedgerV3.replay(lp)
        terms = [(r["condition"], r["step_idx"]) for r in recs if r["kind"] == "safety_terminal"]
        assert terms == [("G", 1), ("C", 3)]
        assert any(r["kind"] == "pair_stage" and r["sequence_id"] == 1 and r["step_idx"] == 1 for r in recs)
        s2, _ = TR._session(v, os.path.join(td, "res"), run_id="e2", policy=lambda st: -0.002, policies={"G": lambda st: -0.00071})
        rep = RN.run_paired_eval(s2, confirm=lambda m: True, stop_after=1)
        recs = K.EventLedgerV3.replay(lp)
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1][0]
        st3 = [r for r in recs if r["kind"] == "pair_stage" and r["sequence_id"] == 1 and r["step_idx"] == 3]
        assert end1["arms_failed"] == ["C", "G"] and end1["finalize_evidence"]["synthesized_stages"] == [3] and end1["finalize_evidence"]["remaining_stages_not_rerun"] == list(range(4, 9))
        assert len(st3) == 1 and st3[0]["arms"]["C"]["status"] == "safety_terminal" and st3[0]["arms"]["G"]["status"] == "structurally_unavailable"
        assert sum(1 for r in recs if r["kind"] == "pair_stage" and r["sequence_id"] == 1 and r.get("synthesized_by_runner")) == 1
        rep_a = E.analyze_pairs(E.stages_from_ledger(recs), role="UNSEEN", records=recs)
        assert rep_a["accounting"]["per_arm_action_failure_orders"] == {"B": [], "G": [1], "C": [1]} or \
               {k: v for k, v in rep_a["accounting"]["per_arm_action_failure_orders"].items() if k != "B"} == {"G": [1], "C": [1]}


def test_cli_abandon_attempt_validated_before_anything():
    """Codex 16:10 R2: --abandon-attempt 구문·정수·빈 사유·role 은 ROS/result-dir 생성 전에 rc=3."""
    import subprocess
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        sha = __import__("payload_rl.melon_registry_v3", fromlist=["x"]).sha256_file(paths["schedule"])
        base = [sys.executable, f"{ROOT}/tools/run_melon_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
                "--role", "dev", "--schedule", paths["schedule"], "--schedule-manifest", paths["manifest"], "--schedule-sha256", sha,
                "--result-dir", os.path.join(td, "never"), "--run-id", "dry", "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--dry-run"]
        for bad in ("abc:사유", "1", "1:", "1:   ", "-1:사유", "0:x"):
            p = subprocess.run(base + [f"--abandon-attempt={bad}"], capture_output=True, text=True)      # '=' 형식: '-1:…' 도 값으로 전달
            assert p.returncode == 3 and "abandon-attempt" in p.stderr and "Traceback" not in p.stderr, (bad, p.returncode, p.stderr[-200:])
        p = subprocess.run(base + ["--abandon-attempt", "1:a", "--abandon-attempt", "1:b"], capture_output=True, text=True)
        assert p.returncode == 3 and "중복" in p.stderr
        p = subprocess.run(base + ["--abandon-attempt", "1:증거 없음"], capture_output=True, text=True)
        assert p.returncode == 0 and json.loads(p.stdout)["abandon_attempt"] == {"1": "증거 없음"}, p.stderr
        assert not os.path.exists(os.path.join(td, "never"))
        up = [a if a != "dev" else "unseen" for a in base]
        p = subprocess.run(up + ["--abandon-attempt", "1:x"], capture_output=True, text=True)
        assert p.returncode == 3 and "DEV" in p.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
