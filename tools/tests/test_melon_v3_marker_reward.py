#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 (Codex 15:32/15:48 반영): RewardSpec 파라미터화(기본값 없음·failing-first), Marker 공급 소스 적대 테스트
(no-sample/stale/duplicate/throttle/busy/grace/wrong-frame 전환), parity 비교(exact+tolerance), PendingJournalV3 schema 분리,
분석기 보조 산출(full-run RMS·C trajectory), 단일 provenance chain E2E. 합성 fixture·stub detector."""
import json
import os
import sys
import tempfile
import threading

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import test_melon_v3_runtime as RT                                # noqa: E402
from melon_v3_fixtures import synthetic_config_dict               # noqa: E402
from payload_rl import melon_collect_v3 as K                      # noqa: E402
from payload_rl import melon_config_v3 as C                       # noqa: E402
from payload_rl import melon_eval_v3 as E                         # noqa: E402
from payload_rl import melon_marker_source_v3 as MS               # noqa: E402
from payload_rl import melon_sequence_v3 as S                     # noqa: E402
from payload_rl.melon_pending import PendingJournal, PendingJournalError, PendingRecord  # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


# ── RewardSpec ────────────────────────────────────────────────────────────────
def test_reward_spec_no_default_and_kinds():
    _raises(ValueError, K.RewardSpec, "unknown")
    _raises(ValueError, K.RewardSpec.from_config_dict, {"kind": None})
    _raises(ValueError, K.RewardSpec, "legacy", alpha=14.0)            # 계수 누락
    ba, r2 = K.RewardSpec("bias_abs"), K.RewardSpec("rms2")
    lg = K.RewardSpec("legacy", alpha=14.0, beta=0.5, soft_rms_m=0.25, boundary_coeff=100.0)
    assert ba.compute(0.05, -0.02, 0.01) == -0.02 and abs(r2.compute(0.05, -0.02, 0.01) - (-0.0025)) < 1e-12
    assert abs(lg.compute(0.05, -0.02, 0.01) - (-14 * 0.0025 - 0.5 * 0.01)) < 1e-12
    assert abs(lg.compute(0.30, 0.0, 0.0) - (-14 * 0.09 - 100 * 0.05 ** 2)) < 1e-9   # soft boundary 초과
    _raises(ValueError, ba.compute, float("nan"), 0.0, 0.0)              # 비유한 → 대체값 없이 예외
    assert "bias=0 root" in lg.manifest()["note"]
    # collector 는 reward_spec 없이는 생성 불가; v2 journal 도 거부
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    with tempfile.TemporaryDirectory() as td:
        from payload_rl import melon_features_v3 as F
        from payload_rl.melon_buffer import MelonReplayBufferV2
        led = K.EventLedgerV3(os.path.join(td, K.LEDGER_NAME))
        _raises(ValueError, K.MelonCollectorV3, RT.FakeAdapter(), ccfg, F.fallback_spec(), MelonReplayBufferV2(3, ""),
                K.PendingJournalV3(td), led)
        _raises(ValueError, K.MelonCollectorV3, RT.FakeAdapter(), ccfg, F.fallback_spec(), MelonReplayBufferV2(3, ""),
                PendingJournal(td), led, reward_spec=r2)
    # 실제 yaml: 사용자 결정(2026-09-08 "reward는 legacy 사용", .agents/decisions/20260908_165400_…) → legacy + 고정무게 계수 4개 계승.
    # 코드 기본값이 아니라 결정 기록으로 채운 값임을 확인한다 (다른 kind·빈 계수는 여전히 거부).
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    rs = real.reward_spec_dict()
    assert rs["kind"] == "legacy" and (rs["alpha"], rs["beta"], rs["soft_rms_m"], rs["boundary_coeff"]) == (14.0, 0.5, 0.25, 100.0)
    assert not real.ready_report().ready                                   # 나머지 physical 은 여전히 비어 있다(READY=NO)


def test_reward_kinds_parameterized_through_collector():
    """같은 측정(rms, bias) 에 대해 kind 별 reward 가 식대로 저장되는지 — 사용자 선택 주입 지점."""
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    for kind, expect in (("bias_abs", lambda rms, b, dy: -abs(b)), ("rms2", lambda rms, b, dy: -rms ** 2),
                         ("legacy", lambda rms, b, dy: -14 * rms ** 2 - 0.5 * abs(dy) - 100 * max(0.0, rms - 0.25) ** 2)):
        with tempfile.TemporaryDirectory() as td:
            from payload_rl import melon_features_v3 as F
            from payload_rl.melon_buffer import MelonReplayBufferV2
            spec = K.RewardSpec(kind, alpha=14.0, beta=0.5, soft_rms_m=0.25, boundary_coeff=100.0)
            ad = RT.FakeAdapter()
            col = K.MelonCollectorV3(ad, ccfg, F.fallback_spec(), MelonReplayBufferV2(3, ccfg.schedule_sha256),
                                     K.PendingJournalV3(td), K.EventLedgerV3(os.path.join(td, K.LEDGER_NAME)), reward_spec=spec)
            fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
            RT.ack_l0(col, rows)
            rep = col.run_step(fsm, rows[0], rows[1])
            rms, b, _ = ad.reward_fn(rep.post_y)
            assert abs(rep.reward - expect(rms, b, rep.delta_y)) < 1e-9, (kind, rep.reward)
            tr = [r for r in K.EventLedgerV3.replay(col.ledger.path) if r["kind"] == "trial_result"][0]
            assert tr["reward_kind"] == kind and abs(tr["d_lat_rms_m"] - rms) < 1e-12 and tr["n_used"] == 28
    # 프레임 부족·비유한 → 외생 측정 실패 (미소비), 대체 reward 없음
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); ad.reward_fn = lambda y: (0.05, 0.01, 5)
        col, buffer, ledger = RT._collector(td, ccfg, ad)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        RT.ack_l0(col, rows)
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        ad.reward_fn = lambda y: (float("nan"), 0.01, 28)
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert fsm.consumed_steps == 0 and len(buffer) == 0
        assert K.EventLedgerV3.summary(K.EventLedgerV3.replay(ledger.path))["exogenous_censors"] == 2


# ── PendingJournalV3 ─────────────────────────────────────────────────────────
def _rec():
    return PendingRecord(sequence_id=1, step_idx=0, schedule_sha256="a" * 64, pre_y=-0.028, post_y=-0.03,
                         behavior_target_y=-0.03, policy_action_delta_y=-0.002, reward=-0.01, raw_reward=-0.01, d_lateral=0.0,
                         raw_state=[0.0] * 35, selected_policy_state=[0.0] * 3, physical_delta_3d=[0, -0.002, 0], trial_uid=1)


def test_pending_v3_schema_separation():
    with tempfile.TemporaryDirectory() as td:
        j3 = K.PendingJournalV3(td)
        j3.write(_rec())
        raw = json.load(open(j3.path))
        assert raw["schema"] == K.PENDING_SCHEMA_V3
        assert j3.read().step_idx == 0
        _raises(PendingJournalError, PendingJournal(td).read)              # v2 코드는 v3 파일을 거부(v2 무수정)
        j3.clear()
        PendingJournal(td).write(_rec())                                   # v2 파일을 v3 경로에 두면
        _raises(PendingJournalError, j3.read)                              # v3 는 거부
        _raises(PendingJournalError, j3.inspect_for_resume, schedule_sha256="a" * 64, expected_sequence_id=1,
                expected_step_idx=0, carried_y=-0.03)


# ── Marker 공급 소스 ─────────────────────────────────────────────────────────
class StubTracker:
    def __init__(self):
        self.poses, self.missed = [], []

    def feed_pose(self, R, t, stamp):
        self.poses.append((np.asarray(R), np.asarray(t), stamp))

    def feed_missed(self, stamp):
        self.missed.append(stamp)


class StubDetector:
    def __init__(self, plan):
        self.plan = list(plan)            # 각 호출의 반환: None(미검출) 또는 (tag_id, t)
        self.calls = 0
        self.hold = threading.Event()
        self.block = False

    def detect(self, gray, camera_params, tag_size):
        self.calls += 1
        if self.block:
            self.hold.wait(0.2)
        item = self.plan.pop(0) if self.plan else None
        if item is None:
            return []
        tag, t = item
        return [MS.Detection(tag, np.eye(3), np.asarray(t, float), 40.0, 1e-4)]


def test_marker_source_adversarial():
    th = MS.MarkerSourceThresholds(marker_stale_s=0.9, grace_lost_frames=2, detect_hz_max=10.0)
    _raises(MS.MarkerSourceError, MS.MarkerSourceThresholds, None)
    _raises(MS.MarkerSourceError, MS.MarkerSourceThresholds, 0.0)
    tr = StubTracker()
    det = StubDetector([(0, [0.1, -0.2, 4.0]), None, None, None, (0, [0.1, -0.2, 3.9])])
    src = MS.MelonMarkerSourceV3(tr, det, th)
    gray = np.zeros((1080, 1920), np.uint8)
    assert src.freshness(now=0.0) == (False, "marker_no_sample")
    assert src.on_gray(gray, 1.00) == "detected" and len(tr.poses) == 1
    assert src.on_gray(gray, 1.00) == "dropped_duplicate"                    # 같은 stamp
    assert src.on_gray(gray, 1.05) == "dropped_throttle"                     # 10 Hz 상한
    assert src.on_gray(gray, 1.30) == "missed" and src.consec_lost == 1
    assert src.freshness(now=1.30)[0]                                        # grace 안
    assert src.on_gray(gray, 1.60) == "missed" and src.on_gray(gray, 1.90) == "missed"
    ok, why = src.freshness(now=1.95); assert not ok and why.startswith("marker_lost")
    assert src.on_gray(gray, 2.20) == "detected" and src.consec_lost == 0 and src.freshness(now=2.3)[0]
    ok, why = src.freshness(now=3.5); assert not ok and why.startswith("marker_stale")
    _raises(MS.MarkerSourceError, src.require_fresh, 3.5)
    assert len(tr.missed) == 3 and src.records[-1]["tag_id"] == 0
    # 동시 진입: lock 잡힌 동안 들어온 프레임은 버린다
    det2 = StubDetector([(0, [0, 0, 4.0]), (0, [0, 0, 4.0])]); det2.block = True
    src2 = MS.MelonMarkerSourceV3(StubTracker(), det2, th)
    out = {}
    t1 = threading.Thread(target=lambda: out.setdefault("a", src2.on_gray(gray, 10.0)))
    t1.start(); import time; time.sleep(0.05)
    out["b"] = src2.on_gray(gray, 10.5)
    det2.hold.set(); t1.join()
    assert out["b"] == "dropped_busy" and out["a"] == "detected"
    # gray 변환: bgra8 raw → (h,w)
    g = MS.raw_image_to_gray("bgra8", 2, 3, 12, bytes(range(24)))
    assert g.shape == (2, 3) and MS.raw_image_to_gray("yuv422", 2, 3, 6, b"\x00" * 12) is None
    assert MS.resolve_camera_params(1920, 1080)[0] == 1133.28 and MS.resolve_camera_params(960, 540)[0] == 1133.28 / 2
    m = src.manifest()
    assert m["detector"]["nthreads"] == 1 and m["pinned_modules_imported"] is False and m["viz_topic_not_authoritative"]
    # parity 비교: exact 와 tolerance 를 둘 다 낸다
    a = [{"tag_id": 0, "pose_t": [0.1, 0.2, 4.0], "pose_R": np.eye(3).tolist()}]
    b = [{"tag_id": 0, "pose_t": [0.1, 0.2, 4.0 + 1e-9], "pose_R": np.eye(3).tolist()}]
    cmp = MS.compare_detections(a, b, atol_t=1e-6)
    assert cmp["exact_equal"] == 0 and cmp["within_tolerance"] == 1 and cmp["tag_id_mismatch"] == 0


def test_wrong_frame_reference_before_forward_with_real_tracker():
    """pin marker_tracker(import-only) 실물 tracker: 기준선 없이 forward 지표 요청 → 측정 실패(대체값 없음)."""
    from payload_rl.melon_ros_adapter_v3 import MarkerRewardSource
    src = MarkerRewardSource(min_frames_forward=14, max_d_lateral_m=0.5, lateral_departure_frames=3, lateral_departure_s=0.3, detection_gap_reset_s=0.9)
    src.begin_trial(1)
    assert src.reference_ready() is False                                    # 프레임 0 → 기준선 불가
    src.begin_forward(0)
    _raises(RuntimeError, src.finish_forward)                                # n_used 0 → 예외 (−|bias| 없음)


# ── 분석기 보조 산출 ─────────────────────────────────────────────────────────
def test_analyzer_secondary_rms_and_c_trajectory():
    import test_melon_v3_eval as EV
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, EV.EvalAdapter())
        recs = K.EventLedgerV3.replay(ledger.path)
        rep = E.analyze_pairs(E.stages_from_ledger(recs), role="UNSEEN", records=recs)
        sec = rep["secondary_full_run_rms"]
        assert sec["available"] and sec["n_pairs"] == 4 and "RMS" in sec["estimand"]
        traj = rep["c_action_trajectory"]
        assert len(traj) == 4 * 9 and all(r["source"] == "policy" for r in traj)
        rep2 = E.analyze_pairs(E.stages_from_ledger(recs), role="UNSEEN")
        assert rep2["c_action_trajectory"]["available"] is False


# ── 단일 provenance chain E2E ──────────────────────────────────────────────
def test_single_provenance_chain_end_to_end():
    from payload_rl import melon_features_v3 as F
    from payload_rl import melon_policy1d_v3 as P
    from payload_rl import melon_train_v3 as T
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    with tempfile.TemporaryDirectory() as td:
        sched_sha = S.schedule_sha256(dev)
        prov = {"config_sha256": cfg.sha256, "registry_sha256": split.registry_sha256,
                "split_sha256": split.manifest()["split_sha256"], "schedule_sha256": sched_sha}
        ccfg2 = K.CollectionConfigV3(**{**ccfg.__dict__, "provenance": prov})
        ad = RT.FakeAdapter(); ad.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2, 28)
        col, buffer, ledger = RT._collector(os.path.join(td, "c") if os.makedirs(os.path.join(td, "c")) is None else "", ccfg2, ad)
        col.open_session(run_id="chain", role="DEV", n_rows=72)
        for sid in range(1, 9):
            col.run_sequence([r for r in dev if r.sequence_id == sid])
        col.close_session(complete=True)
        hdr = K.EventLedgerV3.replay(ledger.path)[0]
        assert hdr["provenance"] == prov and hdr["schedule_sha256"] == sched_sha and hdr["reward"]["kind"] == "rms2"
        bpath = os.path.join(td, "buf.npz")
        buffer.save(bpath, extra_manifest={"schedule_sha256": sched_sha, "provenance": prov})
        buf, meta, data = T.load_v3_buffer(bpath)
        assert meta["schedule_sha256"] == sched_sha and meta["provenance"] == prov
        assert all(md["reward_kind"] == "rms2" for md in meta["metadata"])
        out = os.path.join(td, "train"); os.makedirs(out)
        design = dict(synthetic_config_dict()["design"], steps=5, hidden=16, batch_size=16)
        rep = T.full_report(data, buf, meta, spec=F.fallback_spec(), design=design, delta_y_limit=0.02,
                            dataset_sha256=T.sha256_file(bpath), schedule_sha256=sched_sha, out_dir=out, quick=True)
        em = rep["final_adaptive_c"]
        assert em["dataset_sha256"] == T.sha256_file(bpath) and em["schedule_sha256"] == sched_sha
        ens, em2 = P.load_ensemble(os.path.join(out, "c_median_ensemble_manifest.json"))
        assert em2["dataset_sha256"] == em["dataset_sha256"]
        # 평가 세션 header 가 같은 provenance 를 잇고, 분석 산출이 ledger hash 를 박는다
        unseen = S.build_unseen_schedule(reg, split, sc, row_seed=11)
        prov_eval = dict(prov, ensemble_dataset_sha256=em2["dataset_sha256"], schedule_sha256=S.schedule_sha256(unseen))
        ccfg_tu = K.CollectionConfigV3(**{**ccfg.__dict__, "schedule_sha256": S.schedule_sha256(unseen), "provenance": prov_eval})
        os.makedirs(os.path.join(td, "e"))
        norm_mean, norm_std = np.asarray(em2["normalization"]["mean"], np.float32), np.asarray(em2["normalization"]["std"], np.float32)
        col2, buf2, led2 = RT._collector(os.path.join(td, "e"), ccfg_tu, RT.FakeAdapter(),
                                         policy=lambda s: ens.delta_y((np.asarray(s, np.float32) - norm_mean) / norm_std),
                                         policies={"G": lambda st: -0.001})
        col2.open_session(run_id="chain_unseen", role="UNSEEN", n_rows=len(unseen))
        ev = E.PairedEvaluatorV3(col2)
        ev.run_order([r for r in unseen if r.sequence_id == 1])
        col2.close_session(complete=True)
        recs = K.EventLedgerV3.replay(led2.path)
        assert recs[0]["provenance"]["ensemble_dataset_sha256"] == em["dataset_sha256"]
        a = E.analyze_pairs(E.stages_from_ledger(recs), role="UNSEEN", records=recs)
        assert a["accounting"]["n_orders"] == 1 and len(a["c_action_trajectory"]) == 9


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 marker/reward" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
