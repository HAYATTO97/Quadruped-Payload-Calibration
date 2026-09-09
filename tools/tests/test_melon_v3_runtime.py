#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 단계 2: feature 금지·loader 거부, FSM v3 범위(clip 금지·미소비), 원장 연속성/재생, collector 회계
(정상/외생/set-param/discard/안전 terminal/pending crash/fresh 관측/IMU 게이트), B/C chain 분리, 안전 모니터·로거,
모니터 렌더, 런처 --check 무쓰기·READY=NO exit 2. 가짜 어댑터만 사용."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from melon_v3_fixtures import synthetic_config_dict, synthetic_registry_dict  # noqa: E402
from payload_rl import melon_config_v3 as C          # noqa: E402
from payload_rl import melon_registry_v3 as R        # noqa: E402
from payload_rl import melon_sequence_v3 as S        # noqa: E402
from payload_rl import melon_features_v3 as F        # noqa: E402
from payload_rl import melon_collect_v3 as K         # noqa: E402
from payload_rl import melon_ros_adapter_v3 as A     # noqa: E402
from payload_rl.melon_buffer import DurableTransitionLog, MelonReplayBufferV2  # noqa: E402
from payload_rl.melon_collect_v2 import OperatorDiscard, PendingCompletionRequired, SafetyLimitExceeded  # noqa: E402
from payload_rl.melon_pending import PendingJournal  # noqa: E402
from payload_rl.melon_sequence_fsm import FsmContractError, OperatorConfirmationRequired  # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


# ── 공용 ──────────────────────────────────────────────────────────────────────
def _ctx():
    cfg = C.config_from_dict(synthetic_config_dict())
    p = cfg.raw["physical"]
    bounds = S.ResidualBoundsV3(p["delta_y_limit"], p["absolute_y_min"], p["absolute_y_max"])
    sc = S.ScheduleConfig(anchor_y=p["fixed_b_anchor_y"], behavior_grid=tuple(p["behavior_target_y_grid"]), bounds=bounds,
                          base_true_mass_kg=p["logging_base_true_mass_kg"], max_melon_count=p["max_melon_count"],
                          max_added_mass_kg=p["max_added_mass_kg"], max_total_logged_mass_kg=p["max_total_logged_mass_kg"],
                          arms=tuple(cfg.design["arms"]))
    reg = R.parse_registry_v3(synthetic_registry_dict())
    split = R.split_stratified(reg, cfg.design["split_seed"])
    dev = S.build_dev_schedule(reg, split, sc, order_seed=1, target_seed=2)
    ccfg = K.CollectionConfigV3(bounds=bounds, anchor_y=p["fixed_b_anchor_y"], fixed_offset_x=0.0, fixed_declared_mass_kg=8.0,
                                safe_return_neutral_y=p["fixed_b_anchor_y"], schedule_sha256=S.schedule_sha256(dev),
                                hard_abort_roll_deg=p["hard_abort_roll_deg"], hard_abort_pitch_deg=p["hard_abort_pitch_deg"],
                                imu_stale_s=p["imu_stale_s"], min_marker_frames_forward=p["min_marker_frames_forward"],
                                marker_stale_s=p["marker_stale_s"], max_d_lateral_m=p["max_d_lateral_m"],
                                lateral_departure_consecutive_frames=p["lateral_departure_consecutive_frames"],
                                lateral_departure_min_duration_s=p["lateral_departure_min_duration_s"],
                                provenance={"config": cfg.sha256, "registry_sha256": split.registry_sha256,
                                            "split_sha256": split.manifest()["split_sha256"]})
    return cfg, sc, reg, split, dev, ccfg


class FakeAdapter:
    """결정론적 가짜 로봇. 실패 주입 훅 제공."""

    def __init__(self):
        self.t = 100.0
        self.offset = (0.0, 0.0, 8.0)
        self.set_calls = []
        self.fail_set_param_once = False
        self.raise_on_drive = None          # 예외 인스턴스
        self.imu = (0.5, 1.0, 0.0)          # roll, pitch, age
        self.confirm_answer = True
        self.melon_prompts = []
        self.obs_stamp_offset = 0.0         # 음수면 stale 관측 시뮬레이션
        # (rms_m, signed_bias_m, n_used): 영점 -0.03 근처, rms 는 |bias| 보다 약간 크게
        self.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2, 28)

    def now(self):
        self.t += 0.01
        return self.t

    def set_offset(self, x, y, m):
        if self.fail_set_param_once:
            self.fail_set_param_once = False
            raise RuntimeError("set_param timeout")
        self.set_calls.append((x, y, m))
        self.offset = (x, y, m)

    def wait_settled(self):
        self.t += 0.5

    def observe_raw_state(self):
        raw = np.zeros(35, dtype=np.float32)
        raw[0], raw[1] = 0.3, 1.2
        raw[29], raw[30], raw[31] = self.offset
        self._last_obs = self.t + self.obs_stamp_offset
        return raw

    def observation_stamp(self):
        return self._last_obs

    def imu_snapshot(self):
        return self.imu

    def drive_forward(self):
        self.t += 20.0
        if self.raise_on_drive is not None:
            exc, self.raise_on_drive = self.raise_on_drive, None
            raise exc

    def measure_reward(self):
        return self.reward_fn(self.offset[1])

    def prompt_load_input(self, request):
        """운영자 입력 시뮬레이션: 기본은 기대 코드(두 자리) 를 그대로 입력. override 로 오입력/EOF/인터럽트 주입."""
        self.load_requests = getattr(self, "load_requests", []) + [request]
        self.melon_prompts.append((request.melon_id, request.cumulative_melon_ids))
        ov = getattr(self, "load_input_override", None)
        if isinstance(ov, BaseException):
            raise ov
        return request.expected_code if ov is None else ov

    def confirm(self, msg):
        return self.confirm_answer

    # trial lifecycle (프로토콜) — 순서 감사용
    def begin_trial(self, sequence_id, step_idx, condition, trial_uid):
        assert getattr(self, "active", None) is None, "trial 중첩"
        self.active = (sequence_id, step_idx, condition, trial_uid)
        self.lifecycle = getattr(self, "lifecycle", []) + [f"begin:{sequence_id}/{step_idx}/{condition}/{trial_uid}"]

    def abort_trial(self, reason=""):
        if getattr(self, "active", None) is None:
            return
        self.active = None
        self.lifecycle.append(f"abort:{reason.split(':')[0]}")

    def finish_trial(self):
        if getattr(self, "active", None) is None:
            return
        self.active = None
        self.lifecycle.append("finish")


def _collector(td, ccfg, adapter=None, policy=None, policies=None):
    spec = F.fallback_spec()
    buffer = MelonReplayBufferV2(spec.dim, ccfg.schedule_sha256)
    journal = K.PendingJournalV3(td)
    ledger = K.EventLedgerV3(os.path.join(td, K.LEDGER_NAME))
    durable = DurableTransitionLog(os.path.join(td, "transitions.jsonl"))
    reward_spec = K.RewardSpec.from_config_dict(synthetic_config_dict()["design"]["reward"])   # 합성 선택(rms2)
    return K.MelonCollectorV3(adapter or FakeAdapter(), ccfg, spec, buffer, journal, ledger, durable, policy=policy,
                              reward_spec=reward_spec, policies=policies), buffer, ledger


# ── features ───────────────────────────────────────────────────────────────────
def test_features_forbidden_and_loader_rejects():
    assert F.is_forbidden_key("d_lateral_raw") and F.is_forbidden_key("marker_distance") and F.is_forbidden_key("spatial_bin")
    assert F.is_forbidden_key("true_mass_kg") and F.is_forbidden_key("cumulative_melon_ids") and F.is_forbidden_key("step_idx")
    assert F.is_forbidden_key("reward") and F.is_forbidden_key("sequence_done") and F.is_forbidden_key("panel_id")
    assert not F.is_forbidden_key("roll_deg") and not F.is_forbidden_key("carried_y") and not F.is_forbidden_key("jv_3")
    fb = F.fallback_spec()
    assert fb.fallback_used and fb.indices == (0, 1, 30) and fb.dim == 3
    _raises(F.FeatureSpecV3Error, F.FeatureSpecV3, indices=(0, 1), names=("roll_deg", "pitch_deg"), source="fallback", fallback_used=True)
    _raises(F.FeatureSpecV3Error, F.FeatureSpecV3, indices=(0, 30, 31), names=("roll_deg", "carried_y", "mass"), source="fallback", fallback_used=True)
    _raises(F.FeatureSpecV3Error, F.FeatureSpecV3, indices=(0, 30), names=("d_lateral", "carried_y"), source="fallback", fallback_used=True)
    good = {"features": fb.meta()}
    assert F.assert_actor_manifest_clean(good).dim == 3
    bad = {"features": dict(fb.meta(), feature_names=["roll_deg", "marker_distance", "carried_y"])}
    _raises(F.FeatureSpecV3Error, F.assert_actor_manifest_clean, bad)
    bad2 = {"features": dict(fb.meta(), feature_indices=[0, 31, 30])}
    _raises(F.FeatureSpecV3Error, F.assert_actor_manifest_clean, bad2)
    _raises(F.FeatureSpecV3Error, F.assert_actor_manifest_clean, {})
    _raises(F.FeatureSpecV3Error, F.assert_policy_input_clean, {"roll_deg": 1.0, "added_mass_g": 300})
    # G2-v3: D10 전용·통과 필수
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "g2.json")
        base = {"schema": F.G2_SCHEMA_V3, "dev_only": True, "passed": True,
                "effects": [1.0] * 2 + [0.0] * 27, "stable_signs": [8] * 2 + [0] * 27}
        json.dump(base, open(p, "w"))
        sp = F.spec_from_g2_v3(p)
        assert sp.indices == (0, 1, 30) and not sp.fallback_used
        json.dump(dict(base, dev_only=False), open(p, "w")); _raises(F.FeatureSpecV3Error, F.spec_from_g2_v3, p)
        json.dump(dict(base, passed=False), open(p, "w")); _raises(F.FeatureSpecV3Error, F.spec_from_g2_v3, p)


# ── FSM v3 범위 ────────────────────────────────────────────────────────────────
def test_fsm_v3_rejects_out_of_bounds_without_clip_or_consumption():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger = _collector(td, ccfg)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        fsm.apply_carried(); fsm.mark_settled(); fsm.observe()
        before = fsm.carried_y
        _raises(K.ActionRejected, fsm.apply_policy_delta, +0.05)       # 절대 상한 0.0 초과
        _raises(K.ActionRejected, fsm.apply_policy_delta, -0.03)       # |delta| > 0.02
        assert fsm.carried_y == before and fsm.consumed_steps == 0 and fsm.phase.value == "OBSERVE"
        post, phys = fsm.apply_policy_delta(-0.01)
        assert abs(post - (before - 0.01)) < 1e-12 and phys == (0.0, -0.01, 0.0)


# ── 원장 ───────────────────────────────────────────────────────────────────────
def test_ledger_contiguity_and_replay_rejects_gap():
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, K.LEDGER_NAME)
        led = K.EventLedgerV3(p)
        led.append("session_header", run_id="r", role="DEV", n_rows=1)
        led.append("step_open", role="DEV", sequence_id=1, step_idx=0, condition="BEHAVIOR", carried_y=0.0,
                   required_melons=[], n_required=0, added_melon_id="", logged_total_mass_kg=9.0)
        _raises(K.LedgerError, led.append, "not_a_kind")
        recs = K.EventLedgerV3.replay(p)
        assert [r["event_seq"] for r in recs] == [1, 2]
        led2 = K.EventLedgerV3(p)                       # 재개: seq 이어받기
        led2.append("session_end", complete=False, n_reports=0, n_buffer=0)
        assert [r["event_seq"] for r in K.EventLedgerV3.replay(p)] == [1, 2, 3]
        with open(p, "a") as fh:
            fh.write(json.dumps({"schema": K.LEDGER_SCHEMA, "event_seq": 9, "kind": "step_open", "ts": 0}) + "\n")
        _raises(K.LedgerError, K.EventLedgerV3.replay, p)


# ── collector 회계 ─────────────────────────────────────────────────────────────

def ack_l0(col, rows):
    """직접 run_step 을 부르는 테스트용: 세션이 없으면 열고 L0(빈 바구니, 00) ACK 를 받는다 — 실행 진입 게이트(R1) 계약."""
    if not col.run_id:
        col.open_session(run_id="test", role=rows[0].role, n_rows=len(rows))
    return col.request_load_ack(rows[0], kind="l0")

def _seq_rows(dev, sid=1):
    return [r for r in dev if r.sequence_id == sid]


def test_collector_full_sequence_stores_9_and_prompts_melons():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger = _collector(td, ccfg)
        col.open_session(run_id="t", role="DEV", n_rows=72)
        rows = _seq_rows(dev)
        reps = col.run_sequence(rows)
        col.close_session(complete=True)
        assert len(reps) == 9 and len(buffer) == 9 and reps[-1].outcome.terminal
        assert sum(1 for r in buffer.rows if r.sequence_done) == 1
        # 적재 확인 요청: L0("" → 00) + step 1..8 의 added id 가 순서대로
        assert [m for m, _ in col.adapter.melon_prompts] == [r.added_melon_id for r in rows]
        # metadata 에만 참외 정보, policy state 는 3D fallback
        for tr in buffer.rows:
            assert tr.metadata["cumulative_melon_ids"] is not None and tr.selected_policy_state.shape == (3,)
            F.assert_policy_input_clean({n: 0 for n in F.FALLBACK_NAMES})
        recs = K.EventLedgerV3.replay(ledger.path)
        summ = K.EventLedgerV3.summary(recs)
        assert summ["stored_steps"] == 9 and summ["ended"] and summ["safety_terminals"] == 0
        # carried chain 이 유지됐는지: 각 step 의 pre_y == 직전 post_y
        for a, b in zip(reps, reps[1:]):
            assert abs(b.pre_y - a.post_y) < 1e-12
        # pending 은 남지 않는다
        assert K.PendingJournalV3(td).read() is None


def test_collector_exogenous_failures_do_not_consume():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    with tempfile.TemporaryDirectory() as td:
        ad = FakeAdapter(); col, buffer, ledger = _collector(td, ccfg, ad)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col, rows)
        ad.raise_on_drive = RuntimeError("marker lost")
        _raises(K.MeasurementFailure, col.run_step, fsm, rows[0], rows[1])
        assert fsm.consumed_steps == 0 and len(buffer) == 0 and fsm.step_idx == 0
        # discard
        ad.raise_on_drive = OperatorDiscard("bad run")
        rep = col.run_step(fsm, rows[0], rows[1])
        assert not rep.outcome.consumed and rep.classification == "exogenous_censor" and len(buffer) == 0
        # set-param 실패(적용 전)
        ad.fail_set_param_once = True
        _raises(K.SetParamFailure, col.run_step, fsm, rows[0], rows[1])
        assert fsm.consumed_steps == 0
        # 이후 정상 진행 가능
        rep = col.run_step(fsm, rows[0], rows[1])
        assert rep.outcome.consumed and len(buffer) == 1
        summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(ledger.path))
        assert summ["exogenous_censors"] == 3 and summ["stored_steps"] == 1


def test_collector_safety_terminal_is_stored_failure_not_censor():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    with tempfile.TemporaryDirectory() as td:
        ad = FakeAdapter(); col, buffer, ledger = _collector(td, ccfg, ad)
        col.open_session(run_id="t", role="DEV", n_rows=72)
        ad.raise_on_drive = SafetyLimitExceeded("roll 6.1")
        reps = col.run_sequence(rows)
        assert len(reps) == 1 and reps[0].classification == "safety_terminal" and reps[0].outcome.terminal
        assert len(buffer) == 1 and buffer.rows[0].reward == ccfg.safety_penalty_reward and not buffer.rows[0].success
        assert buffer.rows[0].sequence_done
        recs = K.EventLedgerV3.replay(ledger.path)
        st = [r for r in recs if r["kind"] == "safety_terminal"][0]
        assert st["is_censor"] is False and st["remaining_steps_structurally_unavailable"] is True
        assert K.EventLedgerV3.summary(recs)["exogenous_censors"] == 0
        # IMU 게이트: stale → SafetyLimitExceeded 경로 (fail-closed)
        ad2 = FakeAdapter(); ad2.imu = (0.5, 1.0, 5.0)
        col2, buffer2, ledger2 = _collector(td + "/b", ccfg, ad2)
        os.makedirs(td + "/b", exist_ok=True)
        col2, buffer2, ledger2 = _collector(td + "/b", ccfg, ad2)
        fsm = col2.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col2, rows)
        _raises(K.MeasurementFailure, col2.run_step, fsm, rows[0], rows[1])
        assert fsm.consumed_steps == 0 and len(buffer2) == 0
        assert K.EventLedgerV3.summary(K.EventLedgerV3.replay(ledger2.path))["exogenous_censors"] == 1
        ad3 = FakeAdapter(); ad3.imu = (4.5, 0.0, 0.0)
        os.makedirs(td + "/c", exist_ok=True)
        col3, _, _ = _collector(td + "/c", ccfg, ad3)
        fsm = col3.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col3, rows)
        assert "roll_abort" in col3.run_step(fsm, rows[0], rows[1]).outcome.reason


def test_collector_pending_crash_requires_operator_and_no_double_measure():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    with tempfile.TemporaryDirectory() as td:
        ad = FakeAdapter(); col, buffer, ledger = _collector(td, ccfg, ad)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col, rows)
        ad.load_input_override = "99"                    # 오입력 → ACK 아님
        _raises(PendingCompletionRequired, col.run_step, fsm, rows[0], rows[1])
        j = K.PendingJournalV3(td)
        rec = j.read()
        assert rec is not None and rec.step_idx == 0 and len(buffer) == 0
        ok, why = col.resume_guard(expected_sequence_id=1, expected_step_idx=0, carried_y=rec.post_y)
        assert ok, why
        _raises(Exception, j.complete)                    # operator_confirmed 없이는 완성 불가


def test_fresh_observation_gate_rejects_stale():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    with tempfile.TemporaryDirectory() as td:
        ad = FakeAdapter(); ad.obs_stamp_offset = -100.0      # 관측 stamp 가 적용 시각보다 과거
        col, buffer, ledger = _collector(td, ccfg, ad)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col, rows)
        _raises(FsmContractError, col.run_step, fsm, rows[0], rows[1])
        assert len(buffer) == 0


def test_bc_chain_separation_and_policy_condition():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    with tempfile.TemporaryDirectory() as td:
        # C: 항상 -0.005 residual 을 내는 가짜 정책 → carried 가 step 마다 내려간다. B: anchor 고정.
        ad = FakeAdapter(); col, buffer, ledger = _collector(td, ccfg, ad, policy=lambda s: -0.005)
        fsm_b = col.new_fsm(1, 9, condition="B")
        fsm_c = col.new_fsm(1, 9, condition="C")
        ack_l0(col, rows)
        for k in range(3):
            rb = col.run_step(fsm_b, rows[k], rows[k + 1], condition="B", store=False)
            rc = col.run_step(fsm_c, rows[k], rows[k + 1], condition="C", store=False)
            assert abs(rb.post_y - ccfg.anchor_y) < 1e-12 and abs(rb.delta_y) < 1e-12
            assert abs(rc.post_y - (ccfg.anchor_y - 0.005 * (k + 1))) < 1e-9
        # B 실행이 C chain 을 건드리지 않았다
        assert abs(fsm_c.carried_y - (ccfg.anchor_y - 0.015)) < 1e-9 and abs(fsm_b.carried_y - ccfg.anchor_y) < 1e-12
        assert len(buffer) == 0                          # 평가 모드는 buffer 에 넣지 않는다
        summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(ledger.path))
        assert set(summ["chains"]) == {"B", "C"}
        # 정책이 범위 밖을 내면 clip 없이 거부
        col2, _, _ = _collector(td, ccfg, FakeAdapter(), policy=lambda s: -0.5)
        fsm = col2.new_fsm(1, 9, condition="C")
        ack_l0(col2, rows)
        _raises(K.ActionRejected, col2.run_step, fsm, rows[0], rows[1], condition="C", store=False)
        assert fsm.carried_y == ccfg.anchor_y


# ── 안전 모니터·로거·arm ─────────────────────────────────────────────────────────
def test_safety_monitor_roll_pitch_separate_and_stale():
    th = A.SafetyThresholds(4.0, 3.0, 0.5)
    m = A.SafetyMonitor(th)
    assert m.check(now=10.0) == "imu_no_sample"
    m.update(1.0, 3.5, 10.0); assert m.check(10.1).startswith("pitch_abort")      # roll 정상, pitch 초과 → 감지
    m.update(4.5, 0.0, 10.2); assert m.check(10.3).startswith("roll_abort")
    m.update(0.1, 0.1, 10.4); assert m.check(10.5) is None
    assert m.check(11.5).startswith("imu_stale")
    m.update(float("nan"), 0.0, 12.0); assert m.check(12.0) == "imu_non_finite"
    _raises(ValueError, A.SafetyThresholds, None, 3.0, 0.5)
    _raises(ValueError, A.SafetyThresholds, 4.0, 3.0, 0.0)
    lg = A.ForwardProprioLogger()
    assert lg.append(1.0, 1, 0, "B", np.zeros(29)) and not lg.append(1.0, 1, 0, "B", np.zeros(29))
    assert not lg.append(0.9, 1, 0, "B", np.zeros(29)) and lg.dropped_duplicates == 2
    assert not lg.append(2.0, 1, 0, "B", np.zeros(29), max_age_s=0.1, now=5.0) and lg.dropped_stale == 1
    kw = dict(anchor_y=-0.028, y_min=-0.06, y_max=0.0, delta_limit=0.02, roll_abort=4.0, pitch_abort=4.0, imu_stale_s=0.5,
              marker_stale_s=0.9, min_marker_frames=14, forward_speed_mps=0.1, forward_duration_s=20.0, settle_s=1.0,
              max_melon_count=13, schedule_sha256="s" * 64, config_sha256="c" * 64)
    arm = A.ArmedContext(expected_text=A.ArmedContext.expected_for(**kw))
    assert not arm.armed
    arm.approved_text = arm.expected_text + " "
    assert arm.armed
    _raises(A.NotArmed, A.create_ros_adapter, core=None, armed=A.ArmedContext(), forward_speed_mps=0.1, forward_duration_s=1.0, settle_s=1.0)
    d = A.describe_check()
    assert d["pinned_modules_imported"] is False and d["ros_imported"] is False and "dependency" in d


# ── 모니터·런처 ────────────────────────────────────────────────────────────────
def test_monitor_render_and_launcher_check_writes_nothing():
    cfg, sc, reg, split, dev, ccfg = _ctx()
    rows = _seq_rows(dev)
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import melon_monitor_v3 as M
    with tempfile.TemporaryDirectory() as td:
        ad = FakeAdapter(); col, buffer, ledger = _collector(td, ccfg, ad)
        col.open_session(run_id="mon", role="DEV", n_rows=72)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        ack_l0(col, rows)
        col.run_step(fsm, rows[0], rows[1]); col.run_step(fsm, rows[1], rows[2])
        summ = K.EventLedgerV3.summary(K.EventLedgerV3.replay(ledger.path))
        text = "\n".join(M.render(summ, rows, K.PendingJournalV3(td).read()))
        assert "지금 바구니: 1개 " + rows[1].added_melon_id in text
        assert "다음 투입: " + rows[2].added_melon_id in text
        assert "직전 step" in text and "안전 문턱 roll≤4.0" in text
        # 런처 --check: READY=NO(실제 yaml) → rc 2, 아무 파일도 안 만듦, ROS 미호출
        before = set(os.listdir(td))
        proc = subprocess.run(["bash", os.path.join(ROOT, "scripts", "s2_melon_v3.sh"), "--check"],
                              cwd=td, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 2, proc.stdout + proc.stderr
        assert "READY=NO" in proc.stdout and set(os.listdir(td)) == before
        # run 모드는 READY=NO 에서 거부
        proc2 = subprocess.run(["bash", os.path.join(ROOT, "scripts", "s2_melon_v3.sh"), "--run", "--role", "dev",
                                "--schedule", "x.csv", "--result-dir", td, "--approve", "x"],
                               cwd=td, capture_output=True, text=True, timeout=120)
        assert proc2.returncode == 2
        assert subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "s2_melon_v3.sh")]).returncode == 0


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 runtime" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
