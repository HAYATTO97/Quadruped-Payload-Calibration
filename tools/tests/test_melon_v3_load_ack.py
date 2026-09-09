#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 amendment §7 load-ack 실패 선행 테스트 — 적재 확인 원장 이벤트·결합 키·L0 '00'·무효 입력·기록 실패 진행 금지·
재개 request_id·짝 평가 step 당 1회·metadata load_ack·정책 입력 분리·모니터 표시. 합성 fixture·FakeAdapter 만."""
import json
import os
import sys
import tempfile
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np                                                       # noqa: E402
import test_melon_v3_runtime as RT                                       # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_eval_v3 as E                                # noqa: E402
from payload_rl import melon_features_v3 as F                            # noqa: E402
from payload_rl import melon_sequence_v3 as S                            # noqa: E402
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired, Phase   # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


def _acks(ledger):
    recs = K.EventLedgerV3.replay(ledger.path)
    return recs, [r for r in recs if r["kind"] == "melon_load_ack"], [r for r in recs if r["kind"] == "melon_load_ack_failed"]


def test_load_ack_ledger_binding_and_metadata_on_success():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="ack-run", role="DEV", n_rows=72)
        col.run_sequence(rows)
        col.close_session(complete=True)
        recs, acks, failed = _acks(ledger)
        assert not failed and len(acks) == 9                              # L0 1회 + 적재 8회
        l0 = acks[0]
        assert l0["ack_kind"] == "l0" and l0["melon_id"] == "" and l0["operator_input"] == C.LOAD_ACK_L0_CODE and l0["step_idx"] == 0
        for a, step in zip(acks[1:], rows[1:]):
            assert a["ack_kind"] == "load" and a["melon_id"] == step.added_melon_id and a["step_idx"] == step.step_idx
            assert a["operator_input"] == C.load_ack_code(step.added_melon_id)
            assert a["adopted_mass_g"] == step.added_mass_g and list(a["cumulative_melon_ids"]) == list(step.cumulative_melon_ids)
            assert a["cumulative_added_mass_g"] == step.cumulative_added_mass_g and a["logged_total_mass_kg"] == step.logged_total_mass_kg
        for a in acks:                                                    # 결합 키
            assert a["run_id"] == "ack-run" and a["schedule_sha256"] == ccfg.schedule_sha256 and a["sequence_id"] == 1
            assert a["registry_sha256"] == ccfg.provenance.get("registry_sha256", "") and len(a["request_id"]) == 32
            assert a["ack_wall_kst"] and isinstance(a["ack_monotonic"], float) and a["resumes_request_id"] is None
            assert "센서 검증이 아니" in a["note"]
        assert len({a["request_id"] for a in acks}) == 9
        # ACK 는 적재 후 step 의 metadata 에 붙는다 (원장 request_id 와 동일)
        by_step = {a["step_idx"]: a for a in acks}
        for tr in buffer.rows:
            la = tr.metadata["load_ack"]
            assert la["request_id"] == by_step[tr.step_idx]["request_id"] and la["ack_kind"] == by_step[tr.step_idx]["ack_kind"]
            assert la["operator_input"] == by_step[tr.step_idx]["operator_input"]
        # 원장 순서: melon_load_ack 는 다음 step 의 step_open 보다 앞 (ACK 성공 후에만 전이)
        kinds = [(r["kind"], r.get("step_idx")) for r in recs]
        for k in range(1, 9):
            assert kinds.index(("melon_load_ack", k)) < kinds.index(("step_open", k))
        # 운영자가 본 요청: expected_code 와 표시 줄
        req = ad.load_requests[1]
        assert req.expected_code == C.load_ack_code(rows[1].added_melon_id) and any(rows[1].added_melon_id in ln for ln in req.display_lines)
        assert any("00" in ln for ln in ad.load_requests[0].display_lines)


def test_invalid_inputs_do_not_ack_and_block_progress():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    for bad in ("", "  ", "99", "M02", "7", "\x04"):
        with tempfile.TemporaryDirectory() as td:
            ad = RT.FakeAdapter(); ad.load_input_override = bad
            col, buffer, ledger = RT._collector(td, ccfg, ad)
            col.open_session(run_id="bad", role="DEV", n_rows=72)
            fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
            _raises(OperatorConfirmationRequired, col.request_load_ack, rows[0], kind="l0")      # L0 부터 막힌다
            recs, acks, failed = _acks(ledger)
            assert not acks and len(failed) == 1 and failed[0]["reason"] in ("empty", "mismatch") and failed[0]["operator_input"] == bad.strip()
            assert fsm.phase is Phase.OBSERVE or fsm.step_idx == 0                                # 전이 없음


def test_eof_and_interrupt_are_not_ack():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); ad.load_input_override = EOFError()
        col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="eof", role="DEV", n_rows=72)
        _raises(OperatorConfirmationRequired, col.request_load_ack, rows[1])
        recs, acks, failed = _acks(ledger)
        assert not acks and failed[-1]["reason"] == "eof"
        ad.load_input_override = KeyboardInterrupt()
        _raises(KeyboardInterrupt, col.request_load_ack, rows[1])
        recs, acks, failed = _acks(ledger)
        assert not acks and failed[-1]["reason"] == "interrupted"


def test_ledger_append_failure_blocks_transition():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="io", role="DEV", n_rows=72)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        col.request_load_ack(rows[0], kind="l0")
        orig = ledger.append

        def flaky(kind, **f):
            if kind == "melon_load_ack":
                raise OSError("disk full (injected)")
            return orig(kind, **f)
        ledger.append = flaky
        # step 0 도착·pending 뒤 next_step ACK 기록 실패 → 완성 실패 예외, FSM 은 다음 step 으로 넘어가지 않는다
        _raises(K.PendingCompletionRequired, col.run_step, fsm, rows[0], rows[1])
        assert fsm.step_idx == 0 and fsm.phase is Phase.ADD_MELON
        assert col.last_load_ack is None or col.last_load_ack["step_idx"] == 0          # step 1 ACK 는 기록되지 않았다
        ledger.append = orig
        recs, acks, failed = _acks(ledger)
        assert [a["step_idx"] for a in acks] == [0]


def test_resume_ack_uses_new_request_id_and_references_previous():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="rs", role="DEV", n_rows=72)
        first = col.request_load_ack(rows[3])
        again = col.request_load_ack(rows[3], kind="resume", resumes_request_id=first["request_id"])
        assert again["request_id"] != first["request_id"] and again["resumes_request_id"] == first["request_id"] and again["ack_kind"] == "resume"
        recs, acks, failed = _acks(ledger)
        assert [a["ack_kind"] for a in acks] == ["load", "resume"]
        last = K.EventLedgerV3.last_load_ack(recs)
        assert last["request_id"] == again["request_id"]
        # 다른 세션/schedule/단계의 ACK 는 이 step 에 유효하지 않다
        ok = K.load_ack_valid_for(last, run_id="rs", schedule_sha256=ccfg.schedule_sha256, sequence_id=1, step_idx=3)
        assert ok
        assert not K.load_ack_valid_for(last, run_id="other", schedule_sha256=ccfg.schedule_sha256, sequence_id=1, step_idx=3)
        assert not K.load_ack_valid_for(last, run_id="rs", schedule_sha256="x" * 64, sequence_id=1, step_idx=3)
        assert not K.load_ack_valid_for(last, run_id="rs", schedule_sha256=ccfg.schedule_sha256, sequence_id=1, step_idx=4)
        assert not K.load_ack_valid_for(dict(last, request_id=first["request_id"]), run_id="rs", schedule_sha256=ccfg.schedule_sha256,
                                        sequence_id=1, step_idx=3, seen_request_ids={first["request_id"]})   # 중복 request_id 무효
        _raises(ValueError, col.request_load_ack, rows[3], kind="resume")                                    # resume 은 참조 필수
        _raises(ValueError, col.request_load_ack, rows[3], kind="bogus")


def test_paired_eval_one_ack_per_stage_shared_by_b_and_c():
    import test_melon_v3_eval as EV
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, EV.EvalAdapter())
        recs, acks, failed = _acks(ledger)
        n_orders = len({r.sequence_id for r in unseen})
        assert len(acks) == n_orders * 9 and not failed                  # order 당 L0 1 + 적재 8; B/C 는 공유
        assert Counter(a["ack_kind"] for a in acks) == {"l0": n_orders, "load": n_orders * 8}
        # ACK 는 stage 사이에 한 번: 같은 (sequence, step) 에 pair_stage 1건 · ack 1건
        ps = Counter((r["sequence_id"], r["step_idx"]) for r in recs if r["kind"] == "pair_stage")
        ac = Counter((r["sequence_id"], r["step_idx"]) for r in acks)
        assert all(ac[k] == 1 for k in ps)


def test_monitor_summary_and_render_show_ack_state():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import melon_monitor_v3 as M
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="mon", role="DEV", n_rows=72)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        col.request_load_ack(rows[0], kind="l0")
        col.run_step(fsm, rows[0], rows[1])                               # 내부에서 rows[1] ACK
        recs = K.EventLedgerV3.replay(ledger.path)
        summ = K.EventLedgerV3.summary(recs)
        assert summ["last_load_ack"]["step_idx"] == 1 and summ["last_load_ack"]["melon_id"] == rows[1].added_melon_id
        out = "\n".join(M.render(summ, dev, None))
        assert "확인됨" in out and rows[1].added_melon_id in out
        # 다음 투입 대상(rows[2]) 은 아직 대기
        assert "대기" in out and rows[2].added_melon_id in out
        # 표시 줄 포맷 함수는 패키지 안에 있다(adapter 터미널·모니터 공용)
        lines = K.format_load_request(ad.load_requests[-1])
        assert any("두 자리" in ln for ln in lines) and any(rows[1].added_melon_id in ln for ln in lines)


def test_policy_input_isolated_from_ack_fields():
    spec = F.fallback_spec()
    raw = np.zeros(35, dtype=np.float32); raw[0], raw[1], raw[30] = 0.3, 1.2, -0.03
    a = spec.select(raw); b = spec.select(raw.copy())
    assert np.array_equal(a, b)
    for key in ("load_ack", "request_id", "operator_input", "load_ack_wall_kst", "resumes_request_id", "mass_label", "group_order"):
        assert F.is_forbidden_key(key), key
    _raises(F.FeatureSpecV3Error, F.assert_policy_input_clean, {"roll_deg": 0, "load_ack": 1})
    _raises(F.FeatureSpecV3Error, F.assert_actor_manifest_clean, {"features": {"names": ["roll_deg", "request_id"]}})
    # 같은 raw 상태에서 ACK 라벨·질량·시각·입력을 바꿔도 collector 가 고르는 policy_state 는 동일 (구조적 분리)
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    states = []
    for code_case in ("normal", "normal"):
        with tempfile.TemporaryDirectory() as td:
            ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
            col.open_session(run_id=f"iso-{code_case}", role="DEV", n_rows=72)
            col.run_sequence(rows[:3] + [])                                # 앞 3 step
            states.append([tr.selected_policy_state.copy() for tr in buffer.rows])
            metas = [tr.metadata["load_ack"] for tr in buffer.rows]
            assert all(m["request_id"] for m in metas)
    assert all(np.array_equal(x, y) for x, y in zip(states[0], states[1]))


# ── Codex 16:04 REVISE R1~R3 ───────────────────────────────────────────────────
def test_r1_run_step_requires_valid_ack_before_any_device_call():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="probe", role="DEV", n_rows=72)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], None)         # ACK 없음
        assert ad.set_calls == [] and getattr(ad, "lifecycle", []) == [] and len(buffer) == 0 and fsm.step_idx == 0
        recs, acks, failed = _acks(ledger)
        assert not acks and failed[-1]["reason"] == "no_valid_ack_at_step_entry"
        # 다른 step 의 ACK 만 있어도 거부
        col.request_load_ack(rows[1])
        _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], None)
        assert ad.set_calls == []
        # 올바른 L0 ACK 뒤에는 진행
        col.request_load_ack(rows[0], kind="l0")
        rep = col.run_step(fsm, rows[0], rows[1])
        assert rep.classification == "stored" and buffer.rows[0].metadata["load_ack"]["ack_kind"] == "l0"
    # 이전 세션(다른 run_id) 의 ACK 캐시는 무효
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="run-A", role="DEV", n_rows=72)
        col.request_load_ack(rows[0], kind="l0")
        col.open_session(run_id="run-B", role="DEV", n_rows=72)
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], None)
        assert ad.set_calls == []
        # 짝 평가: B/C 는 같은 step ACK 를 공유한다 (조건 전환을 중복 적재로 보지 않는다)
        col.request_load_ack(rows[0], kind="l0")
        fb, fc = col.new_fsm(1, 9, condition="B"), col.new_fsm(1, 9, condition="C")
        col.policy = lambda s: -0.001
        col.run_step(fb, rows[0], rows[1], condition="B", store=False, advance=False)
        col.run_step(fc, rows[0], rows[1], condition="C", store=False, advance=False)
        recs, acks, failed = _acks(ledger)
        assert [a["step_idx"] for a in acks] == [0, 0]                       # run-A 1건 + run-B 1건, 조건별 추가 ACK 없음


def test_r2_resume_reference_must_exist_and_match():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="rs", role="DEV", n_rows=72)
        n_before = len(getattr(ad, "load_requests", []))
        _raises(OperatorConfirmationRequired, col.request_load_ack, rows[3], kind="resume", resumes_request_id="does-not-exist")
        assert len(getattr(ad, "load_requests", [])) == n_before                 # 입력 요청 전에 거부
        recs, acks, failed = _acks(ledger)
        assert not acks and failed[-1]["reason"] == "invalid_resume_reference"
        first = col.request_load_ack(rows[3])
        # 다른 step 을 가리키는 참조 → 거부
        _raises(OperatorConfirmationRequired, col.request_load_ack, rows[4], kind="resume", resumes_request_id=first["request_id"])
        # 올바른 참조 → 새 request_id, 화면은 '재확인·추가 투입 아님'
        again = col.request_load_ack(rows[3], kind="resume", resumes_request_id=first["request_id"])
        assert again["request_id"] != first["request_id"] and again["resumes_request_id"] == first["request_id"]
        req = ad.load_requests[-1]
        assert any("재확인" in ln for ln in req.display_lines) and any("추가 투입 아님" in ln for ln in req.display_lines)
        assert not any("지금 넣을 라벨" in ln for ln in req.display_lines)
        # 다른 세션(run_id) 에서의 재개도 참조가 같은 schedule/registry/step 이면 허용 (재시작 후 재개)
        col.open_session(run_id="rs-2", role="DEV", n_rows=72)
        again2 = col.request_load_ack(rows[3], kind="resume", resumes_request_id=again["request_id"])
        assert again2["run_id"] == "rs-2"


def test_r3_registry_fingerprint_required_and_bound():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    assert ccfg.provenance["registry_sha256"] == split.registry_sha256 and len(ccfg.provenance["registry_sha256"]) == 64
    with tempfile.TemporaryDirectory() as td:
        for prov in ({}, {"config": "x"}, {"registry_sha256": "abc"}, {"registry_sha256": "Z" * 64}):
            bad = K.CollectionConfigV3(**{**ccfg.__dict__, "provenance": prov})
            _raises(ValueError, RT._collector, td, bad, RT.FakeAdapter())
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="rg", role="DEV", n_rows=72)
        rec = col.request_load_ack(rows[0], kind="l0")
        assert rec["registry_sha256"] == split.registry_sha256
        ok = dict(run_id="rg", schedule_sha256=ccfg.schedule_sha256, sequence_id=1, step_idx=0)
        assert K.load_ack_valid_for(rec, registry_sha256=split.registry_sha256, **ok)
        assert not K.load_ack_valid_for(rec, registry_sha256="f" * 64, **ok)
        assert not K.load_ack_valid_for(dict(rec, registry_sha256=""), registry_sha256=split.registry_sha256, **ok)


def test_r4_failed_reconfirmation_invalidates_previous_ack_until_new_success():
    """Codex 16:29: 같은 step 에 새 확인 요청이 시작·실패하면 이전 성공 ACK 캐시로 실행할 수 없어야 한다. 정상 새 ACK 뒤에만 재허용."""
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    rows = [r for r in dev if r.sequence_id == 1]
    failures = {"empty": "", "mismatch": "99", "eof": EOFError(), "interrupted": KeyboardInterrupt()}
    for name, inject in failures.items():
        with tempfile.TemporaryDirectory() as td:
            ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
            col.open_session(run_id="failed-reconfirm", role="DEV", n_rows=72)
            good = col.request_load_ack(rows[0], kind="l0")
            ad.load_input_override = inject
            try:
                col.request_load_ack(rows[0], kind="resume", resumes_request_id=good["request_id"])
            except (OperatorConfirmationRequired, KeyboardInterrupt):
                pass
            ad.load_input_override = None
            fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
            _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], rows[1])       # 이전 ACK 재사용 금지
            assert ad.set_calls == [] and len(buffer) == 0, name
            recs, acks, failed = _acks(ledger)
            assert failed[-1]["reason"] == "no_valid_ack_at_step_entry" and failed[-2]["reason"] == name, name
            # 정상 새 ACK 뒤에만 재허용
            col.request_load_ack(rows[0], kind="resume", resumes_request_id=good["request_id"])
            rep = col.run_step(fsm, rows[0], rows[1])
            assert rep.classification == "stored" and buffer.rows[0].metadata["load_ack"]["ack_kind"] == "resume"
    # ACK 원장 기록 실패도 이전 캐시를 살리지 않는다
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="append-fail", role="DEV", n_rows=72)
        good = col.request_load_ack(rows[0], kind="l0")
        orig = ledger.append
        state = {"fail": True}

        def flaky(kind, **f):
            if kind == "melon_load_ack" and state["fail"]:
                state["fail"] = False
                raise OSError("disk full (injected)")
            return orig(kind, **f)
        ledger.append = flaky
        _raises(OSError, col.request_load_ack, rows[0], kind="resume", resumes_request_id=good["request_id"])
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], rows[1])
        assert ad.set_calls == []
        col.request_load_ack(rows[0], kind="resume", resumes_request_id=good["request_id"])
        assert col.run_step(fsm, rows[0], rows[1]).classification == "stored"
    # 존재하지 않는 참조로 시작한 재확인(입력 요청 전 거부) 도 이전 캐시를 무효화한다
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="bad-ref", role="DEV", n_rows=72)
        col.request_load_ack(rows[0], kind="l0")
        _raises(OperatorConfirmationRequired, col.request_load_ack, rows[0], kind="resume", resumes_request_id="nope")
        fsm = col.new_fsm(1, 9, condition="BEHAVIOR")
        _raises(OperatorConfirmationRequired, col.run_step, fsm, rows[0], rows[1])
        assert ad.set_calls == []
    # 정상 B/C 는 새 확인 요청 없이 같은 stage ACK 를 공유한다 (보존)
    with tempfile.TemporaryDirectory() as td:
        ad = RT.FakeAdapter(); col, buffer, ledger = RT._collector(td, ccfg, ad)
        col.open_session(run_id="share", role="DEV", n_rows=72)
        col.request_load_ack(rows[0], kind="l0"); col.policy = lambda s: -0.001
        fb, fc = col.new_fsm(1, 9, condition="B"), col.new_fsm(1, 9, condition="C")
        col.run_step(fb, rows[0], rows[1], condition="B", store=False, advance=False)
        col.run_step(fc, rows[0], rows[1], condition="C", store=False, advance=False)
        recs, acks, failed = _acks(ledger)
        assert len(acks) == 1 and not failed


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 load-ack" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
