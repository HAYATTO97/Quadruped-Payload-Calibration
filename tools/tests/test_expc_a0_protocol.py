#!/usr/bin/env python3
"""A0 4팔 프로토콜(`expc_a0_v1`) 계약 회귀 — 사전등록 v2 §6.

  - 계약 모듈: 시퀀스 15블록×4팔·hash·사전등록 bytes, 레지스트리 단일 선택
  - 재생기: header protocol_id 규칙 (A0 필수·일치, v3 legacy 부재 허용)
  - FSM: 스케줄→프로토콜, 블록 4, A0 zero delta 가 **같은 apply 경로**·3-way 결속을 지남,
         `ss_expc_protocol` pin 게이트, header protocol_id, 마지막 cell 후 자동 session_end,
         eval 성공 attempt 폐쇄(backstop 거짓 경보 없음)
  - manifest/런처 래퍼/분석기 A0 분기
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
sys.path.insert(0, HERE)

from payload_rl import exploratory_c as EXPC  # noqa: E402
from payload_rl import exploratory_a0 as A0   # noqa: E402

C = importlib.import_module("test_exploratory_c_contract")
L = importlib.import_module("test_expc_launcher_contract")
AN = importlib.import_module("test_exploratory_c_analysis")

A0_SCHED = ",".join(A0.SEQUENCE)
CKPT = os.path.join(PROJ, EXPC.CKPT_RELPATH)
needs_ckpt = pytest.mark.skipif(not os.path.isfile(CKPT), reason="동결 checkpoint 없음")


# ── 계약 모듈 ────────────────────────────────────────────────────────────────
def test_a0_contract_constants_and_registry():
    pr = EXPC.get_protocol("expc_a0_v1")
    assert pr is A0.PROTOCOL and pr.arms == ("A0", "A1", "A2", "A3")
    assert pr.n_blocks == 15 and pr.block_size == 4 and pr.n_cells == 60
    assert pr.fixed_delta["A0"] == (0.0, 0.0, 0.0)
    assert pr.fixed_delta["A2"] == EXPC.FIXED_DELTA["A2"] and pr.fixed_delta["A3"] == EXPC.FIXED_DELTA["A3"]
    assert pr.policy_arms == ("A1",) and pr.ckpt_sha256 == EXPC.CKPT_SHA256
    # 생성 규칙 재현 + hash
    rng = np.random.default_rng(pr.seed)
    flat = [a for _ in range(pr.n_blocks) for a in rng.permutation(pr.arms)]
    assert tuple(flat) == pr.sequence
    assert EXPC.sequence_sha256(flat) == pr.sequence_sha256 == \
        "029c51adfb3c4ce80762c167b2eaca65a26eaf3bbbace2f5ab1e4ce8a1bb7878"
    assert all(flat.count(a) == 15 for a in pr.arms)
    assert pr.verify_prereg(PROJ) == "", "사전등록 v2 bytes 가 동결 hash 와 다르다"
    # 스케줄→프로토콜 단일 선택, v3 는 그대로
    assert EXPC.protocol_for_schedule(pr.sequence).protocol_id == "expc_a0_v1"
    assert EXPC.protocol_for_schedule(EXPC.SEQUENCE).protocol_id == "expc_c_v3"
    assert EXPC.protocol_for_schedule(["A1"] * 60) is None
    assert EXPC.is_frozen_schedule(EXPC.SEQUENCE) and not EXPC.is_frozen_schedule(pr.sequence)


# ── 재생기 header protocol_id 규칙 ───────────────────────────────────────────
def _a0_stream(n_cells=2):
    pr = A0.PROTOCOL
    recs, ev = [], 0

    def add(kind, **f):
        nonlocal ev
        ev += 1
        r = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": "r", "segment_id": "s1",
             "event_seq": ev, "segment_seq": ev, "ts": 0.0}
        r.update(f); recs.append(r)

    add("session_header", resumes_segment_id=None, protocol_id="expc_a0_v1",
        prereg_sha256=pr.prereg_sha256, sequence_sha256=pr.sequence_sha256,
        contract_manifest_sha256="ab" * 32, eval_ckpt_sha256=pr.ckpt_sha256)
    for pos in range(n_cells):
        ident = {"sched_pos": pos, "block": pos // 4 + 1, "arm": pr.sequence[pos],
                 "condition": pr.sequence[pos], "trial_idx": pos + 1, "trial_uid": pos + 1}
        add("trial_open", **ident)
        add("action_pending", raw=[0, 0, 0], expected=[0, 0, 0], target=[0, 0, 8.0], **ident)
        add("trial_final", reason_or_outcome="success", adopted=True, transition="advance_one",
            next_pos=pos + 1, censor_streak_after=0, stats_written=True, phase="post_action",
            commanded=[0, 0, 0], apply_ok=True, **ident)
    return recs


def test_replay_header_protocol_id_rule():
    pr = A0.PROTOCOL
    recs = _a0_stream(2)
    st, err = EXPC.replay_events(recs, manifest_sha256="ab" * 32, protocol=pr)
    assert err == "" and st["pos"] == 2
    # A0 인데 protocol_id 누락 → 거부
    bad = [dict(r) for r in recs]; del bad[0]["protocol_id"]
    st, err = EXPC.replay_events(bad, manifest_sha256="ab" * 32, protocol=pr)
    assert "protocol_id 가 없다" in err
    # 다른 프로토콜 id 주장 → 거부
    bad = [dict(r) for r in recs]; bad[0]["protocol_id"] = "expc_c_v3"
    st, err = EXPC.replay_events(bad, manifest_sha256="ab" * 32, protocol=pr)
    assert "protocol_id" in err
    # v3 로 A0 스트림을 읽으면 시퀀스 hash 에서 거부 (모호성 없음)
    st, err = EXPC.replay_events(recs, manifest_sha256="ab" * 32)
    assert err != ""
    # v3 legacy header(protocol_id 없음)는 v3 로 계속 통과 (오늘 세션 재분석 보존)
    v3 = C._ev_stream(1)
    st, err = EXPC.replay_events(v3, manifest_sha256=C.MANIFEST)
    assert err == ""


# ── FSM ──────────────────────────────────────────────────────────────────────
def _a0_session(tmp_path, pin="expc_a0_v1"):
    s, node = C._real_session(tmp_path, schedule=A0_SCHED)
    node.params["ss_expc_protocol"] = pin
    node.params["ss_n_trials"] = 60
    return s, node


@needs_ckpt
def test_fsm_selects_a0_protocol_and_block_size_4(tmp_path):
    s, node = _a0_session(tmp_path)
    assert s._protocol().protocol_id == "expc_a0_v1" and s._block_policy_active()
    assert s._schedule_block_size() == 4
    assert s._condition_uses_policy("A0") is False and s._condition_uses_policy("A1") is True
    assert tuple(s._condition_action("A0")) == (0.0, 0.0, 0.0)
    assert s._condition_offsets("A0") == (0.0, 0.0, 8.0) == s._condition_offsets("A1")
    assert s._allows_policy_clip("A1") and not s._allows_policy_clip("A0")


@needs_ckpt
def test_fsm_start_requires_protocol_pin_and_writes_header_id(tmp_path):
    for pin, needle in (("", "pin 이 필수"), ("expc_c_v3", "다르다")):
        d = tmp_path / (pin or "empty"); os.makedirs(d, exist_ok=True)
        s, node = _a0_session(d, pin=pin)
        s.start_session(60)
        assert any(e[0] == "SS_SESSION_REFUSED" for e in node.events), pin
        assert needle in getattr(node, "_collection_fatal", ""), pin
        assert not any(e[0] == "SS_TRIAL_START" for e in node.events)
    s, node = _a0_session(tmp_path)
    s.start_session(60)
    hdr = C._read_events(tmp_path)[0]
    assert hdr["protocol_id"] == "expc_a0_v1" and hdr["sequence_sha256"] == A0.SEQUENCE_SHA256
    assert hdr["prereg_sha256"] == A0.PREREG_SHA256
    assert any(e[0] == "SS_TRIAL_START" for e in node.events)


def test_a0_zero_delta_goes_through_the_same_apply_path():
    """A0 는 decide 에서 zero delta 를 `_apply_action` 으로 보내고 3-way 결속을 지난다."""
    node = C._Node()
    node.params["ss_eval_schedule"] = A0_SCHED
    s, _ = C._session("A0", schedule=list(A0.SEQUENCE), node=node)
    s._sched_pos = 2                       # SEQUENCE[2] == "A0"
    assert A0.SEQUENCE[2] == "A0"
    s._condition = "A0"
    s._event_trial_open = True
    applied = []
    real_apply = node._apply_action
    node._apply_action = lambda a: applied.append([float(v) for v in a]) or real_apply(a)

    s._do_decide()

    assert node.policy_calls == 0, "A0 가 정책을 호출했다"
    assert applied == [[0.0, 0.0, 0.0]], "zero delta 가 apply 경로로 가지 않았다"
    assert tuple(s._last_commanded) == (0.0, 0.0, 0.0) and s._last_apply_ok is True
    assert [a["outcome"] for a in node.attempts] == [], "A0 zero delta 가 검열됐다"
    pend = [r for r in C._read_events(s._state_dir) if r["kind"] == "action_pending"]
    assert pend and pend[0]["expected"] == [0.0, 0.0, 0.0] and pend[0]["arm"] == "A0"


@needs_ckpt
def test_last_cell_auto_finishes_the_session(tmp_path):
    """마지막 cell 소비 후 WAIT_RETURN 대신 자동 종결 — [f] 추가 입력 불필요 (09-02 관찰)."""
    s, node = C._real_session(tmp_path)          # v3 30-cell
    s.start_session(30)
    s._cancel_timers()
    # 29 cell 을 이미 소비한 것처럼 만들고 마지막 cell 을 commit 한다
    s._sched_pos = 29
    s._condition = EXPC.SEQUENCE[29]
    s._event_trial_open = True
    s._event_pending_open = True
    s._last_commanded = (0.0, 0.0, 0.0)
    s._last_apply_ok = True
    assert s._complete_schedule_cell("success", stats_written=True) is True
    assert s._sched_pos == 30
    s._to_wait_return()
    assert s._state == "SS_DONE", f"자동 종결되지 않았다: {s._state}"
    assert any(e[0] == "SS_SESSION_END" for e in node.events)
    kinds = [r["kind"] for r in C._read_events(tmp_path)]
    assert kinds[-1] == "session_end"


def test_eval_success_closes_the_attempt_without_backstop_alarm():
    """eval 성공 뒤 attempt 가 열려 있어 다음 decide 가 거짓 경보를 내던 결함."""
    node = C._Node()
    s, _ = C._session("A1", node=node)
    node._attempt_open = True                  # 성공 trial 이 열어 둔 상태
    s._prev_obs = np.zeros(4, dtype=np.float32)
    s._prev_action = np.zeros(3, dtype=np.float32)
    s._prev_raw_obs = np.zeros(32, dtype=np.float32)
    s._fwd_metrics = {"rms": 0.01, "bias": 0.0, "n_used": 10}
    s._fwd_metrics_source = "marker_normal"
    # _do_measure 의 eval 분기 대신 같은 동작을 하는 helper 를 직접 확인한다
    s._close_attempt_if_open("other", note="eval_mode_no_push")
    assert node._attempt_open is False
    src = open(os.path.join(PROJ, "payload_rl", "payload_rl", "stationary_fsm.py")).read()
    assert 'note="eval_mode_no_push"' in src, "eval 성공 경로에 attempt 폐쇄가 없다"
    assert "원장 없는 세션 — 기록 영향 없음" in src


# ── manifest / 런처 래퍼 ─────────────────────────────────────────────────────
@needs_ckpt
def test_manifest_with_a0_protocol_builds_and_verifies(tmp_path):
    ws = L.FakeWS(str(tmp_path / "ws"))
    out = str(tmp_path / "m.json")
    r = subprocess.run([sys.executable, L.MANIFEST_TOOL, "build", "--project", PROJ,
                        "--runtime-pkg", ws.build_pkg, "--cfg", ws.cfg, "--launcher", L.LAUNCHER,
                        "--protocol", "expc_a0_v1", "--out", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.load(open(out))
    assert m["protocol_id"] == "expc_a0_v1" and m["schedule"]["n_cells"] == 60
    assert m["arms"]["arms"] == ["A0", "A1", "A2", "A3"] and m["arms"]["fixed_delta"]["A0"] == [0, 0, 0]
    assert m["learning_off"]["ss_n_trials"] == 60
    v = subprocess.run([sys.executable, L.MANIFEST_TOOL, "verify", "--manifest", out, "--project", PROJ,
                        "--expect-sha", r.stdout.strip()], capture_output=True, text=True)
    assert v.returncode == 0, v.stderr
    # v3 manifest(protocol_id 없음)는 여전히 v3 로 검증된다
    r3 = subprocess.run([sys.executable, L.MANIFEST_TOOL, "build", "--project", PROJ,
                         "--runtime-pkg", ws.build_pkg, "--cfg", ws.cfg, "--launcher", L.LAUNCHER],
                        capture_output=True, text=True)
    assert r3.returncode == 0 and r3.stdout.strip() != r.stdout.strip()


@needs_ckpt
def test_a0_launcher_wrapper_check_pins_protocol(tmp_path):
    ws = L.FakeWS(str(tmp_path / "ws"))
    wrapper = os.path.join(PROJ, "scripts", "s2_exploratory_a0.sh")
    r = subprocess.run(["bash", wrapper, "--check", "a0_test_v1"], capture_output=True, text=True,
                       env=ws.env())
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    params = "\n".join(L.params_from_check(out))
    assert "-p ss_expc_protocol:=expc_a0_v1" in params and "-p ss_n_trials:=60" in params
    assert f"-p ss_eval_schedule:={A0_SCHED}" in params
    assert "-p resume:=true" in params and "-p eval_mode:=true" in params
    assert not os.path.exists(ws.ros_marker)
    # 프로토콜 pin override 는 보호 키
    r = subprocess.run(["bash", wrapper, "--check", "a0_test_v1", "-p", "ss_expc_protocol:=expc_c_v3"],
                       capture_output=True, text=True, env=ws.env())
    assert r.returncode != 0 and "보호 파라미터" in (r.stdout + r.stderr)
    # 알 수 없는 프로토콜 → 거부
    env = ws.env(); env["EXPC_PROTOCOL"] = "expc_zz"
    r = subprocess.run(["bash", L.LAUNCHER, "--check", "a0_test_v1"], capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "알 수 없는 프로토콜" in (r.stdout + r.stderr)


# ── 분석기 A0 분기 ───────────────────────────────────────────────────────────
def _a0_synthetic(td, *, n_blocks=15, seed=5, abs_means=None):
    """A0 v1 정합 세션(rows+events). 팔별 부호 평균(cm): A0 −10.1, A1 +8.6, A2 +9.7, A3 0."""
    pr = A0.PROTOCOL
    means = abs_means or {"A0": -10.113, "A1": 8.638, "A2": 9.653, "A3": 0.0}
    rng = np.random.default_rng(seed)
    rows, recs, ev, uid = [], [], 0, 0

    def add(kind, **f):
        nonlocal ev
        ev += 1
        r = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": "run-a0", "segment_id": "seg-1",
             "event_seq": ev, "segment_seq": ev, "ts": 0.0}
        r.update(f); recs.append(r)

    add("session_header", resumes_segment_id=None, protocol_id="expc_a0_v1",
        prereg_sha256=pr.prereg_sha256, sequence_sha256=pr.sequence_sha256,
        contract_manifest_sha256=AN.MANIFEST, eval_ckpt_sha256=pr.ckpt_sha256)
    for pos in range(pr.n_cells):
        uid += 1; arm = pr.sequence[pos]; block = pos // 4 + 1
        ident = {"sched_pos": pos, "block": block, "arm": arm, "condition": arm,
                 "trial_idx": uid, "trial_uid": uid}
        add("trial_open", **ident)
        add("action_pending", raw=[0, 0, 0], expected=[0, 0, 0], target=[0, 0, 8.0], **ident)
        add("trial_final", reason_or_outcome="success", adopted=True, transition="advance_one",
            next_pos=pos + 1, censor_streak_after=0, stats_written=True, phase="post_action",
            commanded=[0, 0, 0], apply_ok=True, **ident)
        bias_cm = means[arm] + 0.3 * (block - 1) + float(rng.normal(0, 5.571))
        rows.append({"trial_uid": uid, "condition": arm, "block_idx": block, "reason": "success",
                     "d_lat_bias": f"{bias_cm / 100:.6f}", "fwd_truncated": 0,
                     "run_id": "run-a0", "segment_id": "seg-1", "cell_id": pos})
    add("session_end", incomplete=False, final_pos=pr.n_cells, verdict="")
    stats = os.path.join(td, "s.csv"); AN.write_stats(stats, rows)
    events = os.path.join(td, "e.jsonl")
    with open(events, "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))
    return stats, events


def test_analyzer_a0_paired_block_primary_and_exploratory():
    with tempfile.TemporaryDirectory() as td:
        stats, events = _a0_synthetic(td)
        out = os.path.join(td, "a.json")
        r = AN.run([stats], out, events=events, protocol="expc_a0_v1")
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(out))
        assert rep["protocol_id"] == "expc_a0_v1" and rep["rows_analyzed"] == 60
        v = rep["variants"]["primary_all_rows"]
        prim = v["contrasts"]["primary"]
        assert prim["available"] and prim["n_pairs"] == 15 and prim["dof"] == 14
        assert prim["decision"] in ("reject_null", "fail_to_reject") and "p_two_sided" in prim
        assert prim["estimand"].startswith("E[|bias_A0| - |bias_A3|]")
        # 참값 시나리오(≈+5.8 cm)에서 부호가 양이어야 한다
        assert prim["estimate_cm"] > 0
        for k in ("explore_A1", "explore_A2"):
            c = v["contrasts"][k]
            assert c["available"] and c["underpowered"] is True
            for forbidden in ("p_two_sided", "decision", "alpha", "ci_excludes_zero"):
                assert forbidden not in c, f"{k} 에 판정 필드 {forbidden}"
        assert v["sens_sign_flip_primary"]["n_permutations"] == 2 ** 15
        assert v["sens_four_arm_abs_A0_minus_A3"]["available"]
        assert "방향 확인용" in v["sens_signed_direction_only"]["note"]
        assert set(rep["variants"]) == {"primary_all_rows", "sens_exclude_truncated",
                                        "sens_complete_blocks_only"}


def test_analyzer_rejects_a0_stream_under_v3_protocol_and_vice_versa():
    with tempfile.TemporaryDirectory() as td:
        stats, events = _a0_synthetic(td)
        out = os.path.join(td, "a.json")
        r = AN.run([stats], out, events=events, protocol="expc_c_v3")
        assert r.returncode != 0 and not os.path.exists(out)
    with tempfile.TemporaryDirectory() as td:
        stats, events = AN.write_session(td)
        out = os.path.join(td, "a.json")
        r = AN.run([stats], out, events=events, protocol="expc_a0_v1")
        assert r.returncode != 0 and not os.path.exists(out)
