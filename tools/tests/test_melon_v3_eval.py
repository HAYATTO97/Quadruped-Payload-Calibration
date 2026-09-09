#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 단계 4: T-U 2 panel(12 order) 짝 실행, BC/CB 균형, C chain 보존·B anchor 고정, C 안전 terminal →
이후 C structurally_unavailable·B 지속·pair incomplete(숨기지 않음), 외생 censor 구분, pair 권위 분석·sign-flip,
T-X 라벨, 분석 CLI fail-closed(session_end 없음/덮어쓰기). 가짜 어댑터."""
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
from payload_rl import melon_collect_v3 as K                      # noqa: E402
from payload_rl import melon_eval_v3 as E                         # noqa: E402
from payload_rl import melon_sequence_v3 as S                     # noqa: E402
from payload_rl.melon_collect_v2 import SafetyLimitExceeded       # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


class EvalAdapter(RT.FakeAdapter):
    """조건별 결과 주입: C 가 걷는 동안 안전 terminal, B 측정 실패 등."""

    def __init__(self):
        super().__init__()
        self.fail_plan = {}           # (offset_y 근사 판별 대신) 호출 순서 기반 훅
        self.drive_calls = 0
        self.safety_at_call = set()
        self.measure_fail_calls = set()

    def drive_forward(self):
        self.drive_calls += 1
        self.t += 20.0
        if self.drive_calls in self.safety_at_call:
            raise SafetyLimitExceeded("roll 6.0 (injected)")

    def measure_reward(self):
        if self.drive_calls in self.measure_fail_calls:
            raise RuntimeError("marker lost (injected)")
        return super().measure_reward()


def _unseen_ctx(adapter=None, policy=lambda s: -0.003):
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    unseen = S.build_unseen_schedule(reg, split, sc, row_seed=11)
    ccfg2 = K.CollectionConfigV3(**{**ccfg.__dict__, "schedule_sha256": S.schedule_sha256(unseen)})
    return cfg, sc, reg, split, unseen, ccfg2


def _run(td, unseen, ccfg, adapter, policy=lambda s: -0.003, g_policy=lambda s: -0.001):
    col, buffer, ledger = RT._collector(td, ccfg, adapter, policy=policy, policies={"G": g_policy})
    col.open_session(run_id="unseen", role="UNSEEN", n_rows=len(unseen))
    ev = E.PairedEvaluatorV3(col)
    for sid in sorted({r.sequence_id for r in unseen}):
        ev.run_order([r for r in unseen if r.sequence_id == sid])
    col.close_session(complete=True)
    return col, buffer, ledger, ev


def test_unseen_all_complete_pair_balance_and_chain_semantics():
    cfg, sc, reg, split, unseen, ccfg = _unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger, ev = _run(td, unseen, ccfg, EvalAdapter())
        assert len(ev.stages) == 4 * 9 and all(s.complete for s in ev.stages)
        assert len(buffer) == 0                                        # 평가는 buffer 에 넣지 않는다
        recs = K.EventLedgerV3.replay(ledger.path)
        ps = [r for r in recs if r["kind"] == "pair_stage"]
        assert len(ps) == 36
        from collections import Counter
        firsts = [r["pair_order"] for r in ps if r["step_idx"] == 0]
        assert len(firsts) == 4 and all(sorted(o) == ["B", "C", "G"] for o in firsts)
        assert all({o[pos] for o in firsts} == {"B", "G", "C"} for pos in range(3))     # 팔 순서 위치 균형
        # B 는 anchor 고정(action_applied delta 0), C 는 stage 마다 -0.003 씩 누적
        applied = [r for r in recs if r["kind"] == "action_applied"]
        b = [r for r in applied if r["condition"] == "B"]; c = [r for r in applied if r["condition"] == "C"]
        assert all(abs(r["delta_y"]) < 1e-12 and abs(r["post_y"] - ccfg.anchor_y) < 1e-12 for r in b)
        first_order_c = [r for r in c if r["sequence_id"] == 1]
        assert all(abs(r["post_y"] - (ccfg.anchor_y - 0.003 * (k + 1))) < 1e-9 for k, r in enumerate(first_order_c))
        # 참외 투입 프롬프트는 stage 사이에 **한 번**(조건별 두 번 아님)
        assert len(col.adapter.melon_prompts) == 4 * 9                 # order 당 L0 1 + 적재 8 (B/G/C 공유)
        rep = E.analyze_pairs(ev.stages, role="UNSEEN")
        assert rep["primary"]["n_pairs"] == 4 and rep["primary"]["available"]
        assert 0.0 <= rep["primary"]["sign_flip_p_two_sided"] <= 1.0
        assert rep["accounting"]["complete_pairs"] == 4 and rep["accounting"]["orders_with_action_induced_failure"] == []
        # 추정치 = order 별 (mean|C| − mean|B|) 의 평균 — stage 기록에서 직접 재계산해 일치 확인
        manual = []
        for sid in sorted({s.sequence_id for s in ev.stages}):
            sts = [s for s in ev.stages if s.sequence_id == sid]
            manual.append(np.mean([abs(s.c_bias) for s in sts]) - np.mean([abs(s.b_bias) for s in sts]))
        assert abs(rep["primary"]["estimate_m"] - float(np.mean(manual))) < 1e-12
        # fixture 의 영점은 -0.03 이고 C 는 -0.003 씩 계속 내려가므로 뒤 stage 에서 |bias| 가 커진다 → 방향은 fixture 가 정한다
        assert rep["per_stage_diff_C_minus_B_m"][0]["mean"] < rep["per_stage_diff_C_minus_B_m"][8]["mean"]


def test_c_safety_terminal_marks_structural_unavailability_not_censor():
    cfg, sc, reg, split, unseen, ccfg = _unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EvalAdapter()
        # order 1 은 pair_order 에 따라 drive 순서가 다르므로 첫 order 의 C 두 번째 stage drive 를 골라 주입
        first = [r for r in unseen if r.sequence_id == 1]
        order = first[0].pair_order
        # stage0: 3 drive (1..3), stage1: (4..6). stage1 의 C drive 번호 = 3 + (C 의 위치)+1
        ad.safety_at_call = {3 + order.index("C") + 1}
        col, buffer, ledger, ev = _run(td, unseen, ccfg, ad)
        o1 = [s for s in ev.stages if s.sequence_id == 1]
        assert o1[0].complete and o1[1].c_status == "safety_terminal" and o1[1].b_status == "ok"
        assert all(s.c_status == "structurally_unavailable" and s.b_status == "ok" for s in o1[2:])
        rep = E.analyze_pairs(ev.stages, role="UNSEEN")
        assert rep["primary"]["n_pairs"] == 3 and 1 not in rep["primary"]["orders"]
        assert rep["accounting"]["orders_with_action_induced_failure"] == [1]
        assert rep["sensitivity_include_partial_pairs"]["n_pairs"] == 4 and rep["sensitivity_include_partial_pairs"]["partial_orders"] == [1]
        row = [r for r in rep["orders"] if r["sequence_id"] == 1][0]
        assert row["c_action_failure"] and row["n_c_structurally_unavailable"] == 7 and row["n_common_stages"] == 1
        recs = K.EventLedgerV3.replay(ledger.path)
        st = [r for r in recs if r["kind"] == "safety_terminal"]
        assert len(st) == 1 and st[0]["is_censor"] is False and K.EventLedgerV3.summary(recs)["exogenous_censors"] == 0


def test_exogenous_failure_is_censor_and_distinct():
    cfg, sc, reg, split, unseen, ccfg = _unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EvalAdapter()
        ad.measure_fail_calls = {1, 2, 3, 4, 5}                     # 첫 stage 첫 조건이 4회 연속 실패 → censor
        col, buffer, ledger, ev = _run(td, unseen, ccfg, ad)
        s0 = ev.stages[0]
        first_cond = s0.pair_order[0]
        assert s0.arms[first_cond]["status"] == "exogenous_censor"
        rep = E.analyze_pairs(ev.stages, role="UNSEEN")
        assert rep["accounting"]["n_stage_exogenous_censor"] >= 1
        assert rep["accounting"]["orders_with_action_induced_failure"] == []
        if first_cond in ("B", "C"):
            assert rep["primary"]["n_pairs"] == 3 and rep["sensitivity_include_partial_pairs"]["n_pairs"] == 4
        else:                                                        # G 가 censor 되면 C−B primary 는 온전, G−B 만 partial
            assert rep["primary"]["n_pairs"] == 4 and rep["arm_contrasts"]["G-B"]["n_pairs"] == 3


def test_mixed_label_and_analyze_cli_fail_closed():
    cfg, sc, reg, split, dev, ccfg = RT._ctx()
    mixed = S.build_mixed_schedule(reg, split, sc, perm_seed=3)
    ccfg2 = K.CollectionConfigV3(**{**ccfg.__dict__, "schedule_sha256": S.schedule_sha256(mixed)})
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger = RT._collector(td, ccfg2, EvalAdapter(), policy=lambda s: -0.002, policies={"G": lambda s: -0.001})
        col.open_session(run_id="mixed", role="MIXED", n_rows=len(mixed))
        ev = E.PairedEvaluatorV3(col)
        ev.run_order([r for r in mixed if r.sequence_id == 1])
        out = os.path.join(td, "rep.json")
        cli = [sys.executable, os.path.join(ROOT, "tools", "analyze_melon_v3.py"), "--ledger", ledger.path, "--role", "MIXED", "--out", out]
        p = subprocess.run(cli, capture_output=True, text=True)
        assert p.returncode != 0 and not os.path.exists(out)         # session_end 없음 → 거부
        col.close_session(complete=True)
        p = subprocess.run(cli, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        rep = json.load(open(out))
        assert rep["role"] == "MIXED" and set(rep["mass_label_counts"]) <= {"mass_extrapolation", "count_composition_generalization"} and rep["mass_label_counts"]
        assert rep["session_complete"] and rep["orders"][0]["n_stages"] == 13
        p = subprocess.run(cli, capture_output=True, text=True)
        assert p.returncode != 0                                      # 덮어쓰기 거부
        # role 불일치 거부
        p = subprocess.run(cli[:-4] + ["--role", "UNSEEN", "--out", out + "2"], capture_output=True, text=True)
        assert p.returncode != 0


def test_sign_flip_exact_and_paired_math():
    d = np.array([0.01, 0.02, 0.015, 0.012, 0.018])
    p = E._sign_flip_p(d)
    assert abs(p - 2 / 32) < 1e-12                                  # 모두 양수 → 2/2^5
    rep = E.analyze_pairs([E.StageRecord(i, 0, "BC", 0.02, 0.02 + di, "ok", "ok") for i, di in enumerate(d)], role="UNSEEN")
    pr = rep["primary"]
    assert pr["n_pairs"] == 5 and abs(pr["estimate_m"] - d.mean()) < 1e-12 and pr["ci95_m"][0] < pr["estimate_m"] < pr["ci95_m"][1]


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 eval" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
