#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 3팔(B/G/C) 실패 선행 테스트 — 사용자 결정 (a) 2026-09-08: 모델 기반 기준선 팔 G(DEV GP 응답모형 1-step 탐욕),
순서 4/4 유지, 팔 순서 위치 균형. 합성 fixture·FakeAdapter 만. GP 는 numpy 전용(런타임 torch_env 에 sklearn 없음)."""
import json
import os
import sys
import tempfile
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np                                                      # noqa: E402
import test_melon_v3_runtime as RT                                      # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                            # noqa: E402
from payload_rl import melon_config_v3 as C                             # noqa: E402
from payload_rl import melon_eval_v3 as E                               # noqa: E402
from payload_rl import melon_features_v3 as F                           # noqa: E402
from payload_rl import melon_gp_baseline_v3 as G                        # noqa: E402
from payload_rl import melon_sequence_v3 as S                           # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


# ── 스케줄: 3팔 순서 위치 균형 ─────────────────────────────────────────────
def test_arm_orders_position_balanced_and_crossing():
    orders = S.arm_orders(4, ("B", "G", "C"), seed=7)
    assert len(orders) == 4 and all(sorted(o) == ["B", "C", "G"] for o in orders) and len(set(orders)) == 4
    for pos in range(3):
        assert {o[pos] for o in orders} == {"B", "G", "C"}                   # 각 팔이 각 위치에 ≥1회
    assert S.arm_orders(4, ("B", "G", "C"), seed=7) == orders                 # 결정론
    assert S.arm_orders(2, ("B", "C"), seed=1) in (["BC", "CB"], ["CB", "BC"])
    _raises(S.ScheduleError, S.arm_orders, 4, ("B", "B", "C"), seed=1)
    cfg, sc, reg, split = _ctx()
    mixed = S.build_mixed_schedule(reg, split, sc, perm_seed=5)
    unseen = S.build_unseen_schedule(reg, split, sc, row_seed=9)
    for rows in (mixed, unseen):
        firsts = [r for r in rows if r.step_idx == 0]
        assert all(len(r.pair_order) == 3 and sorted(r.pair_order) == ["B", "C", "G"] for r in firsts)
        for pos in range(3):
            assert {r.pair_order[pos] for r in firsts} == {"B", "G", "C"}
    # MIXED: group_order 2:2, 각 군에 서로 다른 팔 순서 2개
    g = {}
    for r in [r for r in mixed if r.step_idx == 0]:
        g.setdefault(r.group_order, []).append(r.pair_order)
    assert set(g) == {"dev_first", "test_first"} and all(len(v) == 2 and len(set(v)) == 2 for v in g.values())
    man = S.schedule_manifest(mixed, split=split, cfg=sc, seeds={}, role=S.ROLE_MIXED)
    assert man["arms"] == ["B", "G", "C"] and man["arm_order_balance"] == "position_balanced_not_full_permutation" and man["planned_runs"] == 52 * 3
    two = S.ScheduleConfig(**{**sc.__dict__, "arms": ("B", "C")})
    assert all(r.pair_order in ("BC", "CB") for r in S.build_unseen_schedule(reg, split, two, row_seed=9))


def _ctx():
    cfg = C.config_from_dict(synthetic_config_dict())
    p = cfg.raw["physical"]
    bounds = S.ResidualBoundsV3(p["delta_y_limit"], p["absolute_y_min"], p["absolute_y_max"])
    sc = S.ScheduleConfig(anchor_y=p["fixed_b_anchor_y"], behavior_grid=tuple(p["behavior_target_y_grid"]), bounds=bounds,
                          base_true_mass_kg=p["logging_base_true_mass_kg"], max_melon_count=p["max_melon_count"],
                          max_added_mass_kg=p["max_added_mass_kg"], max_total_logged_mass_kg=p["max_total_logged_mass_kg"],
                          arms=tuple(cfg.design["arms"]))
    from payload_rl import melon_registry_v3 as R
    from melon_v3_fixtures import synthetic_registry_dict
    reg = R.parse_registry_v3(synthetic_registry_dict()); split = R.split_stratified(reg, cfg.design["split_seed"])
    return cfg, sc, reg, split


def test_config_arms_field():
    d = synthetic_config_dict(); assert d["design"]["arms"] == ["B", "G", "C"]
    bad = synthetic_config_dict(); bad["design"]["arms"] = ["B", "X"]
    _raises(C.ConfigError, C.config_from_dict, bad)
    bad2 = synthetic_config_dict(); bad2["design"]["arms"] = ["G", "C"]                 # B 없음
    _raises(C.ConfigError, C.config_from_dict, bad2)
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    assert list(real.design["arms"]) == ["B", "G", "C"]


# ── GP 응답모형 + 탐욕 제어기 (numpy 전용) ───────────────────────────────────
def _synthetic_dev_arrays(n_seq=8, n_step=9, seed=0):
    """합성 DEV: policy_state = (roll, pitch, carried_y), post_y ∈ 격자, bias = 3.7*(y+0.03)+noise (R120 유사 기울기)."""
    rng = np.random.default_rng(seed)
    grid = np.array([-0.05, -0.04, -0.03, -0.02, -0.01])
    S_, Y, Bz, seq = [], [], [], []
    for s in range(n_seq):
        y = -0.028
        for k in range(n_step):
            y_new = float(rng.choice(grid))
            S_.append([0.3 + rng.normal(0, 0.05), 1.2 + rng.normal(0, 0.05), y]); Y.append(y_new)
            Bz.append(3.7 * (y_new + 0.03) + rng.normal(0, 0.004)); seq.append(s + 1); y = y_new
    return {"selected_policy_state": np.array(S_, np.float32), "post_y": np.array(Y, np.float32), "d_lateral": np.array(Bz, np.float32),
            "success": np.ones(len(Y), bool), "sequence_id": np.array(seq)}


def test_gp_fit_export_reload_and_greedy_controller():
    arr = _synthetic_dev_arrays()
    spec = F.fallback_spec()
    model = G.fit_gp_response(arr, spec=spec, seed=0)
    assert model.n == 72 and model.input_dim == spec.dim + 1 and model.manifest()["features"]["schema"] == F.SCHEMA
    mu = model.predict_bias(np.array([[0.3, 1.2, -0.028]], np.float32), np.array([-0.03]))
    assert abs(mu[0]) < 0.01                                                 # 영점 근처 예측
    mu2 = model.predict_bias(np.array([[0.3, 1.2, -0.028]], np.float32), np.array([-0.01]))
    assert mu2[0] > 0.05                                                     # 기울기 방향 재현
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "g.json")
        model.save(path, dataset_sha256="d" * 64, schedule_sha256="s" * 64)
        m2, man = G.load_gp_response(path)
        assert man["dataset_sha256"] == "d" * 64 and man["schema"] == G.GP_SCHEMA and len(man["model_sha256"]) == 64
        assert np.allclose(m2.predict_bias(np.array([[0.3, 1.2, -0.028]], np.float32), np.array([-0.03, -0.01])),
                           model.predict_bias(np.array([[0.3, 1.2, -0.028]], np.float32), np.array([-0.03, -0.01])), atol=1e-9)
        # 변조 → 로드 거부; 금지 키가 features 에 들어가면 거부
        raw = json.load(open(path)); raw["y_train"][0] += 0.01; json.dump(raw, open(os.path.join(td, "bad.json"), "w"))
        _raises(G.GpContractError, G.load_gp_response, os.path.join(td, "bad.json"))
        raw = json.load(open(path)); raw["features"]["feature_names"] = ["roll_deg", "pitch_deg", "melon_count"]; raw["model_sha256"] = G.body_sha256(raw)
        json.dump(raw, open(os.path.join(td, "forb.json"), "w"))
        _raises(Exception, G.load_gp_response, os.path.join(td, "forb.json"))
    bounds = S.ResidualBoundsV3(0.02, -0.06, 0.0)
    ctl = G.GpGreedyController(model, bounds=bounds, carried_index=2)
    d = ctl.delta_y(np.array([0.3, 1.2, -0.028], np.float32))
    assert abs(d) <= 0.02 + 1e-12 and abs((-0.028 + d) - (-0.03)) < 0.003    # 영점(−0.03) 쪽으로
    d_edge = ctl.delta_y(np.array([0.3, 1.2, -0.06], np.float32))            # 하한에서 위로만
    assert 0 <= d_edge <= 0.02 + 1e-12
    d_far = ctl.delta_y(np.array([0.3, 1.2, 0.0], np.float32))               # 상한에서 delta 만큼만
    assert abs(d_far + 0.02) < 1e-9
    assert ctl.manifest()["rule"].startswith("argmin |predicted mean signed bias|")
    _raises(G.GpContractError, G.fit_gp_response, {**arr, "success": np.zeros(72, bool)}, spec=spec, seed=0)   # 성공행 없음


# ── 평가기 3팔 ──────────────────────────────────────────────────────────────
def test_three_arm_paired_eval_and_analysis():
    import test_melon_v3_eval as EV
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EV.EvalAdapter()
        col, buffer, ledger = RT._collector(td, ccfg, ad, policies={"C": lambda s: -0.003, "G": lambda s: -0.001})
        col.open_session(run_id="tri", role="UNSEEN", n_rows=len(unseen))
        ev = E.PairedEvaluatorV3(col)
        for sid in sorted({r.sequence_id for r in unseen}):
            ev.run_order([r for r in unseen if r.sequence_id == sid])
        col.close_session(complete=True)
        assert len(ev.stages) == 36 and all(set(s.arms) == {"B", "G", "C"} for s in ev.stages)
        assert all(s.complete and s.complete_for("G", "B") for s in ev.stages)
        recs = K.EventLedgerV3.replay(ledger.path)
        applied = [r for r in recs if r["kind"] == "action_applied"]
        assert Counter(r["condition"] for r in applied) == {"B": 36, "G": 36, "C": 36}
        assert all(r["source"] == "model_based" for r in applied if r["condition"] == "G")
        assert len(col.adapter.melon_prompts) == 4 * 9                       # ACK 는 stage 당 1회 (3팔 공유)
        ps = [r for r in recs if r["kind"] == "pair_stage"]
        assert all("arms" in r and set(r["arms"]) == {"B", "G", "C"} for r in ps)
        rep = E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)
        assert rep["primary"]["n_pairs"] == 4 and rep["primary"]["estimand"].startswith("paired C−B")
        assert set(rep["arm_contrasts"]) == {"G-B", "C-G"} and rep["arm_contrasts"]["G-B"]["n_pairs"] == 4
        assert rep["arms"] == ["B", "G", "C"] and rep["accounting"]["per_arm_action_failure_orders"]["G"] == []
        # ledger 재구성도 3팔
        st2 = E.stages_from_ledger(recs)
        assert all(set(s.arms) == {"B", "G", "C"} for s in st2)
        # G 만 안전 terminal → G 이후 structurally_unavailable, C−B primary 는 그대로 완전
        ad2 = EV.EvalAdapter()
        first = [r for r in unseen if r.sequence_id == 1]
        pos = first[0].pair_order.index("G")
        ad2.safety_at_call = {3 + pos + 1}                                    # stage1 의 G drive
        col2, _, ledger2 = RT._collector(os.path.join(td, "b"), ccfg, ad2, policies={"C": lambda s: -0.003, "G": lambda s: -0.001})
        col2.open_session(run_id="tri2", role="UNSEEN", n_rows=len(unseen))
        ev2 = E.PairedEvaluatorV3(col2); ev2.run_order(first); col2.close_session(complete=True)
        o = ev2.stages
        assert o[1].arms["G"]["status"] == "safety_terminal" and all(s.arms["G"]["status"] == "structurally_unavailable" for s in o[2:])
        assert all(s.complete for s in o)                                    # B/C 는 전부 ok
        rep2 = E.analyze_pairs(o, role="UNSEEN")
        assert rep2["primary"]["n_pairs"] == 0 or rep2["accounting"]["complete_pairs"] == 1
        assert rep2["arm_contrasts"]["G-B"]["available"] is False and rep2["accounting"]["per_arm_action_failure_orders"]["G"] == [1]
        # 정책 누락 → 시작 거부
        col3, _, _ = RT._collector(os.path.join(td, "c"), ccfg, EV.EvalAdapter(), policies={"C": lambda s: -0.003})
        col3.open_session(run_id="tri3", role="UNSEEN", n_rows=len(unseen))
        _raises(ValueError, E.PairedEvaluatorV3(col3).run_order, first)


def test_gp_train_cli_and_runner_policy_loading():
    import subprocess, yaml
    import test_melon_v3_offline as OFF
    from payload_rl import melon_runner_v3 as RN
    with tempfile.TemporaryDirectory() as td:
        cfg_path = os.path.join(td, "cfg.yaml"); yaml.safe_dump(synthetic_config_dict(), open(cfg_path, "w"))
        buf = OFF.synthetic_dev_buffer(td, config_path=cfg_path)             # 실제 collector 경로로 만든 합성 DEV buffer(72행), config 파일 sha 로 결합
        out = os.path.join(td, "train", "gp_response_manifest.json")
        cmd = [sys.executable, f"{ROOT}/tools/train_gp_baseline_v3.py", "--buffer", buf, "--config", cfg_path, "--out", out, "--restarts", "1"]
        p = subprocess.run(cmd, capture_output=True, text=True); assert p.returncode == 0, p.stderr
        rep = json.loads(p.stdout); assert rep["n_train"] == 72 and rep["input_dim"] == 4 and len(rep["model_sha256"]) == 64
        assert subprocess.run(cmd, capture_output=True).returncode != 0      # 덮어쓰기 거부
        m, man = G.load_gp_response(out)
        assert man["dataset_sha256"] == RN.sha256_file(buf) and man["schedule_sha256"]
        bounds = S.ResidualBoundsV3(0.02, -0.06, 0.0)
        pol, prov = RN.load_policy_from_gp(out, bounds=bounds, spec=F.fallback_spec())
        d = pol(np.array([0.3, 1.2, -0.028], np.float32)); assert abs(d) <= 0.02 + 1e-12
        assert prov["gp_model_sha256"] == man["model_sha256"] and prov["gp_controller"].startswith("argmin")
        # 다른 FeatureSpec 이면 거부 (G 는 C 와 같은 입력)
        other = F.FeatureSpecV3(indices=(0, 30), names=("roll_deg", "carried_y"), source="fallback", fallback_used=True)
        _raises(RN.RunnerContractError, RN.load_policy_from_gp, out, bounds=bounds, spec=other)
        # G 없는 arms 설계에서는 학습 거부
        d2 = synthetic_config_dict(); d2["design"]["arms"] = ["B", "C"]; c2 = os.path.join(td, "c2.yaml"); yaml.safe_dump(d2, open(c2, "w"))
        assert subprocess.run(cmd[:-4] + ["--config", c2, "--out", out + "2", "--restarts", "1"], capture_output=True).returncode != 0


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 three-arm" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
