#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""사용자 결정 2026-09-09 17:2x — (2) 질량 상한·기준 실하중 미검사(mass_caps_enforced=false) (3) 통로 반폭 0.25 m 초과율 보조 지표. 하드웨어 없음."""
import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml                                                              # noqa: E402
import test_melon_v3_eval as EV                                          # noqa: E402
import test_melon_v3_runner as TR                                        # noqa: E402
import test_melon_v3_runtime as RT                                       # noqa: E402
import melon_v3_fixtures as FX                                           # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_eval_v3 as E                                # noqa: E402
from payload_rl import melon_registry_v3 as R                            # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl import melon_sequence_v3 as S                            # noqa: E402


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


def _caps_off_dict(**physical_overrides):
    """fixture 를 mass_caps_enforced=false·질량 3 필드 null(+overrides) 로 바꾸고 합성 artifact(core sha) 를 그에 맞게 재생성."""
    d = FX.synthetic_config_dict()
    phys = dict(d["physical"]); phys.update({"mass_caps_enforced": False, "max_added_mass_kg": None, "max_total_logged_mass_kg": None, "logging_base_true_mass_kg": None})
    phys.update(physical_overrides)
    core = {k: v for k, v in phys.items() if k != "commissioning_manifest"}
    core["fixed_b_provenance"] = {"path": FX.SYNTH_B_PATH, "sha256": FX.FAKE_SHA}          # synthetic_artifacts 가 b_sha 로 덮어쓴다
    b_sha, c_sha = FX.synthetic_artifacts(core, d["design"])
    phys["fixed_b_provenance"] = {"path": FX.SYNTH_B_PATH, "sha256": b_sha}
    phys["commissioning_manifest"] = {"path": FX.SYNTH_COMM_PATH, "sha256": c_sha}
    return {**d, "physical": phys}


def test_mass_caps_flag_controls_readiness_and_validation():
    d = _caps_off_dict()
    cfg = C.config_from_dict(d)
    assert cfg.ready_report().ready and cfg.mass_caps_enforced() is False
    cfg.validate_physical()                                                # null 허용
    on = FX.synthetic_config_dict(); assert C.config_from_dict(on).mass_caps_enforced() is True and C.config_from_dict(on).ready_report().ready
    on_missing = json.loads(json.dumps(on)); on_missing["physical"]["logging_base_true_mass_kg"] = None
    rep = C.config_from_dict(on_missing).ready_report(); assert not rep.ready and any(k == "physical.logging_base_true_mass_kg" for k, _ in rep.missing)
    bad = json.loads(json.dumps(d)); bad["physical"]["mass_caps_enforced"] = None
    _raises(C.ConfigError, C.config_from_dict(bad).mass_caps_enforced)
    assert not C.config_from_dict(bad).ready_report().ready                     # 플래그 자체가 필수
    neg = json.loads(json.dumps(d)); neg["physical"]["max_added_mass_kg"] = -1.0
    _raises(C.ConfigError, C.config_from_dict(neg).validate_physical)           # 값이 있으면 양수여야 한다
    nocw = json.loads(json.dumps(d)); nocw["design"]["corridor_half_width_m"] = None
    _raises(C.ConfigError, C.config_from_dict(nocw).validate_physical)
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    assert real.mass_caps_enforced() is False and float(real.design["corridor_half_width_m"]) == 0.25
    assert [k for k, _ in real.ready_report().missing] == ["physical.commissioning_manifest.path", "physical.commissioning_manifest.sha256"]


def test_schedule_and_runner_without_mass_caps():
    with tempfile.TemporaryDirectory() as td:
        d = _caps_off_dict()
        cfg_path = os.path.join(td, "cfg.yaml"); yaml.safe_dump(d, open(cfg_path, "w"))
        reg_path = os.path.join(td, "reg.json"); json.dump(FX.synthetic_registry_dict(), open(reg_path, "w"))
        import subprocess
        PY = sys.executable
        split_path = os.path.join(td, "split.json")
        p = subprocess.run([PY, f"{ROOT}/tools/register_melons_v3.py", "split", "--registry", reg_path, "--out", split_path], capture_output=True, text=True); assert p.returncode == 0, p.stderr
        base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", cfg_path, "--registry", reg_path, "--split", split_path]
        assert subprocess.run(base + ["check"], capture_output=True).returncode == 0                 # READY=YES
        p = subprocess.run(base + ["dev", "--out-prefix", os.path.join(td, "dev")], capture_output=True, text=True); assert p.returncode == 0, p.stderr
        rows = S.read_schedule_csv(os.path.join(td, "dev.csv")); man = json.load(open(os.path.join(td, "dev_manifest.json")))
        assert man["base_true_mass_kg"] is None and man["logged_total_mass_semantics"].startswith("cumulative_added_only") and man["mass_caps_enforced"] is False
        r8 = [r for r in rows if r.sequence_id == 1 and r.step_idx == 8][0]
        assert abs(r8.logged_total_mass_kg - r8.cumulative_added_mass_g / 1000.0) < 1e-9                  # 추가 질량만
        # runner: verify_inputs(commissioning 상한 검사 skip)·재생성 대조·DEV 수집 통과
        cfg = C.load_config_v3(cfg_path)
        v = RN.verify_inputs(config=cfg, registry_path=reg_path, split_path=split_path, schedule_path=os.path.join(td, "dev.csv"),
                             schedule_manifest_path=os.path.join(td, "dev_manifest.json"), role="DEV")
        s, _ = TR._session(v, os.path.join(td, "res"), run_id="nc")
        rep = RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1); assert rep["done"] == [1]
        # 상한이 있으면(enforced) 초과 schedule 은 거부된다 — 회귀 유지
        on = FX.synthetic_config_dict(); on["physical"]["max_added_mass_kg"] = 0.5; on["physical"]["max_total_logged_mass_kg"] = 9.6
        sc = S.ScheduleConfig(anchor_y=-0.028, behavior_grid=(-0.05, -0.04, -0.03, -0.02, -0.01), bounds=S.ResidualBoundsV3(0.02, -0.06, 0.0),
                              base_true_mass_kg=9.0, max_melon_count=13, max_added_mass_kg=0.5, max_total_logged_mass_kg=9.6, arms=("B", "G", "C"))
        reg = R.parse_registry_v3(FX.synthetic_registry_dict()); split = R.split_stratified(reg, 20260903)
        _raises(S.ScheduleError, S.build_dev_schedule, reg, split, sc, order_seed=1, target_seed=2)


def test_r1_flag_false_with_positive_caps_does_not_enforce_and_manifest_records_flag():
    """Codex 17:55 R1: mass_caps_enforced=false 인데 cap 숫자가 남아 있어도 schedule 검사를 하지 않고 manifest 는 실제 flag 를 기록한다."""
    d = _caps_off_dict(max_added_mass_kg=0.01, max_total_logged_mass_kg=100.0)                          # 있으면 양수 검증만(artifact core sha 도 이 값으로)
    cfg = C.config_from_dict(d); cfg.validate_physical()
    reg = R.parse_registry_v3(FX.synthetic_registry_dict()); split = R.split_stratified(reg, d["design"]["split_seed"])
    sc = RN.schedule_config_from(cfg)
    assert sc.mass_caps_enforced is False and sc.max_added_mass_kg == 0.01
    rows = S.build_dev_schedule(reg, split, sc, order_seed=d["design"]["dev_order_seed"], target_seed=d["design"]["dev_target_seed"])   # 이전엔 ScheduleError
    man = S.schedule_manifest(rows, split=split, cfg=sc, seeds={}, role=S.ROLE_DEV)
    assert man["mass_caps_enforced"] is False and len(rows) == 72
    # 같은 값에 flag=true → 검사 복원(0.01 kg 상한은 첫 참외에서 위반)
    sc_on = S.ScheduleConfig(**{**sc.__dict__, "mass_caps_enforced": True})
    _raises(S.ScheduleError, S.build_dev_schedule, reg, split, sc_on, order_seed=1, target_seed=2)
    # 재생성 대조도 같은 flag 로 만들어져 verify_inputs 와 일치한다
    with tempfile.TemporaryDirectory() as td:
        import subprocess
        cfg_path = os.path.join(td, "cfg.yaml"); yaml.safe_dump(d, open(cfg_path, "w"))
        reg_path = os.path.join(td, "reg.json"); json.dump(FX.synthetic_registry_dict(), open(reg_path, "w"))
        split_path = os.path.join(td, "split.json")
        assert subprocess.run([sys.executable, f"{ROOT}/tools/register_melons_v3.py", "split", "--registry", reg_path, "--out", split_path], capture_output=True).returncode == 0
        p = subprocess.run([sys.executable, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", cfg_path, "--registry", reg_path, "--split", split_path, "dev", "--out-prefix", os.path.join(td, "dev")], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert json.load(open(os.path.join(td, "dev_manifest.json")))["mass_caps_enforced"] is False
        RN.verify_inputs(config=C.load_config_v3(cfg_path), registry_path=reg_path, split_path=split_path, schedule_path=os.path.join(td, "dev.csv"),
                         schedule_manifest_path=os.path.join(td, "dev_manifest.json"), role="DEV")


def test_r2_corridor_metric_includes_departure_terminals_and_reports_missing():
    """Codex 17:55 R2: 지속 이탈 terminal(departure_stats.max 0.6) 을 제외하면 하향 편향 → 포함·분모·결측 보고."""
    hdr = {"kind": "session_header", "corridor_half_width_m": 0.25}
    recs = [hdr,
            {"kind": "trial_result", "condition": "C", "sequence_id": 1, "step_idx": 0, "trial_uid": 1, "success": True, "max_abs_d_lateral_m": 0.10},
            {"kind": "safety_terminal", "condition": "C", "sequence_id": 1, "step_idx": 1, "trial_uid": 2, "stored": False, "terminal_kind": "lateral_departure",
             "departure_stats": {"max_abs_d_lateral_m": 0.60}},
            {"kind": "trial_result", "condition": "B", "sequence_id": 1, "step_idx": 0, "trial_uid": 3, "success": True, "max_abs_d_lateral_m": None},
            {"kind": "safety_terminal", "condition": "B", "sequence_id": 1, "step_idx": 1, "trial_uid": 4, "stored": False, "terminal_kind": "posture", "departure_stats": None}]
    rep = E.analyze_pairs([], role="UNSEEN", records=recs)
    ce = rep["corridor_exceedance"]; c, b = ce["per_arm"]["C"], ce["per_arm"]["B"]
    assert c["n_observable"] == 2 and c["n_success"] == 1 and c["n_terminal"] == 1 and c["n_exceeded"] == 1 and abs(c["exceedance_rate"] - 0.5) < 1e-12 and c["max_abs_max_m"] == 0.6
    assert b["n_observable"] == 0 and b["n_missing_stats"] == 2
    assert "분모" in ce["estimand"] and "양호로 간주하지 않는다" in ce["note"] and ce["available"] is True


def test_r2b_exogenous_censor_excluded_and_all_missing_keeps_accounting():
    """Codex 18:12 R2b: 외생 censor 는 별도 제외 회계(분모·결측 아님); stats 전량 결측이어도 per-arm 회계를 보존한다."""
    hdr = {"kind": "session_header", "corridor_half_width_m": 0.25}
    recs = [hdr,
            {"kind": "trial_result", "condition": "C", "sequence_id": 1, "step_idx": 0, "trial_uid": 1, "success": True, "max_abs_d_lateral_m": 0.10},
            {"kind": "exogenous_censor", "condition": "B", "sequence_id": 1, "step_idx": 0, "reason": "marker lost", "consumed": False}]
    ce = E.analyze_pairs([], role="UNSEEN", records=recs)["corridor_exceedance"]
    assert ce["available"] is True and ce["per_arm"]["C"]["n_observable"] == 1
    assert ce["per_arm"]["B"] == {"n_observable": 0, "n_success": 0, "n_terminal": 0, "n_exceeded": 0, "n_missing_stats": 0,
                                  "n_exogenous_censor_excluded": 1, "exceedance_rate": ce["per_arm"]["B"]["exceedance_rate"],
                                  "max_abs_p50_m": ce["per_arm"]["B"]["max_abs_p50_m"], "max_abs_max_m": ce["per_arm"]["B"]["max_abs_max_m"], "n": 0}
    assert "n_exogenous_censor_excluded" in ce["estimand"]
    # 전량 결측: available=false + 회계 보존
    recs2 = [hdr, {"kind": "trial_result", "condition": "C", "sequence_id": 1, "step_idx": 0, "trial_uid": 1, "success": True, "max_abs_d_lateral_m": None},
             {"kind": "exogenous_censor", "condition": "G", "sequence_id": 1, "step_idx": 0, "consumed": False}]
    ce2 = E.analyze_pairs([], role="UNSEEN", records=recs2)["corridor_exceedance"]
    assert ce2["available"] is False and "전량 결측" in ce2["reason"]
    assert ce2["per_arm"]["C"]["n_missing_stats"] == 1 and ce2["per_arm"]["G"]["n_exogenous_censor_excluded"] == 1


class _StatsAdapter(EV.EvalAdapter):
    """measure_reward 뒤 last_departure_stats 를 노출(실 어댑터의 AdapterCoreV3.last_departure_stats 와 같은 형태). 팔별 max|d| 를 다르게."""

    def __init__(self):
        super().__init__(); self.last_departure_stats = {}

    def measure_reward(self):
        out = super().measure_reward()
        y = self.offset[1]
        self.last_departure_stats = {"max_abs_d_lateral_m": (0.31 if abs(y + 0.028) < 1e-9 else 0.12), "max_consecutive_over_limit": 0}   # B 만 0.25 초과
        return out


def test_corridor_exceedance_secondary_metric():
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    ccfg = K.CollectionConfigV3(**{**ccfg.__dict__, "corridor_half_width_m": 0.25})
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, _StatsAdapter())
        recs = K.EventLedgerV3.replay(ledger.path)
        hdr = recs[0]; assert hdr["corridor_half_width_m"] == 0.25
        tr = [r for r in recs if r["kind"] == "trial_result"]
        assert all(r["max_abs_d_lateral_m"] is not None and r["corridor_exceeded"] is not None for r in tr)
        assert all(r["corridor_exceeded"] is True for r in tr if r["condition"] == "B") and all(r["corridor_exceeded"] is False for r in tr if r["condition"] != "B")
        rep = E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)
        ce = rep["corridor_exceedance"]
        assert ce["corridor_half_width_m"] == 0.25 and ce["per_arm"]["B"]["exceedance_rate"] == 1.0 and ce["per_arm"]["C"]["exceedance_rate"] == 0.0 and ce["per_arm"]["G"]["n_observable"] == 36
        assert "운용 통로 초과" in ce["note"]
    # 어댑터가 stats 를 안 주면(합성 FakeAdapter) None 으로 남고 분석은 available=False
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, EV.EvalAdapter())
        recs = K.EventLedgerV3.replay(ledger.path)
        assert all(r["max_abs_d_lateral_m"] is None for r in recs if r["kind"] == "trial_result")
        assert E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)["corridor_exceedance"]["available"] is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
