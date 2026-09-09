#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Codex 2026-09-09 03:18 재검토 R1~R6 회귀(adversarial 재현을 그대로 테스트로) — 하드웨어 없음.
R1 실제 Fixed-B artifact 스키마(y_star_m/kind=root) · R2 안전 terminal 이 durable log 에 남고 store=False 면 stored=False ·
R3 finalize 는 durable 증거 없이는 거부 · R4 GP dev_loso 는 nested(fold 재적합) · R5 DEV 72 pin(dev_panel_repeats) · R6 commissioning 단계 정합 검증."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml                                                              # noqa: E402
import test_melon_v3_eval as EV                                          # noqa: E402
import test_melon_v3_runner as TR                                        # noqa: E402
import test_melon_v3_three_arm as TA                                     # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_features_v3 as F                            # noqa: E402
from payload_rl import melon_gp_baseline_v3 as G                         # noqa: E402
from payload_rl import melon_registry_v3 as R                            # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired   # noqa: E402

PY = sys.executable


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


def _body_sha(doc):
    return hashlib.sha256(json.dumps({k: v for k, v in doc.items() if k != "manifest_sha256"}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_r1_real_fixed_b_artifact_schema_is_verified():
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    out = RN.verify_fixed_b_artifact(real)                                   # 실제 p_bias_recovered.json: y_star_m / kind=root / n=72
    assert out["kind"] == "root" and out["n"] == 72 and abs(out["y_star_m"] - float(real.raw["physical"]["fixed_b_anchor_y"])) <= 1e-9
    with tempfile.TemporaryDirectory() as td:
        d = synthetic_config_dict()
        art = json.load(open(d["physical"]["fixed_b_provenance"]["path"]))
        assert "y_star_m" in art["sensitivity"]["recovered_all_frames"] and "root" not in art["sensitivity"]["recovered_all_frames"]
        for mutate in (lambda a: a["sensitivity"]["recovered_all_frames"].update(kind="argmin"),
                       lambda a: a["sensitivity"]["recovered_all_frames"].pop("y_star_m")):
            a = json.loads(json.dumps(art)); mutate(a); ap = os.path.join(td, "b.json"); json.dump(a, open(ap, "w"))
            d2 = json.loads(json.dumps(d)); d2["physical"]["fixed_b_provenance"] = {"path": ap, "sha256": R.sha256_file(ap)}
            _raises(RN.RunnerContractError, RN.verify_fixed_b_artifact, C.config_from_dict(d2))


def test_r2_safety_terminal_reaches_durable_log_and_rebuilt_buffer():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="st")
        ad.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        rep = RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        assert rep["done"] == [1] and rep["n_buffer"] == 1 and rep["n_buffer_rebuilt"] == 1     # 이전: rebuilt 0, durable 없음
        rows = [json.loads(l) for l in open(os.path.join(rdir, RN.TRANSITIONS_NAME)) if l.strip()]
        assert len(rows) == 1 and rows[0]["success"] is False and rows[0]["reward"] == -50.0 and rows[0]["sequence_id"] == 1
        recs = K.EventLedgerV3.replay(s.ledger.path)
        st = [r for r in recs if r["kind"] == "safety_terminal"][0]
        assert st["stored"] is True and st["trial_uid"] == rows[0]["trial_uid"]
        assert RN.accepted_trials(recs)[(1, 0)][::2] == ("st", False)
    # 평가(store=False) 의 안전 terminal 은 stored=False 로 기록되고 durable 에 남지 않는다
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EV.EvalAdapter(); ad.safety_at_call = {2}
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, ad)
        st = [r for r in K.EventLedgerV3.replay(ledger.path) if r["kind"] == "safety_terminal"]
        assert len(st) == 1 and st[0]["stored"] is False
        assert len(buffer) == 0 and not os.path.exists(os.path.join(td, RN.TRANSITIONS_NAME))


def test_r3_finalize_requires_durable_evidence():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, _ = TR._session(v, rdir, run_id="a1")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines()
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:-2]) + "\n")                 # sequence_end/session_end 제거
        dp = os.path.join(rdir, RN.TRANSITIONS_NAME)
        drows = open(dp, encoding="utf-8").read().splitlines()
        open(dp, "w", encoding="utf-8").write("\n".join(drows[:-1]) + "\n")                # durable 마지막 행 제거(crash window)
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        ev = RN.durable_evidence_for_sequence(rdir, K.EventLedgerV3.replay(lp), 1, n_steps=9)
        assert not ev["complete"] and ev["missing_steps"] == [8] and ev["n_matched"] == 8
        s2, _ = TR._session(v, rdir, run_id="a2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: True, stop_after=1)
        assert "durable" in str(e) and "8/9" in str(e)
        # durable 행을 되돌리면 확인 후 종결되고 증거가 원장에 남는다
        open(dp, "w", encoding="utf-8").write("\n".join(drows) + "\n")
        s3, _ = TR._session(v, rdir, run_id="a3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        fin = [r for r in K.EventLedgerV3.replay(lp) if r["kind"] == "sequence_end" and r.get("finalized_by_runner")][0]
        assert rep["finalized"] == [1] and fin["finalize_evidence"]["durable_matched"] == 9 and rep["n_buffer_rebuilt"] == 18


def test_r4_gp_loso_is_nested_and_fixed_diagnostic_is_demoted():
    arr = TA._synthetic_dev_arrays()
    model = G.fit_gp_response(arr, spec=F.fallback_spec(), seed=0, n_restarts=1)
    lo, fx = model.fit_info["dev_loso"], model.fit_info["fixed_full_data_hyperparameter_diagnostic"]
    assert lo["available"] and lo["method"].startswith("nested LOSO") and lo["n_folds"] == 8 and np.isfinite(lo["rmse_m"]) and lo["rmse_m"] < 0.03
    assert fx["available"] and "NOT a LOSO" in fx["method"]
    assert model.manifest()["fit"]["dev_loso"]["method"].startswith("nested")


def test_r5_dev_72_is_pinned_by_config():
    real = C.load_config_v3(os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    assert int(real.design["dev_panel_repeats"]) == 1
    d = synthetic_config_dict(); d["design"]["dev_panel_repeats"] = 2
    _raises(C.ConfigError, C.config_from_dict, d)
    d = synthetic_config_dict(); del d["design"]["dev_panel_repeats"]
    _raises(C.ConfigError, C.config_from_dict, d)
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"]]
        p = subprocess.run(base + ["dev", "--out-prefix", os.path.join(td, "dev2"), "--panel-repeats", "2"], capture_output=True, text=True)
        assert p.returncode != 0 and "pin" in (p.stderr + p.stdout)
        man = json.load(open(paths["manifest"])); man["seeds"]["panel_repeats"] = 2
        mp = os.path.join(td, "m2.json"); json.dump(man, open(mp, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(paths["config"]), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=paths["schedule"], schedule_manifest_path=mp, role="DEV")
        assert "panel_repeats" in str(e) or "72" in str(e)


def test_r6_commissioning_stage_values_must_be_consistent_with_config():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        d = synthetic_config_dict()
        comm = json.load(open(d["physical"]["commissioning_manifest"]["path"]))
        cases = {
            "y 밖": lambda st: st[1].update(y=999.0),
            "roll abort": lambda st: st[1].update(max_roll_deg=999.0),
            "pitch abort": lambda st: st[1].update(max_pitch_deg=4.0),                   # == 문턱도 거부
            "질량 음수": lambda st: st[1].update(total_added_g=-1.0),
            "개수 비단조": lambda st: st.append({"n_melons": 12, "total_added_g": 4800.0, "y": -0.028, "max_roll_deg": 1.0, "max_pitch_deg": 1.0}),
            "개수 상한": lambda st: st[1].update(n_melons=14),
            "질량 상한": lambda st: st[1].update(total_added_g=999999.0),
            "비유한": lambda st: st[1].update(y=float("nan")),
        }
        for name, mutate in cases.items():
            m = json.loads(json.dumps(comm)); mutate(m["stages"]); m["manifest_sha256"] = _body_sha(m)
            cp = os.path.join(td, f"c_{abs(hash(name))}.json"); json.dump(m, open(cp, "w"))
            d3 = json.loads(json.dumps(d)); d3["physical"]["commissioning_manifest"] = {"path": cp, "sha256": R.sha256_file(cp)}
            c3 = os.path.join(td, f"c_{abs(hash(name))}.yaml"); yaml.safe_dump(d3, open(c3, "w"))
            e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c3), registry_path=paths["registry"], split_path=paths["split"],
                        schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
            assert "commissioning" in str(e), (name, str(e))
        v = TR._verify(paths)                                                         # 정상 합성본은 통과
        assert v.role == "DEV"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
