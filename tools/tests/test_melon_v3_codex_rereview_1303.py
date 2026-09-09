#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Codex 2026-09-09 13:03 2차 재검토 회귀 — 하드웨어 없음.
Blocker A: continue 전 소비 prefix 전체 durable 대조(결손 → continue 금지, L0 재시작만) · Blocker B: 종결 없는 안전 terminal 은 자동 재실행 금지
(durable 있으면 확인 후 failed=true 종결, 없으면 명시 결정 요구) · R1 n==72·available is True · R6 정수 개수·비음수 각도·L0 added 0·base+added≤total
· config 질량 상한 정합 · R5 freeze 는 verify_inputs(DEV manifest) 통과 schedule 만."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml                                                              # noqa: E402
import test_melon_v3_eval as EV                                          # noqa: E402
import test_melon_v3_runner as TR                                        # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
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


def _cut_ledger_after(lp, kind, step_idx):
    lines = open(lp, encoding="utf-8").read().splitlines()
    keep = []
    for l in lines:
        keep.append(l)
        r = json.loads(l)
        if r["kind"] == kind and r.get("step_idx") == step_idx:
            break
    open(lp, "w", encoding="utf-8").write("\n".join(keep) + "\n")


def test_blocker_a_continue_requires_full_durable_prefix():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, _ = TR._session(v, rdir, run_id="a1")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        # 원장은 step 4 step_final 까지, durable 은 step 0~3 만 — "step_final 직후 durable 실패" 창
        _cut_ledger_after(s.ledger.path, "step_final", 4)
        dp = os.path.join(rdir, RN.TRANSITIONS_NAME)
        rows = [l for l in open(dp, encoding="utf-8").read().splitlines() if l.strip()]
        open(dp, "w", encoding="utf-8").write("\n".join(r for r in rows if json.loads(r)["step_idx"] <= 3) + "\n")
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        recs = K.EventLedgerV3.replay(s.ledger.path)
        assert RN.progress_from_ledger(recs, schedule_sha256=s.ccfg.schedule_sha256)[1].last_consumed_step == 4
        ev = RN.durable_evidence_for_sequence(rdir, recs, 1, n_steps=5)
        assert not ev["complete"] and ev["missing_steps"] == [4]
        # 운영자가 어떤 답을 해도 continue 는 일어나지 않는다: 재시작 거절 → 중단
        s2, ad2 = TR._session(v, rdir, run_id="a2")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: False, stop_after=1)
        assert ad2.set_calls == []
        recs = K.EventLedgerV3.replay(s.ledger.path)
        assert any(r["kind"] == "evidence_flush_failed" and r.get("reason") == "continue_refused_durable_prefix_incomplete" for r in recs)
        # 재시작 수락 → L0 부터, continue 아님; 채택표는 새 시도만; buffer 9(과거 0~3 은 끊긴다)
        s3, _ = TR._session(v, rdir, run_id="a3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        assert rep["restarted"] == [1] and rep["done"] == [1] and rep["continued"] == [] and rep["n_buffer_rebuilt"] == 9
        acc = RN.accepted_trials(K.EventLedgerV3.replay(s.ledger.path))
        assert all(acc[(1, k)][0] == "a3" for k in range(9))


def test_blocker_b_open_safety_terminal_is_never_auto_rerun():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="t1")
        ad.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines()
        assert [json.loads(l)["kind"] for l in lines[-2:]] == ["sequence_end", "session_end"]
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:-2]) + "\n")       # terminal 뒤 종결 기록 실패 창
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        pr = RN.progress_from_ledger(K.EventLedgerV3.replay(lp), schedule_sha256=s.ccfg.schedule_sha256)[1]
        assert pr.open_terminal_step == 0 and not pr.ended
        # (1) durable 에 −50 행이 있다 → 자동 재실행 없이 확인 뒤 failed=true 종결, penalty 보존
        s2, ad2 = TR._session(v, rdir, run_id="t2")
        rep = RN.run_dev_collection(s2, confirm=lambda m: True, stop_after=1)
        assert rep["finalized"] == [1] and rep["done"] == [2] and ad2.set_calls and rep["n_buffer_rebuilt"] == 10   # 1(−50) + 9
        recs = K.EventLedgerV3.replay(lp)
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1]
        assert len(end1) == 1 and end1[0]["failed"] is True and end1[0]["finalize_evidence"]["reason"] == "open_safety_terminal"
        assert RN.accepted_trials(recs)[(1, 0)][::2] == ("t1", False)
        # (2) durable 에도 없다 → 명시적 결정 요구(confirm 이 True 여도 자동 진행 금지), 장치 호출 0
        rdir2 = os.path.join(td, "res2")
        s3, ad3 = TR._session(v, rdir2, run_id="u1")
        ad3.raise_on_drive = EV.SafetyLimitExceeded("roll 9.0 (injected)")
        RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        lp2 = s3.ledger.path
        l2 = open(lp2, encoding="utf-8").read().splitlines(); open(lp2, "w", encoding="utf-8").write("\n".join(l2[:-2]) + "\n")
        os.remove(os.path.join(rdir2, RN.TRANSITIONS_NAME)); os.remove(os.path.join(rdir2, RN.BUFFER_NAME))
        s4, ad4 = TR._session(v, rdir2, run_id="u2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s4, confirm=lambda m: True, stop_after=1)
        assert "durable log 에 −50 행이 없다" in str(e) and ad4.set_calls == []


def test_blocker_b2_open_terminal_finalize_requires_full_prefix():
    """Codex 13:31: terminal 행이 있어도 앞선 성공행(prefix) 결손이면 종결하지 않는다 — 장치 호출 0, sequence_end 미생성."""
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, ad = TR._session(v, rdir, run_id="p1")
        orig = ad.drive_forward
        n_drive = {"n": 0}
        def drive():
            n_drive["n"] += 1
            if n_drive["n"] == 5:                                                   # step 4 의 drive(5번째) 에서 안전 terminal
                raise EV.SafetyLimitExceeded("roll 9.0 (injected)")
            return orig()
        ad.drive_forward = drive
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        lp = s.ledger.path
        recs = K.EventLedgerV3.replay(lp)
        assert [r for r in recs if r["kind"] == "safety_terminal"][0]["step_idx"] == 4
        lines = open(lp, encoding="utf-8").read().splitlines(); open(lp, "w", encoding="utf-8").write("\n".join(lines[:-2]) + "\n")
        dp = os.path.join(rdir, RN.TRANSITIONS_NAME)
        rows = [l for l in open(dp, encoding="utf-8").read().splitlines() if l.strip()]
        open(dp, "w", encoding="utf-8").write("\n".join(r for r in rows if json.loads(r)["step_idx"] != 2) + "\n")   # 중간 prefix 한 행 결손
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))
        s2, ad2 = TR._session(v, rdir, run_id="p2")
        e = _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: True, stop_after=1)
        assert "prefix" in str(e) and "[2]" in str(e) and ad2.set_calls == []
        recs2 = K.EventLedgerV3.replay(lp)
        assert not any(r["kind"] == "sequence_end" and r["sequence_id"] == 1 for r in recs2)
        # 결손 행을 되돌리면 종결(prefix_verified 0..4, stored_transitions 5) 되고 buffer 5 + 다음 sequence 9 = 14
        open(dp, "w", encoding="utf-8").write("\n".join(rows) + "\n")
        s3, _ = TR._session(v, rdir, run_id="p3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        end1 = [r for r in K.EventLedgerV3.replay(lp) if r["kind"] == "sequence_end" and r["sequence_id"] == 1][0]
        assert rep["finalized"] == [1] and end1["stored_transitions"] == 5 and end1["finalize_evidence"]["prefix_verified"] == [0, 1, 2, 3, 4]
        assert rep["n_buffer_rebuilt"] == 14
        # durable 이 원장보다 먼저: 안전 terminal 원장 이벤트가 있으면 durable −50 행은 반드시 있다(정상 경로)
        rows3 = [json.loads(l) for l in open(dp, encoding="utf-8").read().splitlines() if l.strip()]
        assert any(r["sequence_id"] == 1 and r["step_idx"] == 4 and r["success"] is False for r in rows3)


def test_r1_residual_n72_and_available_required():
    d = synthetic_config_dict()
    art = json.load(open(d["physical"]["fixed_b_provenance"]["path"]))
    with tempfile.TemporaryDirectory() as td:
        for name, mutate in (("n71", lambda a: a["sensitivity"]["recovered_all_frames"].update(n=71)),
                             ("noavail", lambda a: a["sensitivity"]["recovered_all_frames"].pop("available")),
                             ("availfalse", lambda a: a["sensitivity"]["recovered_all_frames"].update(available=False))):
            a = json.loads(json.dumps(art)); mutate(a); ap = os.path.join(td, f"{name}.json"); json.dump(a, open(ap, "w"))
            d2 = json.loads(json.dumps(d)); d2["physical"]["fixed_b_provenance"] = {"path": ap, "sha256": R.sha256_file(ap)}
            _raises(RN.RunnerContractError, RN.verify_fixed_b_artifact, C.config_from_dict(d2))
        RN.verify_fixed_b_artifact(C.config_from_dict(d))


def test_r6_residual_values_and_config_mass_consistency():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        d = synthetic_config_dict()
        comm = json.load(open(d["physical"]["commissioning_manifest"]["path"]))
        cases = {"fractional": lambda st: st[1].update(n_melons=12.5), "fractional0": lambda st: st[0].update(n_melons=0.5),
                 "negative_angles": lambda st: st[1].update(max_roll_deg=-999.0, max_pitch_deg=-999.0),
                 "l0_added": lambda st: st[0].update(total_added_g=100.0),
                 "total_mass": lambda st: st[1].update(total_added_g=4800.0)}         # base 9 + 4.8 = 13.8 > (아래에서 total 을 13 으로 낮춤)
        for name, mutate in cases.items():
            m = json.loads(json.dumps(comm)); mutate(m["stages"]); m["manifest_sha256"] = _body_sha(m)
            cp = os.path.join(td, f"{name}.json"); json.dump(m, open(cp, "w"))
            d3 = json.loads(json.dumps(d)); d3["physical"]["commissioning_manifest"] = {"path": cp, "sha256": R.sha256_file(cp)}
            if name == "total_mass":
                d3["physical"]["max_total_logged_mass_kg"] = 13.0; d3["physical"]["max_added_mass_kg"] = 4.0      # config 자체는 정합(9+4≤13)
            c3 = os.path.join(td, f"{name}.yaml"); yaml.safe_dump(d3, open(c3, "w"))
            e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c3), registry_path=paths["registry"], split_path=paths["split"],
                        schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
            assert "commissioning" in str(e), (name, str(e))
    # config 자체: base + max_added > max_total 이면 로드 거부
    bad = synthetic_config_dict(); bad["physical"]["max_total_logged_mass_kg"] = 13.0            # 9 + 5 > 13
    _raises(C.ConfigError, C.config_from_dict(bad).validate_physical)          # READY 검사(require_ready) 경로에서 거부


def test_r5_residual_freeze_requires_verified_dev_schedule():
    import test_melon_v3_offline as OFF
    from payload_rl import melon_features_v3 as F
    from payload_rl import melon_train_v3 as T
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res"); s, _ = TR._session(v, rdir, run_id="d1")
        RN.run_dev_collection(s, confirm=lambda m: True)
        buf = os.path.join(rdir, RN.BUFFER_NAME); cfg = C.load_config_v3(paths["config"])
        gp_out = os.path.join(td, "gp.json")
        p = subprocess.run([PY, f"{ROOT}/tools/train_gp_baseline_v3.py", "--buffer", buf, "--config", paths["config"], "--out", gp_out, "--restarts", "1"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        bufobj, meta, data = T.load_v3_buffer(buf)
        design = dict(synthetic_config_dict()["design"], steps=5, hidden=16, batch_size=16)
        T.full_report(data, bufobj, meta, spec=F.fallback_spec(), design=design, delta_y_limit=0.02, dataset_sha256=T.sha256_file(buf),
                      schedule_sha256=str(meta["schedule_sha256"]), out_dir=os.path.join(td, "train"), quick=True)
        ens = os.path.join(td, "train", "c_median_ensemble_manifest.json")
        # 자기일관적으로 변조한 CSV+manifest(행 hash 갱신) 는 buffer 와 hash 가 달라 어차피 거부되지만, 같은 행 hash 를 갖는 "manifest 없는 CSV" 경로도 없다:
        # manifest 를 변조(seeds.panel_repeats=2) 하면 verify_inputs 가 거부 → 동결 거부
        man = json.load(open(paths["manifest"])); man["seeds"]["panel_repeats"] = 2; mp = os.path.join(td, "m2.json"); json.dump(man, open(mp, "w"))
        _raises(RN.RunnerContractError, RN.freeze_training_artifacts, config=cfg, registry_path=paths["registry"], split_path=paths["split"], dev_buffer_path=buf,
                dev_schedule_path=paths["schedule"], dev_schedule_manifest_path=mp, ensemble_manifest_path=ens, gp_manifest_path=gp_out)
        tm = RN.freeze_training_artifacts(config=cfg, registry_path=paths["registry"], split_path=paths["split"], dev_buffer_path=buf,
                                          dev_schedule_path=paths["schedule"], dev_schedule_manifest_path=paths["manifest"], ensemble_manifest_path=ens, gp_manifest_path=gp_out)
        assert tm["dev_schedule_verified"]["n_rows"] == 72 and tm["dev_schedule_manifest_sha256"] == R.sha256_file(paths["manifest"])
        # CLI: manifest 기본 경로 추론 + 없는 manifest 면 거부
        out = os.path.join(td, "frozen.json")
        cmd = [PY, f"{ROOT}/tools/freeze_training_artifacts_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
               "--dev-buffer", buf, "--dev-schedule", paths["schedule"], "--ensemble-manifest", ens, "--gp-manifest", gp_out, "--out", out]
        p = subprocess.run(cmd, capture_output=True, text=True); assert p.returncode == 0, p.stderr
        assert subprocess.run(cmd[:-1] + [out + "2", "--dev-schedule-manifest", os.path.join(td, "nope.json")], capture_output=True).returncode == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
