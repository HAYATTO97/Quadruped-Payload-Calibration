#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Codex 2026-09-09 02:36 3팔 검토 R1~R6 회귀 테스트 — 하드웨어 없음.
R1 런처 GP/training manifest 전달 · R2 B 팔 terminal 도 dead 전이(crash 없음) · R3 frozen training manifest(파일 hash 재계산·변조 거부)
· R4 buffer↔config/feature 결합(학습 CLI 거부) · 항목4 GP 진단(경계·LOSO·지원 거리, 원장 policy_diagnostics) · 항목5 manifest 위치표."""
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
import test_melon_v3_runtime as RT                                       # noqa: E402
import test_melon_v3_three_arm as TA                                     # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_eval_v3 as E                                # noqa: E402
from payload_rl import melon_features_v3 as F                            # noqa: E402
from payload_rl import melon_gp_baseline_v3 as G                         # noqa: E402
from payload_rl import melon_registry_v3 as R                            # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl import melon_sequence_v3 as S                            # noqa: E402
from payload_rl import melon_train_v3 as T                               # noqa: E402

PY = sys.executable


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


# ── R2 ──────────────────────────────────────────────────────────────────────
def test_r2_b_terminal_marks_b_unavailable_and_others_continue():
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        ad = EV.EvalAdapter()
        first = [r for r in unseen if r.sequence_id == 1]
        order = first[0].pair_order
        ad.safety_at_call = {3 + order.index("B") + 1}                   # stage1 의 B drive
        col, buffer, ledger, ev = EV._run(td, unseen, ccfg, ad)          # 이전엔 OperatorConfirmationRequired 로 crash
        o1 = [s for s in ev.stages if s.sequence_id == 1]
        assert o1[0].complete and o1[1].arms["B"]["status"] == "safety_terminal"
        assert all(s.arms["B"]["status"] == "structurally_unavailable" for s in o1[2:])
        assert all(s.arms["G"]["status"] == "ok" and s.arms["C"]["status"] == "ok" for s in o1[1:])
        recs = K.EventLedgerV3.replay(ledger.path)
        end1 = [r for r in recs if r["kind"] == "sequence_end" and r["sequence_id"] == 1][0]
        assert end1["failed"] and end1["arms_failed"] == ["B"]
        rep = E.analyze_pairs(ev.stages, role="UNSEEN", records=recs)
        assert rep["accounting"]["per_arm_action_failure_orders"]["B"] == [1] and rep["primary"]["n_pairs"] == 3
        assert rep["arm_contrasts"]["C-G"]["n_pairs"] == 4                # B 무관 대비는 4 order 모두 완전


# ── 항목 5 ───────────────────────────────────────────────────────────────────
def test_item5_manifest_position_counts_and_orders():
    cfg, sc, reg, split = TA._ctx()
    for rows, role in ((S.build_mixed_schedule(reg, split, sc, perm_seed=5), S.ROLE_MIXED), (S.build_unseen_schedule(reg, split, sc, row_seed=9), S.ROLE_UNSEEN)):
        man = S.schedule_manifest(rows, split=split, cfg=sc, seeds={}, role=role)
        pc = man["arm_position_counts"]
        assert set(pc) == {"B", "G", "C"} and all(len(v) == 3 and sum(v) == 4 and min(v) >= 1 for v in pc.values())
        assert len(man["arm_orders_by_sequence"]) == 4 and all(sorted(o) == ["B", "C", "G"] for o in man["arm_orders_by_sequence"].values())
        for pos in range(3):
            assert sum(pc[a][pos] for a in pc) == 4


# ── 항목 4 ───────────────────────────────────────────────────────────────────
def test_item4_gp_diagnostics_and_ledger_policy_diagnostics():
    arr = TA._synthetic_dev_arrays()
    model = G.fit_gp_response(arr, spec=F.fallback_spec(), seed=0, n_restarts=1)
    fi = model.fit_info
    assert isinstance(fi["hyperparameter_bound_hits"], list) and fi["dev_loso"]["available"] and fi["dev_loso"]["n_folds"] == 8
    assert fi["dev_loso"]["rmse_m"] < 0.02 and "success_rows_only_caveat" in fi
    ctl = G.GpGreedyController(model, bounds=S.ResidualBoundsV3(0.02, -0.06, 0.0), carried_index=2)
    ctl(np.array([0.3, 1.2, 0.0], np.float32))                              # 상한에서 delta 만큼만 → 후보 하한 도달
    lc = ctl.last_choice
    assert lc["bound_hit"] == "lo" and lc["n_candidates"] == 21 and lc["support_min_dist_std"] >= 0 and "pred_sd_m" in lc
    # collector 원장: G 의 action_proposed 에 policy_diagnostics 가 실린다 (C 는 콜러블에 last_choice 가 없으면 None)
    cfg, sc, reg, split, unseen, ccfg = EV._unseen_ctx()
    with tempfile.TemporaryDirectory() as td:
        col, buffer, ledger = RT._collector(td, ccfg, EV.EvalAdapter(), policies={"C": lambda s: -0.003, "G": ctl})
        col.open_session(run_id="diag", role="UNSEEN", n_rows=len(unseen))
        E.PairedEvaluatorV3(col).run_order([r for r in unseen if r.sequence_id == 1])
        col.close_session(complete=True)
        props = [r for r in K.EventLedgerV3.replay(ledger.path) if r["kind"] == "action_proposed"]
        g = [r for r in props if r["condition"] == "G"]; c = [r for r in props if r["condition"] == "C"]
        assert g and all(isinstance(r["policy_diagnostics"], dict) and "bound_hit" in r["policy_diagnostics"] for r in g)
        assert c and all(r["policy_diagnostics"] is None for r in c)


# ── R3 + R4 + R1 ─────────────────────────────────────────────────────────────
def _unseen_paths(td, paths):
    base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"]]
    p = subprocess.run(base + ["unseen", "--out-prefix", os.path.join(td, "unseen")], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    return {**paths, "schedule": os.path.join(td, "unseen.csv"), "manifest": os.path.join(td, "unseen_manifest.json")}


def test_r3_r4_frozen_training_manifest_binding_and_launch_gate():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "dev_collect")
        s, _ = TR._session(v, rdir, run_id="dev1")
        rep = RN.run_dev_collection(s, confirm=lambda m: True)
        assert rep["complete"] and rep["n_buffer_rebuilt"] == 72
        buf = os.path.join(rdir, RN.BUFFER_NAME)
        _, meta = __import__("payload_rl.melon_buffer", fromlist=["x"]).MelonReplayBufferV2.load(buf)
        # R4: runner 산출 buffer 는 config/feature/g2 결합 정보를 갖고, 검사에 통과한다
        cfg = C.load_config_v3(paths["config"])
        assert meta["config_sha256"] == cfg.sha256 and meta["features"]["feature_names"] == list(F.fallback_spec().names)
        T.assert_buffer_bound_to_config(meta, config_sha256=cfg.sha256, spec=F.fallback_spec())
        _raises(T.TrainingContractErrorV3, T.assert_buffer_bound_to_config, meta, config_sha256="0" * 64, spec=F.fallback_spec())
        other = F.FeatureSpecV3(indices=(0, 1, 30), names=("roll_deg", "yaw_deg", "carried_y"), source="fallback", fallback_used=True)
        _raises(T.TrainingContractErrorV3, T.assert_buffer_bound_to_config, meta, config_sha256=cfg.sha256, spec=other)   # 같은 차원 다른 feature
        _raises(T.TrainingContractErrorV3, T.assert_buffer_bound_to_config, {**meta, "features": None}, config_sha256=cfg.sha256, spec=F.fallback_spec())
        # 결합 정보 없는 buffer 는 학습 CLI 가 거부한다
        from payload_rl.melon_buffer import MelonReplayBufferV2
        bare = os.path.join(td, "bare.npz"); b0, _ = MelonReplayBufferV2.load(buf); b0.save(bare, extra_manifest={"schedule_sha256": meta["schedule_sha256"]})
        p = subprocess.run([PY, f"{ROOT}/tools/train_gp_baseline_v3.py", "--buffer", bare, "--config", paths["config"], "--out", os.path.join(td, "x.json"), "--restarts", "1"],
                           capture_output=True, text=True)
        assert p.returncode != 0 and "config_sha256" in p.stderr
        # 학습: GP(CLI) + C ensemble(in-process quick)
        gp_out = os.path.join(td, "train", "gp_response_manifest.json")
        p = subprocess.run([PY, f"{ROOT}/tools/train_gp_baseline_v3.py", "--buffer", buf, "--config", paths["config"], "--out", gp_out, "--restarts", "1"],
                           capture_output=True, text=True); assert p.returncode == 0, p.stderr
        gp_rep = json.loads(p.stdout); assert gp_rep["dev_loso"]["available"] and isinstance(gp_rep["hyperparameter_bound_hits"], list)
        bufobj, meta2, data = T.load_v3_buffer(buf)
        design = dict(synthetic_config_dict()["design"], steps=5, hidden=16, batch_size=16)
        T.full_report(data, bufobj, meta2, spec=F.fallback_spec(), design=design, delta_y_limit=0.02, dataset_sha256=T.sha256_file(buf),
                      schedule_sha256=str(meta2["schedule_sha256"]), out_dir=os.path.join(td, "train"), quick=True)
        ens_out = os.path.join(td, "train", "c_median_ensemble_manifest.json"); assert os.path.exists(ens_out)
        # R3: 동결 — 정상
        tm = RN.freeze_training_artifacts(config=cfg, registry_path=paths["registry"], split_path=paths["split"], dev_buffer_path=buf,
                                          dev_schedule_path=paths["schedule"], dev_schedule_manifest_path=paths["manifest"], ensemble_manifest_path=ens_out, gp_manifest_path=gp_out)
        assert tm["dev_buffer_sha256"] == T.sha256_file(buf) and set(tm["artifacts"]) == {"ensemble", "gp"} and tm["dev_schedule_sha256"] == meta["schedule_sha256"]
        # R3: 자기 선언 dataset_sha 가 다른 GP(다른 DEV artifact) 는 서명이 유효해도 동결 거부
        raw = json.load(open(gp_out)); raw["dataset_sha256"] = "d" * 64; raw["model_sha256"] = G.body_sha256(raw)
        fake_gp = os.path.join(td, "fake_gp.json"); json.dump(raw, open(fake_gp, "w"))
        e = _raises(RN.RunnerContractError, RN.freeze_training_artifacts, config=cfg, registry_path=paths["registry"], split_path=paths["split"],
                    dev_buffer_path=buf, dev_schedule_path=paths["schedule"], dev_schedule_manifest_path=paths["manifest"], ensemble_manifest_path=ens_out, gp_manifest_path=fake_gp)
        assert "dataset/schedule" in str(e)
        # CLI 동결 + 덮어쓰기 거부
        tm_path = os.path.join(td, "train", "frozen_training_manifest_v3.json")
        cmd = [PY, f"{ROOT}/tools/freeze_training_artifacts_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
               "--dev-buffer", buf, "--dev-schedule", paths["schedule"], "--ensemble-manifest", ens_out, "--gp-manifest", gp_out, "--out", tm_path]
        p = subprocess.run(cmd, capture_output=True, text=True); assert p.returncode == 0, p.stderr
        assert subprocess.run(cmd, capture_output=True).returncode == 3
        # verify: UNSEEN 입력과 대조 통과; GP 파일이 바뀌면(파일 hash) 거부; 본문 변조 거부
        up = _unseen_paths(td, paths); vu = TR._verify(up, role="UNSEEN")
        prov = RN.verify_training_manifest(tm_path, vu, ensemble_manifest_path=ens_out, gp_manifest_path=gp_out)
        assert prov["training_manifest_sha256"] == json.load(open(tm_path))["training_manifest_sha256"]
        _raises(RN.RunnerContractError, RN.verify_training_manifest, tm_path, vu, ensemble_manifest_path=ens_out, gp_manifest_path=fake_gp)
        tampered = json.load(open(tm_path)); tampered["dev_buffer_sha256"] = "0" * 64; tp = os.path.join(td, "tampered.json"); json.dump(tampered, open(tp, "w"))
        _raises(RN.RunnerContractError, RN.verify_training_manifest, tp, vu, ensemble_manifest_path=ens_out, gp_manifest_path=gp_out)
        # 로더도 frozen 지문과 대조한다
        _raises(RN.RunnerContractError, RN.load_policy_from_gp, gp_out, bounds=RN.collection_config(vu).bounds, spec=F.fallback_spec(),
                expected_dataset_sha256="0" * 64)
        ctl, _ = RN.load_policy_from_gp(gp_out, bounds=RN.collection_config(vu).bounds, spec=F.fallback_spec(),
                                        expected_dataset_sha256=tm["dev_buffer_sha256"], expected_schedule_sha256=tm["dev_schedule_sha256"])
        assert callable(ctl) and hasattr(ctl, "last_choice")
        # R1/R3: CLI dry-run — training manifest 없으면 rc 3, 있으면 provenance 에 동결 지문
        sha = R.sha256_file(up["schedule"])
        base = [PY, f"{ROOT}/tools/run_melon_v3.py", "--config", up["config"], "--registry", up["registry"], "--split", up["split"], "--role", "unseen",
                "--schedule", up["schedule"], "--schedule-manifest", up["manifest"], "--schedule-sha256", sha, "--result-dir", os.path.join(td, "never"),
                "--run-id", "dry", "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--ensemble-manifest", ens_out, "--gp-manifest", gp_out, "--dry-run"]
        p = subprocess.run(base, capture_output=True, text=True); assert p.returncode == 3 and "training-manifest" in p.stderr
        p = subprocess.run(base + ["--training-manifest", tm_path], capture_output=True, text=True); assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        pv = out["provenance"]
        assert pv["training_manifest_sha256"] == tm["training_manifest_sha256"] and pv["gp_model_sha256"] and pv["ensemble_dataset_sha256"] == tm["dev_buffer_sha256"]
        p = subprocess.run(base + ["--training-manifest", tm_path, "--gp-manifest", fake_gp], capture_output=True, text=True); assert p.returncode == 3
        assert not os.path.exists(os.path.join(td, "never"))
        # R1: 런처가 GP/TRAINING manifest 를 전달한다(문자열 검사 — 실행은 rc 4/5 게이트가 막는다)
        sh = open(f"{ROOT}/scripts/s2_melon_v3.sh").read()
        assert '--gp-manifest "$GP_MANIFEST"' in sh and '--training-manifest "$TRAINING_MANIFEST"' in sh


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
