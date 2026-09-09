#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 단계 5: 합성 fixture 로 registry→split→schedule→(가짜 어댑터) DEV 수집→학습 CLI→ensemble 로드→
UNSEEN 짝 평가→분석 CLI 까지 end-to-end dry-run(/tmp), 런처 --check(READY=YES 합성 config 에서도 무쓰기),
clean archive(git archive HEAD + 새 v3 파일 복사) import. 실측·ROS·로봇 없음."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import test_melon_v3_runtime as RT                                # noqa: E402
from payload_rl import melon_config_v3 as C                          # noqa: E402
from melon_v3_fixtures import synthetic_config_dict, synthetic_registry_dict  # noqa: E402
from payload_rl import melon_collect_v3 as K                      # noqa: E402
from payload_rl import melon_eval_v3 as E                         # noqa: E402
from payload_rl import melon_features_v3 as F                     # noqa: E402
from payload_rl import melon_policy1d_v3 as P                     # noqa: E402
from payload_rl import melon_sequence_v3 as S                     # noqa: E402
from payload_rl.melon_buffer import MelonReplayBufferV2           # noqa: E402

PY = sys.executable
V3_FILES = [
    "payload_rl/payload_rl/melon_registry_v3.py", "payload_rl/payload_rl/melon_config_v3.py",
    "payload_rl/payload_rl/melon_sequence_v3.py", "payload_rl/payload_rl/melon_features_v3.py",
    "payload_rl/payload_rl/melon_collect_v3.py", "payload_rl/payload_rl/melon_ros_adapter_v3.py",
    "payload_rl/payload_rl/melon_policy1d_v3.py", "payload_rl/payload_rl/melon_train_v3.py",
    "payload_rl/payload_rl/melon_eval_v3.py", "payload_rl/payload_rl/melon_marker_source_v3.py",
    "payload_rl/payload_rl/melon_runner_v3.py", "payload_rl/payload_rl/melon_gp_baseline_v3.py",
    "payload_rl/config/melon_sequence_v3.yaml",
    "tools/register_melons_v3.py", "tools/make_melon_schedule_v3.py", "tools/train_melon_v3.py", "tools/melon_preflight_v3.py",
    "tools/analyze_melon_v3.py", "tools/melon_monitor_v3.py", "tools/run_melon_v3.py", "tools/melon_commissioning_v3.py", "tools/train_gp_baseline_v3.py",
    "tools/freeze_training_artifacts_v3.py", "tools/melon_marker_parity_v3.py", "scripts/s2_melon_v3.sh",
]


def _run(cmd, **kw):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, **kw)
    return p


def test_end_to_end_dry_run_with_clis():
    with tempfile.TemporaryDirectory() as td:
        reg_path = os.path.join(td, "registry.json")
        json.dump(synthetic_registry_dict(), open(reg_path, "w"))
        cfg_path = os.path.join(td, "cfg.yaml")
        yaml.safe_dump(synthetic_config_dict(), open(cfg_path, "w"), allow_unicode=True)
        # registry 템플릿(빈 값) 은 validate 가 거부해야 한다
        tpl = os.path.join(td, "tpl.json")
        assert _run([PY, f"{ROOT}/tools/register_melons_v3.py", "template", "--out", tpl]).returncode == 0
        assert _run([PY, f"{ROOT}/tools/register_melons_v3.py", "validate", "--registry", tpl]).returncode != 0
        # validate + split
        assert _run([PY, f"{ROOT}/tools/register_melons_v3.py", "validate", "--registry", reg_path]).returncode == 0
        split_path = os.path.join(td, "split.json")
        p = _run([PY, f"{ROOT}/tools/register_melons_v3.py", "split", "--registry", reg_path, "--out", split_path]); assert p.returncode == 0, p.stderr
        assert _run([PY, f"{ROOT}/tools/register_melons_v3.py", "split", "--registry", reg_path, "--out", split_path]).returncode != 0  # 덮어쓰기 거부
        # launcher --check with READY=YES synthetic config: rc 0, writes nothing
        before = set(os.listdir(td))
        p = _run(["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--check", "--config", cfg_path, "--registry", reg_path, "--split", split_path], cwd=td)
        assert p.returncode == 0, p.stdout + p.stderr
        assert "READY=YES" in p.stdout and set(os.listdir(td)) == before
        # run 모드: MELON_V3_ALLOW_ROS 없음 → 거부(3)
        p = _run(["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--run", "--config", cfg_path, "--registry", reg_path, "--split", split_path,
                  "--role", "dev", "--schedule", "x", "--result-dir", td, "--approve", "x"], cwd=td)
        assert p.returncode == 3
        # schedules via CLI
        base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", cfg_path, "--registry", reg_path, "--split", split_path]
        for role in ("dev", "mixed", "unseen"):
            p = _run(base + [role, "--out-prefix", os.path.join(td, role)]); assert p.returncode == 0, p.stderr
            assert os.path.exists(os.path.join(td, f"{role}.csv")) and os.path.exists(os.path.join(td, f"{role}_manifest.json"))
        dev = S.read_schedule_csv(os.path.join(td, "dev.csv")); unseen = S.read_schedule_csv(os.path.join(td, "unseen.csv"))
        man = json.load(open(os.path.join(td, "dev_manifest.json")))
        assert man["n_rows"] == 72 and man["schedule_sha256"] == S.schedule_sha256(dev) and man["target_balance"]["all_steps_within_one"]
        # DEV 수집 (가짜 어댑터)
        cfg, sc, reg, split, _, ccfg = RT._ctx()
        ccfg = K.CollectionConfigV3(**{**ccfg.__dict__, "schedule_sha256": S.schedule_sha256(dev)})
        cdir = os.path.join(td, "collect"); os.makedirs(cdir)
        ad = RT.FakeAdapter(); ad.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2, 28)
        col, buffer, ledger = RT._collector(cdir, ccfg, ad)
        col.open_session(run_id="e2e", role="DEV", n_rows=72)
        for sid in range(1, 9):
            col.run_sequence([r for r in dev if r.sequence_id == sid])
        col.close_session(complete=True)
        buf_path = os.path.join(td, "dev_buffer.npz")
        from melon_v3_fixtures import buffer_binding_manifest
        buffer.save(buf_path, extra_manifest={"schedule_sha256": ccfg.schedule_sha256, "registry_sha256": split.registry_sha256,
                                              "split_sha256": split.manifest()["split_sha256"], **buffer_binding_manifest(C.load_config_v3(cfg_path))})
        # 학습 CLI (quick)
        out = os.path.join(td, "train")
        p = _run([PY, f"{ROOT}/tools/train_melon_v3.py", "--buffer", buf_path, "--config", cfg_path, "--out-dir", out, "--quick"])
        assert p.returncode == 0, p.stderr
        rep = json.load(open(os.path.join(out, "train_report_v3.json")))
        assert rep["final_adaptive_c"]["n_members"] == 5 and rep["fallback_features_used"] is True
        assert _run([PY, f"{ROOT}/tools/train_melon_v3.py", "--buffer", buf_path, "--config", cfg_path, "--out-dir", out]).returncode != 0  # 덮어쓰기 거부
        # ensemble 로드 → C 정책으로 UNSEEN 짝 평가
        ens, em = P.load_ensemble(os.path.join(out, "c_median_ensemble_manifest.json"))
        norm_mean, norm_std = np.asarray(em["normalization"]["mean"], np.float32), np.asarray(em["normalization"]["std"], np.float32)
        policy = lambda s: ens.delta_y((np.asarray(s, np.float32) - norm_mean) / norm_std)
        edir = os.path.join(td, "eval"); os.makedirs(edir)
        ccfg_tu = K.CollectionConfigV3(**{**ccfg.__dict__, "schedule_sha256": S.schedule_sha256(unseen)})
        col2, buf2, led2 = RT._collector(edir, ccfg_tu, RT.FakeAdapter(), policy=policy, policies={"G": lambda st: -0.001})   # G: 합성 대리(GP 는 별도 테스트)
        col2.open_session(run_id="e2e_unseen", role="UNSEEN", n_rows=len(unseen))
        ev = E.PairedEvaluatorV3(col2)
        for sid in sorted({r.sequence_id for r in unseen}):
            ev.run_order([r for r in unseen if r.sequence_id == sid])
        col2.close_session(complete=True)
        assert len(ev.stages) == 36 and len(buf2) == 0
        arep = os.path.join(td, "analysis_unseen.json")
        p = _run([PY, f"{ROOT}/tools/analyze_melon_v3.py", "--ledger", led2.path, "--role", "UNSEEN", "--out", arep]); assert p.returncode == 0, p.stderr
        a = json.load(open(arep))
        assert a["primary"]["n_pairs"] == 4 and a["accounting"]["complete_pairs"] == 4
        # 모니터 --once
        p = _run([PY, f"{ROOT}/tools/melon_monitor_v3.py", "--result-dir", edir, "--schedule", os.path.join(td, "unseen.csv"), "--once"])
        assert p.returncode == 0 and "회계" in p.stdout


def test_clean_archive_import_of_v3_modules():
    with tempfile.TemporaryDirectory() as td:
        arch = os.path.join(td, "arch"); os.makedirs(arch)
        p = subprocess.run(f"git -C {ROOT} archive HEAD | tar -x -C {arch}", shell=True, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        for rel in V3_FILES:                     # 미커밋 v3 파일을 archive 위에 복사 (커밋 후엔 불필요)
            dst = os.path.join(arch, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, rel), dst)
        code = ("import sys; sys.path.insert(0, 'payload_rl');"
                "import payload_rl.melon_registry_v3, payload_rl.melon_config_v3, payload_rl.melon_sequence_v3,"
                "payload_rl.melon_features_v3, payload_rl.melon_collect_v3, payload_rl.melon_ros_adapter_v3,"
                "payload_rl.melon_policy1d_v3, payload_rl.melon_train_v3, payload_rl.melon_eval_v3, payload_rl.melon_marker_source_v3,"
                "payload_rl.melon_runner_v3, payload_rl.melon_gp_baseline_v3;"
                "from payload_rl.melon_sequence_v3 import williams_square, verify_williams;"
                "verify_williams(williams_square(10), 10); print('IMPORT_OK')")
        p = subprocess.run([PY, "-c", code], cwd=arch, capture_output=True, text=True)
        assert p.returncode == 0 and "IMPORT_OK" in p.stdout, p.stderr
        # pin 9 모듈은 archive 에서 원본과 같아야 한다 (v3 가 건드리지 않았음)
        for name in ("sac_calibrator.py", "stationary_fsm.py", "exploratory_c.py", "exploratory_a0.py", "marker_tracker.py",
                     "mdp.py", "collection_integrity.py", "process_lifecycle.py", "session_contract.py"):
            a = open(os.path.join(arch, "payload_rl/payload_rl", name), "rb").read()
            b = open(os.path.join(ROOT, "payload_rl/payload_rl", name), "rb").read()
            assert a == b, f"pin 모듈이 working tree 에서 바뀌었다: {name}"


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                import traceback; traceback.print_exc()
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 integration" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
