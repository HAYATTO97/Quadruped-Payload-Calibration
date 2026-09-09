#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Codex 2026-09-09 02:36 runner 검토 R1~R5 회귀 — 하드웨어 없음.
R1 승인 identity = CSV 파일 sha 하나(preflight ↔ runner 승인 문자열 일치) · R2 Fixed-B/commissioning artifact 실제 검증 ·
R3 검증된 config/registry/split/seed 로 schedule 결정론 재생성 대조(변조 거부) · R4 L0 재시작 뒤 과거 suffix 채택 금지 ·
R5 마지막 step 소비 후 sequence_end 없는 원장은 자동 skip 하지 않고 운영자 확인 뒤 명시적 종결."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml                                                              # noqa: E402
import test_melon_v3_runner as TR                                        # noqa: E402
from melon_v3_fixtures import synthetic_config_dict                      # noqa: E402
from payload_rl import melon_collect_v3 as K                             # noqa: E402
from payload_rl import melon_config_v3 as C                              # noqa: E402
from payload_rl import melon_registry_v3 as R                            # noqa: E402
from payload_rl import melon_runner_v3 as RN                             # noqa: E402
from payload_rl import melon_sequence_v3 as S                            # noqa: E402
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired   # noqa: E402

PY = sys.executable


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return e
    raise AssertionError(f"{exc.__name__} 가 나지 않았다")


def _body_sha(doc):
    body = {k: v for k, v in doc.items() if k != "manifest_sha256"}
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_r1_single_approval_identity_preflight_equals_runner():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        file_sha = R.sha256_file(paths["schedule"])
        pre = subprocess.run([PY, f"{ROOT}/tools/melon_preflight_v3.py", "--config", paths["config"], "--schedule-sha256", file_sha,
                              "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--expected-approval"], capture_output=True, text=True)
        assert pre.returncode == 0, pre.stderr
        dry = subprocess.run([PY, f"{ROOT}/tools/run_melon_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
                              "--role", "dev", "--schedule", paths["schedule"], "--schedule-manifest", paths["manifest"], "--schedule-sha256", file_sha,
                              "--result-dir", os.path.join(td, "never"), "--run-id", "dry", "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--dry-run"],
                             capture_output=True, text=True)
        assert dry.returncode == 0, dry.stderr
        out = json.loads(dry.stdout)
        assert out["expected_approval"] == pre.stdout.strip()                     # 런처(sha256sum) ↔ runner 가 같은 문자열을 만든다
        assert out["schedule_file_sha256"] == file_sha and out["schedule_sha256"] != file_sha
        # 행 hash 를 주장하면 runner 는 거부한다(identity 모호성 제거)
        v = TR._verify(paths)
        p = subprocess.run([PY, f"{ROOT}/tools/run_melon_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
                            "--role", "dev", "--schedule", paths["schedule"], "--schedule-manifest", paths["manifest"], "--schedule-sha256", v.schedule_sha256,
                            "--result-dir", os.path.join(td, "never"), "--run-id", "dry", "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--dry-run"],
                           capture_output=True, text=True)
        assert p.returncode == 3 and "파일 sha" in p.stderr


def test_r2_artifacts_are_opened_and_verified():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        d = synthetic_config_dict()
        # (a) fixed-B 선언 sha 변조 → 거부
        d1 = json.loads(json.dumps(d)); d1["physical"]["fixed_b_provenance"]["sha256"] = "1" * 64
        c1 = os.path.join(td, "c1.yaml"); yaml.safe_dump(d1, open(c1, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c1), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
        assert "fixed_b_provenance" in str(e)
        # (b) anchor 가 artifact root 와 다르면 거부
        d2 = json.loads(json.dumps(d)); d2["physical"]["fixed_b_anchor_y"] = -0.0281
        c2 = os.path.join(td, "c2.yaml"); yaml.safe_dump(d2, open(c2, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c2), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
        assert "artifact y_star_m" in str(e) or "commissioning" in str(e)      # anchor 변경은 core sha 도 바꾼다 — 어느 검사든 fail-closed
        # (c) commissioning verdict=fail / 본문 변조 / 파일 없음 → 거부
        comm = json.load(open(d["physical"]["commissioning_manifest"]["path"]))
        for mutate, key in ((lambda m: m.update(verdict="fail", manifest_sha256=_body_sha({**m, "verdict": "fail"})), "verdict"),
                            (lambda m: m.update(stages=m["stages"][:1]), "본문 hash"),
                            (lambda m: m.update(registry_sha256="2" * 64, manifest_sha256=_body_sha({**m, "registry_sha256": "2" * 64})), "registry/split")):
            m = json.loads(json.dumps(comm)); mutate(m)
            cp = os.path.join(td, f"comm_{key[:3]}.json"); json.dump(m, open(cp, "w"))
            d3 = json.loads(json.dumps(d)); d3["physical"]["commissioning_manifest"] = {"path": cp, "sha256": R.sha256_file(cp)}
            c3 = os.path.join(td, f"c3_{key[:3]}.yaml"); yaml.safe_dump(d3, open(c3, "w"))
            e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c3), registry_path=paths["registry"], split_path=paths["split"],
                        schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
            assert key in str(e) or "config 결합" in str(e), (key, str(e))
        d4 = json.loads(json.dumps(d)); d4["physical"]["commissioning_manifest"] = {"path": os.path.join(td, "missing.json"), "sha256": "3" * 64}
        c4 = os.path.join(td, "c4.yaml"); yaml.safe_dump(d4, open(c4, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c4), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
        assert "파일이 없다" in str(e)
        # (d) 정상 artifact 는 통과하고 provenance 에 core sha 가 실린다; commissioning 도구 --config 는 core sha 를 기록한다
        v = TR._verify(paths); assert v.provenance()["config_core_sha256"] == C.load_config_v3(paths["config"]).core_sha256()
        out = os.path.join(td, "comm_tool.json")
        p = subprocess.run([PY, f"{ROOT}/tools/melon_commissioning_v3.py", "record", "--registry", paths["registry"], "--split", paths["split"], "--out", out,
                            "--operator", "t", "--verdict", "pass", "--config", paths["config"], "--stage", "n_melons=0,total_added_g=0,y=-0.028,max_roll_deg=0.5,max_pitch_deg=1.0",
                            "--stage", "n_melons=12,total_added_g=4800,y=-0.028,max_roll_deg=1.5,max_pitch_deg=2.0"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        rec = json.load(open(out)); assert rec["config_sha256"] == v.cfg.core_sha256() and rec["config_binding"].startswith("core_sha256")
        assert subprocess.run([PY, f"{ROOT}/tools/melon_commissioning_v3.py", "record", "--registry", paths["registry"], "--split", paths["split"], "--out", out + "2",
                               "--operator", "t", "--verdict", "pass", "--config", paths["config"], "--config-sha256", "a" * 64,
                               "--stage", "n_melons=0,total_added_g=0,y=0,max_roll_deg=0,max_pitch_deg=0"], capture_output=True).returncode != 0   # 둘 다 주면 거부


def test_r3_schedule_must_regenerate_from_verified_inputs():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td)
        rows = S.read_schedule_csv(paths["schedule"])
        text = open(paths["schedule"], encoding="utf-8").read()
        # target 한 칸 변조(-0.04 → -0.01) 후 manifest 행 hash 만 자기일관적으로 갱신
        i = text.index(",-0.04"); tampered = text[:i] + ",-0.01" + text[i + len(",-0.04"):]
        tp = os.path.join(td, "tampered.csv"); open(tp, "w", encoding="utf-8").write(tampered)
        t_rows = S.read_schedule_csv(tp); assert S.schedule_sha256(t_rows) != S.schedule_sha256(rows)
        man = json.load(open(paths["manifest"])); man["schedule_sha256"] = S.schedule_sha256(t_rows)
        mp = os.path.join(td, "tampered_manifest.json"); json.dump(man, open(mp, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(paths["config"]), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=tp, schedule_manifest_path=mp, role="DEV")
        assert "결정론적 재생성" in str(e)
        # seed 만 다른 config 로 만든 schedule 도 거부된다 (승인 seed 와 다름)
        d = synthetic_config_dict(); d["design"]["dev_target_seed"] += 1
        c2 = os.path.join(td, "c2.yaml"); yaml.safe_dump(d, open(c2, "w"))
        e = _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(c2), registry_path=paths["registry"], split_path=paths["split"],
                    schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
        assert "재생성" in str(e) or "commissioning" in str(e)
        # 정상 산출은 통과 (unseen 도)
        base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"]]
        p = subprocess.run(base + ["unseen", "--out-prefix", os.path.join(td, "unseen")], capture_output=True, text=True); assert p.returncode == 0, p.stderr
        RN.verify_inputs(config=C.load_config_v3(paths["config"]), registry_path=paths["registry"], split_path=paths["split"], schedule_path=os.path.join(td, "unseen.csv"),
                         schedule_manifest_path=os.path.join(td, "unseen_manifest.json"), role="UNSEEN")


def test_r4_restart_cuts_old_suffix_and_continue_keeps_prefix():
    def rec(kind, **f):
        return {"kind": kind, **f}
    old_ok = [rec("trial_result", sequence_id=1, step_idx=k, success=True, trial_uid=100 + k) for k in range(5)]
    base = [rec("session_header", run_id="r1"), rec("sequence_open", sequence_id=1)] + old_ok
    # (a) L0 재시작: 새 시도 0~1 성공, 2 safety terminal, sequence_end(failed) → 과거 3~4 는 채택되지 않는다
    restart = base + [rec("session_header", run_id="r2"), rec("sequence_open", sequence_id=1),
                      rec("trial_result", sequence_id=1, step_idx=0, success=True, trial_uid=200), rec("trial_result", sequence_id=1, step_idx=1, success=True, trial_uid=201),
                      rec("safety_terminal", sequence_id=1, step_idx=2, stored=True, trial_uid=202), rec("sequence_end", sequence_id=1, failed=True)]
    acc = RN.accepted_trials(restart)
    assert set(acc) == {(1, 0), (1, 1), (1, 2)} and acc[(1, 0)] == ("r2", 200, True) and acc[(1, 2)] == ("r2", 202, False)
    # (b) continue(resumed_from_step=5): 검증된 prefix 0~4 는 유지, 5~ 는 새 run 의 것
    cont = base + [rec("session_header", run_id="r3"), rec("sequence_open", sequence_id=1, resumed_from_step=5),
                   rec("trial_result", sequence_id=1, step_idx=5, success=True, trial_uid=300), rec("sequence_end", sequence_id=1, failed=False)]
    acc2 = RN.accepted_trials(cont)
    assert set(acc2) == {(1, k) for k in range(6)} and acc2[(1, 4)] == ("r1", 104, True) and acc2[(1, 5)] == ("r3", 300, True)
    # (c) continue 지점 이후의 과거 기록은 끊긴다
    cont2 = base + [rec("session_header", run_id="r4"), rec("sequence_open", sequence_id=1, resumed_from_step=3),
                    rec("trial_result", sequence_id=1, step_idx=3, success=True, trial_uid=400), rec("sequence_end", sequence_id=1, failed=False)]
    acc3 = RN.accepted_trials(cont2)
    assert set(acc3) == {(1, k) for k in range(4)} and acc3[(1, 3)] == ("r4", 400, True) and (1, 4) not in acc3


def test_r5_final_step_without_sequence_end_requires_explicit_finalize():
    with tempfile.TemporaryDirectory() as td:
        paths = TR._write_inputs(td); v = TR._verify(paths)
        rdir = os.path.join(td, "res")
        s, _ = TR._session(v, rdir, run_id="a1")
        RN.run_dev_collection(s, confirm=lambda m: True, stop_after=1)
        # sequence 1 의 sequence_end 와 session_end 를 지워 "마지막 step 소비 후 종결 직전 중단" 원장을 만든다
        lp = s.ledger.path
        lines = open(lp, encoding="utf-8").read().splitlines()
        kinds = [json.loads(l)["kind"] for l in lines]
        assert kinds[-1] == "session_end" and kinds[-2] == "sequence_end"
        open(lp, "w", encoding="utf-8").write("\n".join(lines[:-2]) + "\n")
        os.remove(os.path.join(rdir, RN.BUFFER_NAME))                      # 이전 재구성 buffer 제거(있으면 덮어씀 — 파생물)
        # (a) 운영자가 거절하면 중단, 자동 skip 없음
        s2, _ = TR._session(v, rdir, run_id="a2")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s2, confirm=lambda m: False, stop_after=1)
        assert RN.accepted_trials(K.EventLedgerV3.replay(lp)) == {}         # 종결 없으면 채택표도 비어 있다(보고/buffer 일치)
        # (b) 확인하면 runner 가 명시적으로 종결하고 buffer 채택표에 sequence 1 이 들어온다
        s3, _ = TR._session(v, rdir, run_id="a3")
        rep = RN.run_dev_collection(s3, confirm=lambda m: True, stop_after=1)
        assert rep["finalized"] == [1] and rep["done"] == [2]
        recs = K.EventLedgerV3.replay(lp)
        fin = [r for r in recs if r["kind"] == "sequence_end" and r.get("finalized_by_runner")]
        assert len(fin) == 1 and fin[0]["sequence_id"] == 1 and fin[0]["finalize_evidence"]["stored_steps"] == 9
        assert len({k for k in RN.accepted_trials(recs) if k[0] == 1}) == 9 and rep["n_buffer_rebuilt"] == 18


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn(); print(f"PASS {name}")
