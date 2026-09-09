#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 runner(세션 조립·재개·provenance) 테스트 — FakeAdapter 만. ROS 없음.
검증: 입력 대조 fail-closed(schedule sha·manifest·role·registry 변경), 검증된 지문 → provenance → ACK 기록, DEV 수집 완주,
중단 후 재개(완료 sequence 건너뜀 / L0 재시작 / 계속 + resume ACK + FSM 복원), pending 잔존 시 시작 거부·--discard-pending,
다른 schedule 원장 혼입 거부, 짝 평가 runner, CLI --dry-run 무쓰기, commissioning 기록 도구, 런처 rc 4 유지."""
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
sys.path.insert(0, os.path.dirname(__file__))

import yaml                                                              # noqa: E402
import test_melon_v3_runtime as RT                                       # noqa: E402
from melon_v3_fixtures import synthetic_config_dict, synthetic_registry_dict   # noqa: E402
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
    except exc:
        return True
    raise AssertionError(f"{exc.__name__} 가 나지 않았다: {getattr(fn, '__name__', fn)}")


def _write_inputs(td, *, role="dev"):
    """합성 config/registry/split/schedule(+manifest) 파일을 만들고 경로를 돌려준다 (CLI 도구 경로 그대로)."""
    cfg_path = os.path.join(td, "cfg.yaml"); reg_path = os.path.join(td, "reg.json"); split_path = os.path.join(td, "split.json")
    with open(cfg_path, "w") as fh:
        yaml.safe_dump(synthetic_config_dict(), fh)
    with open(reg_path, "w") as fh:
        json.dump(synthetic_registry_dict(), fh)
    p = subprocess.run([PY, f"{ROOT}/tools/register_melons_v3.py", "split", "--registry", reg_path, "--out", split_path], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    base = [PY, f"{ROOT}/tools/make_melon_schedule_v3.py", "--config", cfg_path, "--registry", reg_path, "--split", split_path]
    p = subprocess.run(base + [role, "--out-prefix", os.path.join(td, role)], capture_output=True, text=True); assert p.returncode == 0, p.stderr
    return {"config": cfg_path, "registry": reg_path, "split": split_path, "schedule": os.path.join(td, f"{role}.csv"),
            "manifest": os.path.join(td, f"{role}_manifest.json")}


def _verify(paths, role="DEV", claimed=""):
    cfg = C.load_config_v3(paths["config"])
    return RN.verify_inputs(config=cfg, registry_path=paths["registry"], split_path=paths["split"], schedule_path=paths["schedule"],
                            schedule_manifest_path=paths["manifest"], role=role, claimed_schedule_sha256=claimed)


def _session(v, rdir, *, adapter=None, run_id="r1", policy=None, discard="", policies=None):
    ad = adapter or RT.FakeAdapter()
    ad.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2, 28)
    return RN.build_session(v, adapter=ad, result_dir=rdir, run_id=run_id, policy=policy, discard_pending_reason=discard, policies=policies), ad


def test_verify_inputs_fail_closed_and_provenance():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td)
        v = _verify(paths)
        assert v.role == "DEV" and len(v.rows) == 72 and len(v.schedule_sha256) == 64
        prov = v.provenance()
        assert prov["registry_sha256"] == v.split.registry_sha256 and prov["split_sha256"] == v.split.manifest()["split_sha256"]
        assert prov["schedule_sha256"] == v.schedule_sha256 and len(prov["schedule_manifest_sha256"]) == 64
        # 주장 sha 의 identity 는 CSV 파일 sha 하나(Codex 09-09 R1) — 행 hash 주장은 거부
        _verify(paths, claimed=R.sha256_file(paths["schedule"]))
        _raises(RN.RunnerContractError, _verify, paths, claimed=v.schedule_sha256)
        _raises(RN.RunnerContractError, _verify, paths, claimed="0" * 64)
        assert v.schedule_file_sha256 == R.sha256_file(paths["schedule"]) and v.provenance()["schedule_file_sha256"] == v.schedule_file_sha256
        _raises(RN.RunnerContractError, _verify, paths, role="MIXED")                 # role 불일치
        # manifest 변조 → 거부
        m = json.load(open(paths["manifest"])); m["split_sha256"] = "x" * 64
        bad = os.path.join(td, "bad_manifest.json"); json.dump(m, open(bad, "w"))
        _raises(RN.RunnerContractError, RN.verify_inputs, config=C.load_config_v3(paths["config"]), registry_path=paths["registry"],
                split_path=paths["split"], schedule_path=paths["schedule"], schedule_manifest_path=bad, role="DEV")
        # registry 가 바뀌면(질량 변경) schedule 과 어긋나 거부
        reg2 = synthetic_registry_dict(); reg2["melons"]["M01"]["rounds"] = [[300.0, 300.1, 299.9]]
        reg2_path = os.path.join(td, "reg2.json"); json.dump(reg2, open(reg2_path, "w"))
        _raises((RN.RunnerContractError, R.RegistryError), RN.verify_inputs, config=C.load_config_v3(paths["config"]), registry_path=reg2_path,
                split_path=paths["split"], schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")
        # READY=NO 면 거부 (어떤 어댑터도 필요 없다)
        d = synthetic_config_dict(ready=False); nr = os.path.join(td, "nr.yaml"); yaml.safe_dump(d, open(nr, "w"))
        _raises(C.ConfigError, RN.verify_inputs, config=C.load_config_v3(nr), registry_path=paths["registry"], split_path=paths["split"],
                schedule_path=paths["schedule"], schedule_manifest_path=paths["manifest"], role="DEV")


def test_dev_collection_full_run_and_provenance_in_ack_and_buffer():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td); v = _verify(paths)
        rdir = os.path.join(td, "res"); s, ad = _session(v, rdir)
        rep = RN.run_dev_collection(s, confirm=lambda m: True)
        assert rep["complete"] and rep["done"] == list(range(1, 9)) and rep["n_buffer"] == 72
        recs = K.EventLedgerV3.replay(s.ledger.path)
        hdr = recs[0]; assert hdr["provenance"]["registry_sha256"] == v.split.registry_sha256 and hdr["provenance"]["schedule_sha256"] == v.schedule_sha256
        acks = [r for r in recs if r["kind"] == "melon_load_ack"]
        assert len(acks) == 8 * 9 and all(a["registry_sha256"] == v.split.registry_sha256 for a in acks)
        assert recs[-1]["kind"] == "session_end" and recs[-1]["complete"] is True
        assert os.path.exists(os.path.join(rdir, RN.BUFFER_NAME)) and os.path.exists(os.path.join(rdir, RN.TRANSITIONS_NAME))
        assert os.path.exists(os.path.join(rdir, "dev_buffer_v3_r1.npz")) and rep["n_buffer_rebuilt"] == 72
        from payload_rl.melon_buffer import MelonReplayBufferV2
        _, meta = MelonReplayBufferV2.load(os.path.join(rdir, RN.BUFFER_NAME))
        assert meta["registry_sha256"] == v.split.registry_sha256 and meta["role"] == "DEV" and meta["last_run_id"] == "r1" and meta["n_transitions"] == 72
        assert all(md["run_id"] == "r1" for md in meta["metadata"])
        # 두 번째 실행: 모두 완료 → 전부 건너뜀, 어댑터 호출 없음
        s2, ad2 = _session(v, rdir, run_id="r2")
        rep2 = RN.run_dev_collection(s2, confirm=lambda m: (_ for _ in ()).throw(AssertionError("질문이 없어야 한다")))
        assert rep2["skipped"] == list(range(1, 9)) and rep2["done"] == [] and ad2.set_calls == []


class InterruptingAdapter(RT.FakeAdapter):
    """n 번째 drive 에서 KeyboardInterrupt (프로세스 중단 시뮬레이션)."""
    def __init__(self, interrupt_at):
        super().__init__(); self.interrupt_at = interrupt_at; self.drives = 0
        self.reward_fn = lambda y: (abs(y + 0.03) * 2.4 + 0.01, (y + 0.03) * 2, 28)

    def drive_forward(self):
        self.drives += 1
        if self.drives == self.interrupt_at:
            raise KeyboardInterrupt()
        return super().drive_forward()


def test_resume_skip_completed_and_continue_or_restart():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td); v = _verify(paths)
        rdir = os.path.join(td, "res")
        # 1차: sequence 1 완주(9 drive) + sequence 2 의 step 0..2 소비 뒤 step 3 drive 에서 중단 (9+3 = 12번째 drive 에서 인터럽트)
        ad = InterruptingAdapter(interrupt_at=13)
        s, _ = _session(v, rdir, adapter=ad, run_id="r1")
        _raises(KeyboardInterrupt, RN.run_dev_collection, s, confirm=lambda m: True)
        recs = K.EventLedgerV3.replay(s.ledger.path)
        assert recs[-1]["kind"] == "session_end" and recs[-1]["complete"] is False
        prog = RN.progress_from_ledger(recs, schedule_sha256=v.schedule_sha256)
        assert prog[1].ended and not prog[1].failed and prog[2].opened and not prog[2].ended and prog[2].last_consumed_step == 2
        assert K.PendingJournalV3(rdir).read() is None                                   # 중단이 drive 중이라 pending 없음
        # 2차(계속): 운영자 y → step 3 부터, resume ACK 는 step 3 의 기존 ACK 를 참조
        questions = []
        def confirm_continue(m):
            questions.append(m); return "계속(y)" in m
        s2, ad2 = _session(v, rdir, run_id="r2")
        rep = RN.run_dev_collection(s2, confirm=confirm_continue, stop_after=1)
        assert rep["continued"] == [2] and rep["skipped"] == [1] and rep["done"] == []
        recs2 = K.EventLedgerV3.replay(s2.ledger.path)
        acks = [r for r in recs2 if r["kind"] == "melon_load_ack" and r["run_id"] == "r2"]
        assert acks[0]["ack_kind"] == "resume" and acks[0]["step_idx"] == 3 and acks[0]["resumes_request_id"]
        opens = [r for r in recs2 if r["kind"] == "sequence_open" and r["sequence_id"] == 2]
        assert opens[-1].get("resumed_from_step") == 3
        steps_r2 = [r["step_idx"] for r in recs2 if r["kind"] == "step_open" and r.get("sequence_id") == 2 and r["event_seq"] > opens[-1]["event_seq"]]
        assert steps_r2 == list(range(3, 9))                                            # 3..8 만 다시 돌았다
        # carried 연속성: r2 첫 action_applied 의 pre_y == r1 마지막 소비 step(2) 의 post_y
        r1_post = [r["post_y"] for r in recs if r["kind"] == "action_applied" and r["sequence_id"] == 2 and r["step_idx"] == 2][-1]
        r2_pre = [r["pre_y"] for r in recs2 if r["kind"] == "action_applied" and r["sequence_id"] == 2 and r["event_seq"] > opens[-1]["event_seq"]][0]
        assert abs(r1_post - r2_pre) < 1e-12
        ends = [r for r in recs2 if r["kind"] == "sequence_end" and r["sequence_id"] == 2]
        assert ends[-1]["failed"] is False
        # 3차(재시작 경로): sequence 3 를 중단시키고 운영자가 계속을 거절 → L0 재시작 확인 → 처음부터
        ad3 = InterruptingAdapter(interrupt_at=2)                     # sequence 3 의 step 1 drive 에서 중단
        s3, _ = _session(v, rdir, adapter=ad3, run_id="r3")
        _raises(KeyboardInterrupt, RN.run_dev_collection, s3, confirm=lambda m: True, stop_after=1)
        s4, ad4 = _session(v, rdir, run_id="r4")
        rep4 = RN.run_dev_collection(s4, confirm=lambda m: ("재시작할까" in m), stop_after=1)     # 계속(y) 질문에는 N, 재시작 질문에는 y
        assert rep4["restarted"] == [3] and rep4["done"] == [3]
        # 운영자가 둘 다 거절 → 중단
        ad5 = InterruptingAdapter(interrupt_at=2)
        s5, _ = _session(v, rdir, adapter=ad5, run_id="r5")
        _raises(KeyboardInterrupt, RN.run_dev_collection, s5, confirm=lambda m: True, stop_after=1)
        s6, ad6 = _session(v, rdir, run_id="r6")
        _raises(OperatorConfirmationRequired, RN.run_dev_collection, s6, confirm=lambda m: False)
        assert ad6.set_calls == []
        # 재구성 buffer: 완료된 sequence 1(r1)·2(r1 step0-2 + r2 step3-8)·3(r4 재시작) 만, (seq, step) 유일, 중단된 시도(r3/r5) 제외
        from payload_rl.melon_buffer import MelonReplayBufferV2
        full, meta = MelonReplayBufferV2.load(os.path.join(rdir, RN.BUFFER_NAME))
        keys = [(r.sequence_id, r.step_idx) for r in full.rows]
        assert len(keys) == len(set(keys)) == 27 and {k[0] for k in keys} == {1, 2, 3}
        by = {(r.sequence_id, r.step_idx): r.metadata["run_id"] for r in full.rows}
        assert all(by[(2, k)] == "r1" for k in range(3)) and all(by[(2, k)] == "r2" for k in range(3, 9)) and all(by[(3, k)] == "r4" for k in range(9))
        assert os.path.exists(os.path.join(rdir, "dev_buffer_v3_r2.npz")) and not os.path.exists(os.path.join(rdir, "dev_buffer_v3_r6.npz"))


def test_pending_blocks_start_unless_discarded_and_foreign_ledger_rejected():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td); v = _verify(paths)
        rdir = os.path.join(td, "res"); os.makedirs(rdir)
        # pending 인위 생성: run_step 완성 실패를 유도(적재 ACK 오입력) → pending 잔존
        s, ad = _session(v, rdir, run_id="p1")
        rows = [r for r in v.rows if r.sequence_id == 1]
        s.collector.open_session(run_id="p1", role="DEV", n_rows=72)
        s.collector.request_load_ack(rows[0], kind="l0")
        fsm = s.collector.new_fsm(1, 9, condition="BEHAVIOR")
        ad.load_input_override = "99"
        _raises(K.PendingCompletionRequired, s.collector.run_step, fsm, rows[0], rows[1])
        assert K.PendingJournalV3(rdir).read() is not None
        _raises(RN.RunnerContractError, RN.build_session, v, adapter=RT.FakeAdapter(), result_dir=rdir, run_id="p2")
        s2, _ = _session(v, rdir, run_id="p2", discard="operator: 적재 오입력 뒤 중단, step 0 재실행")
        assert K.PendingJournalV3(rdir).read() is None
        # 다른 schedule 의 원장이 있는 디렉터리 → 거부
        other = os.path.join(td, "other"); os.makedirs(other)
        led = K.EventLedgerV3(os.path.join(other, K.LEDGER_NAME)); led.append("session_header", run_id="x", role="DEV", n_rows=1, schedule_sha256="f" * 64)
        s3, _ = _session(v, other, run_id="p3")
        _raises(RN.RunnerContractError, RN.run_dev_collection, s3, confirm=lambda m: True)


def test_paired_eval_runner_and_policy_required():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td, role="unseen"); v = _verify(paths, role="UNSEEN")
        rdir = os.path.join(td, "res")
        s0, _ = _session(v, rdir, run_id="e0")
        _raises(RN.RunnerContractError, RN.run_paired_eval, s0, confirm=lambda m: True)      # 정책 없음
        s0b, _ = _session(v, os.path.join(td, "res0b"), run_id="e0b", policy=lambda st: -0.002)
        _raises(RN.RunnerContractError, RN.run_paired_eval, s0b, confirm=lambda m: True)     # C 만 있고 G 없음 → 거부
        s, ad = _session(v, os.path.join(td, "res2"), run_id="e1", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        rep = RN.run_paired_eval(s, confirm=lambda m: True)
        assert rep["complete"] and rep["done"] == [1, 2, 3, 4] and rep["n_stages"] == 36
        recs = K.EventLedgerV3.replay(s.ledger.path)
        assert sum(1 for r in recs if r["kind"] == "melon_load_ack") == 4 * 9 and recs[-1]["complete"] is True
        assert not os.path.exists(os.path.join(td, "res2", RN.BUFFER_NAME))                 # 평가는 buffer 저장 없음
        s2, ad2 = _session(v, os.path.join(td, "res2"), run_id="e2", policy=lambda st: -0.002, policies={"G": lambda st: -0.001})
        rep2 = RN.run_paired_eval(s2, confirm=lambda m: True)
        assert rep2["skipped"] == [1, 2, 3, 4] and ad2.set_calls == []


def test_cli_dry_run_writes_nothing_and_launcher_stays_rc4_without_review_flag():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td)
        sha = R.sha256_file(paths["schedule"])
        before = set(os.listdir(td))
        cmd = [PY, f"{ROOT}/tools/run_melon_v3.py", "--config", paths["config"], "--registry", paths["registry"], "--split", paths["split"],
               "--role", "dev", "--schedule", paths["schedule"], "--schedule-manifest", paths["manifest"], "--schedule-sha256", sha,
               "--result-dir", os.path.join(td, "never"), "--run-id", "dry", "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--dry-run"]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        out = json.loads(p.stdout)
        assert out["dry_run"] and out["n_rows"] == 72 and "max_dlat=0.500" in out["expected_approval"] and set(os.listdir(td)) == before
        # 승인 문자열 불일치 → 3, 아무 것도 쓰지 않음
        p = subprocess.run(cmd[:-1] + ["--approve", "wrong"], capture_output=True, text=True)
        assert p.returncode == 3 and set(os.listdir(td)) == before
        # 정확한 승인이어도 MELON_V3_ALLOW_ROS 없음 → 3 (ROS 미기동)
        p = subprocess.run(cmd[:-1] + ["--approve", out["expected_approval"]], capture_output=True, text=True, env={**os.environ, "MELON_V3_ALLOW_ROS": "0"})
        assert p.returncode == 3 and set(os.listdir(td)) == before
        # 런처: 모든 게이트 통과 + 승인 일치라도 MELON_V3_RUNTIME_REVIEWED 없으면 rc 4 (yolo_env 는 preflight 5 이므로 interpreter 를 강제하지 않음 → 여기서는 흐름만)
        p = subprocess.run(["bash", f"{ROOT}/scripts/s2_melon_v3.sh", "--run", "--config", paths["config"], "--registry", paths["registry"],
                            "--split", paths["split"], "--role", "dev", "--schedule", paths["schedule"], "--schedule-sha256", sha,
                            "--result-dir", td, "--speed", "0.1", "--duration", "20", "--settle", "1.0", "--approve", out["expected_approval"]],
                           capture_output=True, text=True, env={**os.environ, "PAYLOAD_RL_RUN_PY": PY, "MELON_V3_ALLOW_ROS": "1"})
        assert p.returncode in (4, 5), (p.returncode, p.stderr)       # 5 = 이 인터프리터에 검출기/ROS 없음(설치 금지), 4 = 검토 표식 없음
        assert set(os.listdir(td)) == before


def test_commissioning_record_tool():
    with tempfile.TemporaryDirectory() as td:
        paths = _write_inputs(td)
        out = os.path.join(td, "comm.json")
        base = [PY, f"{ROOT}/tools/melon_commissioning_v3.py", "record", "--registry", paths["registry"], "--split", paths["split"], "--out", out,
                "--operator", "tester", "--verdict", "pass", "--config-sha256", "a" * 64]
        p = subprocess.run(base + ["--stage", "n_melons=0,total_added_g=0,y=-0.028,max_roll_deg=0.9,max_pitch_deg=2.0",
                                   "--stage", "n_melons=4,total_added_g=1100,y=-0.028,max_roll_deg=1.2,max_pitch_deg=2.4,note=ok"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        m = json.load(open(out)); assert m["verdict"] == "pass" and len(m["stages"]) == 2 and len(m["manifest_sha256"]) == 64 and "결정이 아니" in m["disclaimer"]
        assert subprocess.run(base + ["--stage", "n_melons=0,total_added_g=0,y=0,max_roll_deg=0,max_pitch_deg=0"], capture_output=True).returncode != 0   # 덮어쓰기 거부
        out2 = os.path.join(td, "c2.json")
        p = subprocess.run(base[:-7] + ["--out", out2] + base[-6:] + ["--stage", "n_melons=2,total_added_g=500,y=0,max_roll_deg=1,max_pitch_deg=1"], capture_output=True, text=True)
        assert p.returncode != 0                                                             # 첫 stage 가 0 이 아님
        p = subprocess.run(base[:-7] + ["--out", out2] + base[-6:] + ["--stage", "n_melons=0,total_added_g=0,y=0,max_roll_deg=1"], capture_output=True, text=True)
        assert p.returncode != 0                                                             # 필수 항목 누락


def main():
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as e:                      # noqa: BLE001
                fails += 1; print("FAIL", name, repr(e))
    print("PASS: melon v3 runner" if not fails else f"FAIL: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
