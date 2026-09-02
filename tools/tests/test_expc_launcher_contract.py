#!/usr/bin/env python3
"""탐색 C marker-only 런처·manifest·재개 가드의 hardware-free 계약 회귀.

가짜 워크스페이스(`PAYLOAD_RL_WS`)를 만들어 egg-link 가 저장소 소스의 byte 사본을 가리키게
하고, `PATH` 앞에 `ros2` shim 을 두어 `--check` 가 ROS 를 호출하면 잡는다. 승인 설계
(Codex `20260902_141627`)의 적대 회귀 목록을 구현한다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
LAUNCHER = os.path.join(PROJ, "scripts", "s2_exploratory_c.sh")
MANIFEST_TOOL = os.path.join(PROJ, "tools", "expc_manifest.py")
GUARD = os.path.join(PROJ, "tools", "check_expc_resume.py")
SRC_PKG = os.path.join(PROJ, "payload_rl", "payload_rl")
CFG_SRC = os.path.join(PROJ, "payload_rl", "config", "sac_stationary_config.yaml")
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))
from payload_rl import exploratory_c as EXPC  # noqa: E402

MODULES = ("sac_calibrator.py", "stationary_fsm.py", "exploratory_c.py", "exploratory_a0.py",
           "collection_integrity.py", "process_lifecycle.py", "session_contract.py",
           "marker_tracker.py", "mdp.py")
CKPT = os.path.join(PROJ, EXPC.CKPT_RELPATH)
pytestmark = pytest.mark.skipif(not os.path.isfile(CKPT),
                                reason="동결 checkpoint 파일이 이 체크아웃에 없다")


class FakeWS:
    """egg-link 가 가리키는 build 트리에 저장소 소스의 byte 사본을 둔다."""

    def __init__(self, root: str):
        self.root = root
        sp = os.path.join(root, "install", "payload_rl", "lib", "python3.10", "site-packages")
        os.makedirs(sp)
        self.build_pkg = os.path.join(root, "build", "payload_rl", "payload_rl")
        os.makedirs(self.build_pkg)
        for m in MODULES:
            shutil.copy2(os.path.join(SRC_PKG, m), os.path.join(self.build_pkg, m))
        with open(os.path.join(sp, "payload-rl.egg-link"), "w") as fh:
            fh.write(os.path.dirname(self.build_pkg) + "\n.")
        cfg_dir = os.path.join(root, "install", "payload_rl", "share", "payload_rl", "config")
        os.makedirs(cfg_dir)
        self.cfg = os.path.join(cfg_dir, "sac_stationary_config.yaml")
        shutil.copy2(CFG_SRC, self.cfg)
        self.results_base = os.path.join(root, "results", "payload_rl_stationary")
        # ros2 shim — 호출되면 흔적을 남기고 실패한다
        self.bin = os.path.join(root, "bin")
        os.makedirs(self.bin)
        self.ros_marker = os.path.join(root, "ROS2_WAS_CALLED")
        with open(os.path.join(self.bin, "ros2"), "w") as fh:
            fh.write(f"#!/bin/sh\ntouch '{self.ros_marker}'\nexit 97\n")
        os.chmod(os.path.join(self.bin, "ros2"), 0o755)

    def env(self):
        env = dict(os.environ)
        env["PAYLOAD_RL_WS"] = self.root
        env["PAYLOAD_RL_PY"] = sys.executable
        env["PATH"] = self.bin + os.pathsep + env.get("PATH", "")
        return env

    def snapshot(self):
        out = set()
        for d, _, fs in os.walk(self.root):
            for f in fs:
                out.add(os.path.join(d, f))
        return out


def run(ws: FakeWS, *args):
    return subprocess.run(["bash", LAUNCHER, *args], capture_output=True, text=True,
                          env=ws.env())


def params_from_check(out: str) -> list[str]:
    """`printf '  %s\\n' "${PARAMS[@]}"` 는 `-p` 와 `key:=v` 를 **다른 줄**에 찍는다 —
    짝을 지어 `-p key:=v` 로 되돌린다."""
    block = out.split("아래 인자로 기동한다:")[1].split("[--check]")[0]
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    out_params, i = [], 0
    while i < len(lines):
        if lines[i] == "-p" and i + 1 < len(lines):
            out_params.append(f"-p {lines[i + 1]}")
            i += 2
        else:
            i += 1
    return out_params


def prov_json(stdout: str) -> dict:
    """배너 뒤에 오는 provenance JSON 만 파싱한다."""
    return json.loads(stdout[stdout.index("{"):])


def test_check_passes_writes_nothing_and_never_calls_ros(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    before = ws.snapshot()
    r = run(ws, "--check", "expc_test_v1")
    out = r.stdout + r.stderr
    assert r.returncode == 0, out
    assert ws.snapshot() == before, "--check 가 파일을 썼다"
    assert not os.path.exists(ws.ros_marker), "--check 가 ros2 를 호출했다"
    params = params_from_check(out)
    joined = "\n".join(params)
    # F1 — fresh 도 resume:=true (ckpt 로드) + exact path/sha
    for want in ("-p eval_mode:=true", "-p resume:=true",
                 f"-p eval_ckpt_path:={CKPT}", f"-p eval_ckpt_sha256:={EXPC.CKPT_SHA256}",
                 "-p updates_per_step:=0", "-p warmup_steps:=0", "-p ss_warmup_trials:=0",
                 "-p ss_n_trials:=30", "-p ss_forward_distance_source:=marker",
                 f"-p ss_eval_schedule:={','.join(EXPC.SEQUENCE)}",
                 "-p ss_delta_x_range:=0.04", "-p ss_delta_y_range:=0.06",
                 "-p ss_delta_mass_range:=2.0", "-p ss_cell_censor_limit:=2"):
        assert want in joined, f"PARAMS 에 {want} 가 없다"
    assert "ss_lidar" not in joined and "lidar_wall" not in joined
    m = re.search(r"ss_contract_manifest_sha256:=([0-9a-f]{64})", joined)
    assert m, "manifest sha pin 이 없다"
    assert "결과 경로 신규" in out and "실행 모듈 source/runtime byte parity" in out


def test_provenance_params_equal_check_params(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    chk = run(ws, "--check", "expc_test_v1")
    prov = run(ws, "--provenance-only", "expc_test_v1")
    assert chk.returncode == 0 and prov.returncode == 0, chk.stderr + prov.stderr
    from_check = sorted(p[len("-p "):] for p in params_from_check(chk.stdout))
    j = prov_json(prov.stdout)
    assert sorted(j["params"]) == from_check, "같은 PARAMS 배열이 아니다"
    assert j["ros_params_resume"] is True and j["launch_mode"] == "fresh"
    assert j["measurement_authority"] == "marker"
    assert j["checkpoint"]["sha256"] == EXPC.CKPT_SHA256
    assert set(j["runtime_module_sha256"]) == set(MODULES)


def test_fresh_refuses_existing_artifacts(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    os.makedirs(ws.results_base)
    for path, needle in ((os.path.join(ws.results_base, "s1"), "결과 경로가 이미 있다"),
                         (os.path.join(ws.results_base, "s1_preflight.json"), "preflight 가 이미 있다"),
                         (os.path.join(ws.results_base, "s1_contract_manifest.json"),
                          "계약 manifest 가 이미 있다")):
        if path.endswith(".json"):
            open(path, "w").write("{}")
        else:
            os.makedirs(path)
        r = run(ws, "--check", "s1")
        assert r.returncode != 0 and needle in (r.stdout + r.stderr), needle
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)


def test_protected_lidar_and_passthrough_overrides_are_refused(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    cases = {
        "-p resume:=false": "보호 파라미터 override 금지",
        "-p updates_per_step:=1": "보호 파라미터 override 금지",
        "-p warmup_steps:=120": "보호 파라미터 override 금지",
        "-p eval_ckpt_path:=/tmp/x.pt": "보호 파라미터 override 금지",
        "-p ss_forward_distance_source:=lidar_wall": "보호 파라미터 override 금지",
        "-p ss_lidar_stop_distance_m:=1.0": "LiDAR 파라미터 override 금지",
        "-p lateral_source:=lidar": "보호 파라미터 override 금지",
        "--params-file /tmp/x.yaml": "허용되지 않은 추가 인자",
        "-p foo:=1": "화이트리스트에 없는 파라미터",
    }
    for extra, needle in cases.items():
        r = run(ws, "--check", "s1", *extra.split())
        assert r.returncode != 0, extra
        assert needle in (r.stdout + r.stderr), (extra, r.stderr[-300:])
    r = run(ws, "--check", "s1", "-p", "rich_display:=true")
    assert r.returncode == 0 and "허용된 추가 인자" in r.stdout


def test_runtime_source_byte_mismatch_is_refused(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    with open(os.path.join(ws.build_pkg, "exploratory_c.py"), "a") as fh:
        fh.write("\n# stale\n")
    r = run(ws, "--check", "s1")
    assert r.returncode != 0 and "byte 불일치: exploratory_c.py" in (r.stdout + r.stderr)
    assert "sync/build" in (r.stdout + r.stderr)


def test_stale_runtime_without_ckpt_gate_is_refused(tmp_path):
    """실행 모듈에 시작 게이트가 없으면(구 빌드) parity 이전이라도 문자열 게이트가 잡는다."""
    ws = FakeWS(str(tmp_path / "ws"))
    fsm = os.path.join(ws.build_pkg, "stationary_fsm.py")
    src = open(fsm).read().replace("ckpt:not_loaded", "ckpt_gate_removed")
    open(fsm, "w").write(src)
    open(os.path.join(SRC_PKG, "stationary_fsm.py")).read()   # 저장소는 그대로
    r = run(ws, "--check", "s1")
    assert r.returncode != 0
    # parity 가 먼저 잡는다 (소스와 다르므로) — 어느 쪽이든 fail-closed 여야 한다
    assert "byte 불일치" in (r.stdout + r.stderr) or "stale 빌드" in (r.stdout + r.stderr)


# ── manifest 도구 ─────────────────────────────────────────────────────────────

def _build(ws: FakeWS, out=None):
    cmd = [sys.executable, MANIFEST_TOOL, "build", "--project", PROJ,
           "--runtime-pkg", ws.build_pkg, "--cfg", ws.cfg, "--launcher", LAUNCHER]
    if out:
        cmd += ["--out", out]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_manifest_is_deterministic_and_verifies(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    a, b = _build(ws), _build(ws)
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    assert a.stdout.strip() == b.stdout.strip() and len(a.stdout.strip()) == 64
    out = str(tmp_path / "m.json")
    c = _build(ws, out)
    assert c.returncode == 0 and c.stdout.strip() == a.stdout.strip()
    v = subprocess.run([sys.executable, MANIFEST_TOOL, "verify", "--manifest", out,
                        "--project", PROJ, "--expect-sha", a.stdout.strip()],
                       capture_output=True, text=True)
    assert v.returncode == 0, v.stderr
    # 계약 필드 1개 변조 → verify 거부 + sha 변화
    obj = json.load(open(out))
    obj["checkpoint"]["sha256"] = "0" * 64
    open(out, "w").write(json.dumps(obj))
    v = subprocess.run([sys.executable, MANIFEST_TOOL, "verify", "--manifest", out,
                        "--project", PROJ, "--expect-sha", a.stdout.strip()],
                       capture_output=True, text=True)
    assert v.returncode != 0 and "checkpoint sha" in v.stderr
    # 이미 있는 파일 위에 build --out 금지
    d = _build(ws, out)
    assert d.returncode != 0 and "이미 있다" in d.stderr


def test_manifest_build_refuses_runtime_mismatch(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    with open(os.path.join(ws.build_pkg, "mdp.py"), "a") as fh:
        fh.write("\n# stale\n")
    r = _build(ws)
    assert r.returncode != 0 and "실행 모듈이 저장소 소스와 다르다: mdp.py" in r.stderr


# ── resume 가드 + 런처 --check --resume ──────────────────────────────────────

def _fresh_artifacts(ws: FakeWS, session: str):
    """fresh 실 실행이 남겼을 산출물(preflight·manifest·results dir)을 흉내낸다."""
    # provenance 는 fresh 게이트를 지나므로 산출물이 생기기 **전에** 받아둔다
    prov = run(ws, "--provenance-only", session)
    assert prov.returncode == 0, prov.stderr
    pre = prov_json(prov.stdout)
    os.makedirs(ws.results_base, exist_ok=True)
    manifest = os.path.join(ws.results_base, f"{session}_contract_manifest.json")
    r = _build(ws, manifest)
    assert r.returncode == 0, r.stderr
    sha = r.stdout.strip()
    results = os.path.join(ws.results_base, session)
    os.makedirs(results)
    assert pre["contract_manifest"]["sha256"] == sha
    with open(os.path.join(ws.results_base, f"{session}_preflight.json"), "w") as fh:
        json.dump(pre, fh)
    return results, manifest, sha


def _ev(kind, seq, **f):
    rec = {"schema": EXPC.EVENT_SCHEMA, "kind": kind, "run_id": "run-1",
           "segment_id": "seg-1", "event_seq": seq, "segment_seq": seq, "ts": 0.0}
    rec.update(f)
    return rec


def _header(seq=1, seg="seg-1", resumes=None, manifest_sha="ab" * 32):
    return _ev("session_header", seq, segment_id=seg, resumes_segment_id=resumes,
               prereg_sha256=EXPC.PREREG_SHA256, sequence_sha256=EXPC.SEQUENCE_SHA256,
               contract_manifest_sha256=manifest_sha, eval_ckpt_sha256=EXPC.CKPT_SHA256)


def _write_events(results, recs):
    with open(os.path.join(results, "expc_events.jsonl"), "w") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in recs))


def _write_state(results, **kw):
    st = {"schedule": ",".join(EXPC.SEQUENCE), "sched_pos": 0, "trial_idx": 0,
          "trial_uid": 0, "session_trials": 30, "done": False, "updated_at": 0,
          "melon_schedule_path": "", "melon_schedule_sha256": "", "action_draw_index": 0,
          "action_schedule": {}, "censor_streak": 0, "censor_streak_pos": -1,
          "block_aborts": []}
    st.update(kw)
    with open(os.path.join(results, "stationary_session_state.json"), "w") as fh:
        json.dump(st, fh)


def _ident(pos, uid):
    return {"sched_pos": pos, "block": pos // 3 + 1, "arm": EXPC.SEQUENCE[pos],
            "condition": EXPC.SEQUENCE[pos], "trial_idx": uid, "trial_uid": uid}


def test_resume_check_accepts_header_only_noop_and_refuses_terminal_or_open(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    results, manifest, sha = _fresh_artifacts(ws, "s1")

    # (a) 이벤트 0개 + state 없음 → 안전 no-op 재개
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "재개 가드 통과" in r.stdout and not os.path.exists(ws.ros_marker)

    # (b) header-only (물리 trial 전 종료) → 허용
    _write_events(results, [_header(manifest_sha=sha)])
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode == 0, r.stdout + r.stderr

    # (c) header + trial_open 잔존 → 거부 (명시적 처분)
    _write_events(results, [_header(manifest_sha=sha),
                            _ev("trial_open", 2, **_ident(0, 1))])
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode != 0 and "재개 가드 거부" in (r.stdout + r.stderr)
    assert "open trial" in (r.stdout + r.stderr)

    # (d) session_end 존재 → 거부
    _write_events(results, [_header(manifest_sha=sha),
                            _ev("session_end", 2, incomplete=True, final_pos=0,
                                verdict="fall:x")])
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode != 0 and "이미 종결" in (r.stdout + r.stderr)

    # (e) state pos 가 event 보다 앞섬 → 거부
    _write_events(results, [_header(manifest_sha=sha)])
    _write_state(results, sched_pos=3, trial_idx=3, trial_uid=3)
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode != 0 and "기록 유실" in (r.stdout + r.stderr)

    # (f) manifest 파일 변조 → 계약 변경으로 거부
    os.remove(os.path.join(results, "stationary_session_state.json"))
    obj = json.load(open(manifest)); obj["measurement"]["ss_min_frames_forward"] = 13
    open(manifest, "w").write(json.dumps(obj))
    r = run(ws, "--check", "--resume", "s1")
    assert r.returncode != 0 and "계약 manifest 가 최초 실행과 다르다" in (r.stdout + r.stderr)


def test_resume_guard_streak_direction_and_stats_binding(tmp_path):
    ws = FakeWS(str(tmp_path / "ws"))
    results, manifest, sha = _fresh_artifacts(ws, "s2")
    # pos 0 에서 pre-decide 검열 1회 (stay) — 정합 stats 행 필요
    recs = [_header(manifest_sha=sha), _ev("trial_open", 2, **_ident(0, 1)),
            _ev("trial_final", 3, reason_or_outcome="sensor_stall", adopted=False,
                transition="stay", next_pos=0, censor_streak_after=1, stats_written=True,
                phase="standstill", commanded=None, apply_ok=None, **_ident(0, 1))]
    _write_events(results, recs)
    stats_dir = os.path.join(results, "stats"); os.makedirs(stats_dir)
    cols = ["trial_uid", "condition", "block_idx", "reason", "d_lat_bias", "fwd_truncated",
            "run_id", "segment_id", "cell_id"]
    row = [1, EXPC.SEQUENCE[0], 1, "sensor_stall", "", "", "run-1", "seg-1", 0]

    def write_stats(rows):
        with open(os.path.join(stats_dir, "training_stats_x.csv"), "w") as fh:
            fh.write(",".join(cols) + "\n")
            for r_ in rows:
                fh.write(",".join(str(v) for v in r_) + "\n")

    write_stats([row])
    # state streak 1 == replay 1 → 허용
    _write_state(results, sched_pos=0, trial_idx=1, trial_uid=1, censor_streak=1,
                 censor_streak_pos=0)
    r = run(ws, "--check", "--resume", "s2")
    assert r.returncode == 0, r.stdout + r.stderr
    # state streak 0 (final 뒤 저장 전 crash) → 허용
    _write_state(results, sched_pos=0, trial_idx=1, trial_uid=1, censor_streak=0)
    assert run(ws, "--check", "--resume", "s2").returncode == 0
    # state streak 2 > replay 1 → 거부 (state 가 정본을 앞섬)
    _write_state(results, sched_pos=0, trial_idx=1, trial_uid=1, censor_streak=2,
                 censor_streak_pos=0)
    r = run(ws, "--check", "--resume", "s2")
    assert r.returncode != 0 and "설명되지 않는다" in (r.stdout + r.stderr)
    # stats 행 유실 (event 가 stats_written 주장) → 거부
    _write_state(results, sched_pos=0, trial_idx=1, trial_uid=1, censor_streak=1,
                 censor_streak_pos=0)
    write_stats([])
    r = run(ws, "--check", "--resume", "s2")
    assert r.returncode != 0 and "측정 증거 유실" in (r.stdout + r.stderr)
    # header-only 인데 고아 C 행 → 거부
    _write_events(results, [_header(manifest_sha=sha)])
    _write_state(results)
    write_stats([row])
    r = run(ws, "--check", "--resume", "s2")
    assert r.returncode != 0 and "다른 출처의 행" in (r.stdout + r.stderr)
