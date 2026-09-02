#!/usr/bin/env python3
"""탐색 C 계약 manifest — 런처·노드·analyzer 가 **같은 pin** 을 쓰게 하는 유일한 코드 경로.

manifest 는 정규 직렬화(`sort_keys`, 최소 구분자) 한 JSON bytes 의 sha256 으로 식별한다.
세션명·시각 같은 휘발 값은 넣지 않는다 — 같은 계약이면 같은 sha 다.

  build  : 파일들을 hash 해 manifest 를 만든다 (실행 모듈 ↔ 저장소 소스 parity 도 요구)
  verify : manifest 파일을 다시 열어 동결 상수(EXPC)와 참조 파일 hash 를 재확인한다
  sha    : manifest 파일의 정규 sha 만 출력

설계: Codex `20260902_141059`(REVISE) → `141627`(승인). 관련 계약은
`results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md` §8-1·§9.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import exploratory_c as EXPC  # noqa: E402

SCHEMA = "expc_contract_manifest_v1"
DEFAULT_PROTOCOL_ID = "expc_c_v3"     # protocol_id 가 없는 manifest 는 v3(09-02 동결본) 다
# 실행 의미를 정하는 모듈 — R120 런처의 목록 + exploratory_c
RUNTIME_MODULES = ("sac_calibrator.py", "stationary_fsm.py", "exploratory_c.py",
                   "exploratory_a0.py",          # A0 계약 모듈 — 설치본 부재/stale 은 fail-closed (Codex F2)
                   "collection_integrity.py", "process_lifecycle.py",
                   "session_contract.py", "marker_tracker.py", "mdp.py")
# 런처가 pin 하는 파라미터 — manifest 에도 같은 값이 들어간다 (둘 중 하나만 바뀌면 sha 가 갈린다)
def learning_off(protocol) -> dict:
    return {"eval_mode": True, "resume": True, "updates_per_step": 0,
            "warmup_steps": 0, "ss_warmup_trials": 0, "ss_n_trials": protocol.n_cells}
ACTION_CONTRACT = {"ss_delta_x_range": 0.04, "ss_delta_y_range": 0.06,
                   "ss_delta_mass_range": 2.0, "commanded_atol": EXPC.COMMANDED_ATOL}
MEASUREMENT = {"ss_forward_distance_source": "marker", "lateral_source": "marker",
               "ss_min_marker_dist_m": 1.5, "ss_min_frames_forward": 14,
               "ss_ref_refresh_sec": 4.0, "ss_ref_refresh_min_frames": 5,
               "ss_ref_discard_on_low": True, "ss_reset_offset_each_trial": True,
               "ss_cell_censor_limit": EXPC.CELL_CENSOR_LIMIT}


def protocol_of(manifest: dict):
    return EXPC.get_protocol(str(manifest.get("protocol_id") or DEFAULT_PROTOCOL_ID))
BASELINE = [0.0, 0.0, 8.0]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def manifest_sha256(obj) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()


def _hex64(s: str) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def build_manifest(*, project: str, runtime_pkg: str, cfg_path: str,
                   launcher_path=None,
                   protocol_id: str = DEFAULT_PROTOCOL_ID) -> tuple[dict, list[str]]:
    """(manifest, errors). errors 가 비어 있지 않으면 manifest 를 쓰지 말 것."""
    errors: list[str] = []
    try:
        pr = EXPC.get_protocol(protocol_id)
    except KeyError as e:
        return {}, [str(e)]
    err = pr.verify_prereg(project)
    if err:
        errors.append(err)
    err = pr.verify_sequence(pr.sequence)
    if err:
        errors.append(f"동결 시퀀스: {err}")
    ckpt_abs = os.path.join(project, pr.ckpt_relpath)
    if not os.path.isfile(ckpt_abs):
        errors.append(f"checkpoint 파일이 없다: {ckpt_abs}")
        ckpt_sha = ""
    else:
        ckpt_sha = sha256_file(ckpt_abs)
        if ckpt_sha != pr.ckpt_sha256:
            errors.append(f"checkpoint sha 가 동결값과 다르다: {ckpt_sha} ≠ {pr.ckpt_sha256}")
    code: dict[str, str] = {}
    for name in RUNTIME_MODULES:
        src = os.path.join(project, "payload_rl", "payload_rl", name)
        rt = os.path.join(runtime_pkg, name)
        if not os.path.isfile(src):
            errors.append(f"저장소 소스가 없다: {src}")
            continue
        if not os.path.isfile(rt):
            errors.append(f"실행 모듈이 없다: {rt} — sync/build 필요")
            continue
        s_sha, r_sha = sha256_file(src), sha256_file(rt)
        if s_sha != r_sha:
            errors.append(f"실행 모듈이 저장소 소스와 다르다: {name} (source {s_sha[:12]} "
                          f"runtime {r_sha[:12]}) — 사용자 승인 아래 sync/build 먼저")
        code[name] = r_sha
    if not os.path.isfile(cfg_path):
        errors.append(f"installed config 가 없다: {cfg_path}")
        cfg_sha, cfg_real = "", ""
    else:
        cfg_real = os.path.realpath(cfg_path)
        cfg_sha = sha256_file(cfg_real)
    tools = {"expc_manifest.py": sha256_file(os.path.abspath(__file__))}
    for name in ("check_expc_resume.py", "analyze_exploratory_c.py"):
        p = os.path.join(project, "tools", name)
        if os.path.isfile(p):
            tools[name] = sha256_file(p)
        else:
            errors.append(f"도구가 없다: {p}")
    launchers = ([launcher_path] if isinstance(launcher_path, str) else list(launcher_path or []))
    for lp in launchers:
        # 래퍼(s2_exploratory_a0.sh)와 공통 런처 둘 다 pin 한다 (Codex F6) — `$0` 은 exec 뒤
        # 공통 런처만 가리키므로 래퍼는 EXPC_LAUNCHER_WRAPPER 로 따로 넘어온다.
        if os.path.isfile(lp):
            tools[os.path.basename(lp)] = sha256_file(lp)
        else:
            errors.append(f"런처 파일이 없다: {lp}")
    manifest = {
        "schema": SCHEMA,
        "prereg": {"relpath": pr.prereg_relpath, "sha256": pr.prereg_sha256},
        "schedule": {"sequence": list(pr.sequence),
                     "sequence_sha256": pr.sequence_sha256, "seed": pr.seed,
                     "block_size": pr.block_size, "n_cells": pr.n_cells,
                     "censor_limit": pr.censor_limit},
        "arms": {"baseline": BASELINE, "arms": list(pr.arms),
                 "fixed_delta": {k: list(v) for k, v in pr.fixed_delta.items()},
                 "policy_arms": list(pr.policy_arms)},
        "action_contract": ACTION_CONTRACT,
        "checkpoint": {"relpath": pr.ckpt_relpath, "abspath": os.path.abspath(ckpt_abs),
                       "sha256": ckpt_sha,
                       "training_manifest_sha256": pr.ckpt_training_manifest_sha256},
        "measurement": MEASUREMENT,
        "measurement_authority": "marker",
        "learning_off": learning_off(pr),
        "code": code,
        "installed_config": {"path": cfg_path, "realpath": cfg_real, "sha256": cfg_sha},
        "tools": tools,
    }
    if pr.protocol_id != DEFAULT_PROTOCOL_ID:
        manifest["protocol_id"] = pr.protocol_id
    return manifest, errors


def verify_manifest(manifest: dict, *, project: str, rehash: bool = True) -> list[str]:
    """동결 상수와 참조 파일 hash 를 다시 확인한다. 빈 리스트 = 통과."""
    errors: list[str] = []
    if manifest.get("schema") != SCHEMA:
        errors.append(f"schema 가 다르다: {manifest.get('schema')!r}")
    try:
        pr = protocol_of(manifest)
    except KeyError as e:
        return [str(e)]
    sch = manifest.get("schedule", {})
    if list(sch.get("sequence", [])) != list(pr.sequence):
        errors.append(f"manifest 의 시퀀스가 {pr.protocol_id} 동결 SEQUENCE 와 다르다")
    if sch.get("sequence_sha256") != pr.sequence_sha256:
        errors.append("manifest 의 sequence_sha256 이 동결값과 다르다")
    if manifest.get("prereg", {}).get("sha256") != pr.prereg_sha256:
        errors.append("manifest 의 prereg sha 가 동결값과 다르다")
    if "arms" in manifest.get("arms", {}) and list(manifest["arms"]["arms"]) != list(pr.arms):
        errors.append("manifest 의 팔 목록이 프로토콜과 다르다")
    fd = manifest.get("arms", {}).get("fixed_delta", {})
    for arm, want in pr.fixed_delta.items():
        got = fd.get(arm)
        if got is None or any(abs(float(a) - float(b)) > 0 for a, b in zip(got, want)) \
                or len(got) != 3:
            errors.append(f"manifest 의 {arm} 고정 delta 가 동결값과 다르다: {got}")
    ck = manifest.get("checkpoint", {})
    if ck.get("sha256") != pr.ckpt_sha256:
        errors.append("manifest 의 checkpoint sha 가 동결값과 다르다")
    if ck.get("training_manifest_sha256") != pr.ckpt_training_manifest_sha256:
        errors.append("manifest 의 training manifest sha 가 동결값과 다르다")
    lo = manifest.get("learning_off", {})
    for k, v in learning_off(pr).items():
        if lo.get(k) != v:
            errors.append(f"learning_off.{k} = {lo.get(k)!r} (기대 {v!r})")
    if manifest.get("measurement_authority") != "marker":
        errors.append("measurement_authority 가 marker 가 아니다")
    if not _hex64(manifest.get("installed_config", {}).get("sha256", "")):
        errors.append("installed_config sha 가 64-hex 가 아니다")
    if rehash:
        err = pr.verify_prereg(project)
        if err:
            errors.append(err)
        ckpt_abs = os.path.join(project, pr.ckpt_relpath)
        if not os.path.isfile(ckpt_abs):
            errors.append(f"checkpoint 파일이 없다: {ckpt_abs}")
        elif sha256_file(ckpt_abs) != pr.ckpt_sha256:
            errors.append("checkpoint 파일 sha 가 동결값과 다르다 (파일이 바뀌었다)")
        for name, sha in manifest.get("code", {}).items():
            src = os.path.join(project, "payload_rl", "payload_rl", name)
            if not os.path.isfile(src) or sha256_file(src) != sha:
                errors.append(f"저장소 소스 {name} 이 manifest 의 hash 와 다르다")
    return errors


def load_manifest(path: str) -> tuple[dict, str]:
    with open(path, "rb") as fh:
        raw = fh.read()
    obj = json.loads(raw.decode("utf-8"))
    return obj, manifest_sha256(obj)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--project", default=ROOT)
    b.add_argument("--runtime-pkg", required=True)
    b.add_argument("--cfg", required=True)
    b.add_argument("--launcher", action="append", default=[],
                   help="pin 할 런처 파일 (반복 가능: 공통 런처 + 래퍼)")
    b.add_argument("--protocol", default=DEFAULT_PROTOCOL_ID,
                   help="protocol_id (expc_c_v3 | expc_a0_v1). 런처가 pin 한다")
    b.add_argument("--out", help="쓰면 파일로 남긴다(정규 bytes). 없으면 sha 만 출력")
    v = sub.add_parser("verify")
    v.add_argument("--manifest", required=True)
    v.add_argument("--project", default=ROOT)
    v.add_argument("--expect-sha")
    v.add_argument("--no-rehash", action="store_true")
    s = sub.add_parser("sha")
    s.add_argument("--manifest", required=True)
    args = ap.parse_args()

    if args.cmd == "build":
        manifest, errors = build_manifest(project=args.project, runtime_pkg=args.runtime_pkg,
                                          cfg_path=args.cfg, launcher_path=args.launcher,
                                          protocol_id=args.protocol)
        if errors:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        sha = manifest_sha256(manifest)
        if args.out:
            if os.path.exists(args.out):
                print(f"ERROR: manifest 가 이미 있다: {args.out} (세션명을 바꿀 것)",
                      file=sys.stderr)
                return 1
            os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
            tmp = args.out + ".tmp"
            with open(tmp, "wb") as fh:
                fh.write(canonical_bytes(manifest))
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, args.out)
        print(sha)
        return 0
    if args.cmd == "sha":
        _, sha = load_manifest(args.manifest)
        print(sha)
        return 0
    obj, sha = load_manifest(args.manifest)
    errors = verify_manifest(obj, project=args.project, rehash=not args.no_rehash)
    if args.expect_sha and sha != args.expect_sha:
        errors.append(f"manifest sha {sha} ≠ 기대 {args.expect_sha}")
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
