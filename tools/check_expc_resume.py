#!/usr/bin/env python3
"""탐색 C(marker-only) 세션 **재개 전 read-only 가드**.

노드의 `_ensure_event_session()` 이 같은 재생을 한 번 더 하지만, 이 가드는 런처 `--check`
에서 사람이 읽을 **처분 지시**를 내고, 재개가 과학적으로 안전한지를 실행 모듈 parity·
manifest·checkpoint·state·stats 결속까지 한 번에 본다. 원본 세션에 **아무것도 쓰지 않는다**.

판정 (Codex `20260902_141059` F3/F4 · `141627` 경계 2):
  - event 0개 / header-only / header 체인만 (final 0)  → 물리 trial 없음 = 안전 no-op.
    state 없음 OR (pos 0·streak 0), C stats 행 0 이어야 한다.
  - open trial (`trial_open`/`action_pending` 잔존) → 거부, 명시적 처분 후 새 SESSION.
  - session_end 존재(complete/incomplete) / 재생 오류 / partial write → 거부.
  - state.pos > replay.pos → 거부(유실). state.pos < replay.pos → 복원 예정(허용).
    같은 pos: replay.streak − state.streak ∈ {0,1} 만 허용, state 가 앞서면 거부.
  - final ≥1 이면 stats ↔ final 7-튜플 결속과 stats_written 주장을 그대로 요구.
  - 최초 preflight 의 manifest sha·runtime module sha·config sha 가 현재와 같아야 한다.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
from payload_rl import exploratory_c as EXPC  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--manifest-sha256", required=True)
    ap.add_argument("--initial-preflight", required=True)
    ap.add_argument("--runtime-pkg", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--project", default=ROOT)
    ap.add_argument("--report", help="JSON 보고를 이 경로에 쓴다 (결과 디렉토리 밖이어야 한다)")
    args = ap.parse_args()

    reasons: list[str] = []
    mm = _load("expc_manifest")
    az = _load("analyze_exploratory_c")

    # 1) manifest — 파일 sha == pin, 동결 상수·ckpt·소스 재검
    try:
        manifest, msha = mm.load_manifest(args.manifest)
    except Exception as e:  # noqa: BLE001 — 파일 손상은 거부 사유로 보고한다
        manifest, msha = {}, ""
        reasons.append(f"manifest 를 읽을 수 없다: {e}")
    if msha and msha != args.manifest_sha256:
        reasons.append(f"manifest sha {msha} ≠ pin {args.manifest_sha256}")
    protocol = EXPC.C_V3
    if manifest:
        reasons += [f"manifest: {e}" for e in mm.verify_manifest(manifest, project=args.project)]
        try:
            protocol = mm.protocol_of(manifest)
        except KeyError as e:
            reasons.append(str(e))

    # 2) 최초 preflight — 계약·런타임·config 불변
    try:
        pre = json.load(open(args.initial_preflight))
    except Exception as e:  # noqa: BLE001
        pre = {}
        reasons.append(f"최초 preflight 를 읽을 수 없다: {e}")
    if pre:
        if pre.get("contract_manifest", {}).get("sha256") != args.manifest_sha256:
            reasons.append("최초 preflight 의 manifest sha 가 현재 pin 과 다르다 — 계약이 바뀌었다")
        for name, sha in (pre.get("runtime_module_sha256") or {}).items():
            rt = os.path.join(args.runtime_pkg, name)
            if not os.path.isfile(rt) or mm.sha256_file(rt) != sha:
                reasons.append(f"실행 모듈 {name} 이 최초 실행과 다르다 — 새 SESSION 으로 시작할 것")
        cfg_sha = pre.get("installed_config", {}).get("sha256")
        if os.path.isfile(args.cfg):
            if mm.sha256_file(os.path.realpath(args.cfg)) != cfg_sha:
                reasons.append("installed config 가 최초 실행과 다르다")
        else:
            reasons.append(f"installed config 가 없다: {args.cfg}")

    # 3) checkpoint — 파일 sha 재검
    ckpt = os.path.join(args.project, protocol.ckpt_relpath)
    if not os.path.isfile(ckpt) or mm.sha256_file(ckpt) != protocol.ckpt_sha256:
        reasons.append("동결 checkpoint 파일이 없거나 sha 가 다르다")

    # 4) events — 재생 (비종결 허용, ended/open/손상 거부)
    ev_path = os.path.join(args.results, "expc_events.jsonl")
    ev = None
    try:
        ev = az.load_events(ev_path, args.manifest_sha256, require_ended=False,
                            protocol=protocol)
    except SystemExit as e:  # analyzer 의 die() — 사유를 보고로 옮긴다
        reasons.append(f"event journal: {str(e).replace('ERROR: ', '')}")
    n_final = (len(ev["adopted"]) + len(ev["censored"])) if ev else 0
    replay_pos = ev["state"]["pos"] if ev else None
    replay_streak = ev["state"]["streak"] if ev else None

    # 5) state 파일 — F4 방향성 규칙
    state_path = os.path.join(args.results, "stationary_session_state.json")
    state_summary = None
    if os.path.isfile(state_path):
        try:
            state = json.load(open(state_path))
            pos = EXPC.strict_int(state.get("sched_pos", 0), "sched_pos")
            streak = EXPC.strict_int(state.get("censor_streak", 0), "censor_streak")
            streak_pos = EXPC.strict_int(state.get("censor_streak_pos", -1), "censor_streak_pos")
            done = state.get("done")
            state_summary = {"sched_pos": pos, "censor_streak": streak, "done": done}
            if done is True:
                reasons.append("state 가 done=true — 종결된 실행이다. 새 SESSION 으로 시작할 것")
            if ev is not None:
                if pos > replay_pos:
                    reasons.append(f"state pos {pos} > event 재생 {replay_pos} — 기록 유실")
                elif pos == replay_pos:
                    st_streak = streak if streak_pos == pos else 0
                    if st_streak > replay_streak or replay_streak - st_streak >= 2:
                        reasons.append(f"state streak {st_streak} 가 event 재생 {replay_streak} 과 "
                                       "설명되지 않는다")
        except (ValueError, json.JSONDecodeError) as e:
            reasons.append(f"state 파일 손상: {e}")
    elif ev is not None and (replay_pos != 0 or replay_streak != 0):
        reasons.append(f"state 파일이 없는데 event 는 pos {replay_pos}/streak {replay_streak} 다")

    # 6) stats ↔ final (부분 결속). header-only no-op 은 C 행 0 이어야 한다.
    stats_files = sorted(glob.glob(os.path.join(args.results, "**", "training_stats*.csv"),
                                   recursive=True))
    rows = []
    if stats_files:
        try:
            az.set_protocol(protocol)
            rows = az.load_rows(stats_files, allow_empty=True)
        except SystemExit as e:
            reasons.append(f"stats: {str(e).replace('ERROR: ', '')}")
    if ev is not None and not reasons:
        if n_final == 0:
            if rows:
                reasons.append(f"물리 trial 이 없는데 탐색 C stats 행이 {len(rows)}개 있다 — 다른 출처의 행")
        else:
            try:
                az.bind_events(rows, ev)
            except SystemExit as e:
                reasons.append(f"stats↔event 결속: {str(e).replace('ERROR: ', '')}")

    report = {
        "tool": "check_expc_resume/1.1.0",
        "protocol_id": protocol.protocol_id,
        "verdict": "ok" if not reasons else "refuse",
        "reasons": reasons,
        "events": None if ev is None else {
            "n_records": ev["n_records"], "n_finals": n_final,
            "replay_pos": replay_pos, "replay_streak": replay_streak,
            "run_id": ev["run_id"], "header_only_noop": (n_final == 0)},
        "state": state_summary,
        "stats_files": stats_files, "stats_c_rows": len(rows),
        "disposition": ("" if not reasons else
                        "재개 불가. 이 디렉토리는 진단 자료로 보존하고(삭제·수정 금지) 새 SESSION 으로 시작할 것"),
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        if os.path.abspath(args.report).startswith(os.path.abspath(args.results) + os.sep):
            print("ERROR: --report 는 결과 디렉토리 밖이어야 한다", file=sys.stderr)
            return 2
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if not reasons else 1


if __name__ == "__main__":
    sys.exit(main())
