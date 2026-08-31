#!/usr/bin/env python3
"""Fail-closed, read-only preflight for resuming one R120 collection session.

The running node already knows how to restore its replay buffer, ledger draw index and
stationary session state.  This guard decides whether it is scientifically safe to let
that recovery path run.  It never repairs or writes the source session: ledger parsing
that may repair a truncated tail is performed on a temporary copy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "payload_rl"))

from payload_rl.collection_integrity import (  # noqa: E402
    ActionSchedule, CensorLedger, OUTCOME_RETAINED,
)


# 최초 실수집 runtime provenance는 유지하되, 그 세션을 재개 불가능하게 만들었던 검증 버그만
# 정확한 old→new SHA 쌍으로 허용한다. 이름만 또는 새 hash만 맞는 임의 변경은 통과하지 않는다.
APPROVED_RUNTIME_MIGRATIONS = {
    (
        "collection_integrity.py",
        "e972f08c03c0adde779d3fbd085ce6209edfd5173f33de94e7547b0034214c4e",
        "75d3aeffa4d78901348e33c95665a9eea39200d1042f82c747f950848d5e2cc5",
    ): "r120_resume_float32_schedule_roundtrip_20260827",
}


class ResumeRefused(RuntimeError):
    pass


def require(cond: bool, message: str) -> None:
    if not cond:
        raise ResumeRefused(message)


def load_json(path: Path, label: str) -> dict[str, Any]:
    require(path.is_file(), f"{label}가 없다: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ResumeRefused(f"{label} JSON을 읽을 수 없다: {path}: {exc}") from exc
    require(isinstance(value, dict), f"{label}가 JSON object가 아니다: {path}")
    return value


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def same_float(got: Any, want: float, label: str, tol: float = 1e-12) -> None:
    try:
        ok = math.isfinite(float(got)) and abs(float(got) - float(want)) <= tol
    except Exception:
        ok = False
    require(ok, f"{label} 불일치: {got!r} != {want!r}")


def approved_runtime_migration(name: str, before: str, after: str) -> str | None:
    return APPROVED_RUNTIME_MIGRATIONS.get((name, before, after))


def validate_initial_preflight(
        path: Path, args: argparse.Namespace) -> tuple[dict[str, Any], list[dict[str, str]]]:
    pre = load_json(path, "최초 preflight")
    require(pre.get("session") == args.results.name,
            f"최초 preflight session 불일치: {pre.get('session')!r} != {args.results.name!r}")
    contract = pre.get("contract")
    require(isinstance(contract, dict), "최초 preflight에 contract object가 없다")
    exact = {
        "n_trials": args.n_trials,
        "warmup_steps": args.n_trials,
        "updates_per_step": 0,
        "learning_starts": args.learning_starts,
        "action_seed": args.seed,
        "action_schedule_len": args.schedule_len,
        "behavior": "commanded_uniform_random",
    }
    for key, want in exact.items():
        require(contract.get(key) == want,
                f"최초 preflight contract.{key} 불일치: {contract.get(key)!r} != {want!r}")
    for key, want in (("x_half", args.x_half), ("y_half", args.y_half),
                      ("mass_half", args.mass_half)):
        same_float(contract.get(key), want, f"최초 preflight contract.{key}")

    installed = pre.get("installed_config")
    require(isinstance(installed, dict), "최초 preflight installed_config가 없다")
    cfg_real = Path(str(installed.get("realpath", "")))
    require(cfg_real.is_file(), f"최초 실행 config 실경로가 현재 없다: {cfg_real}")
    require(args.current_config.resolve() == cfg_real.resolve(),
            f"현재 installed config 실경로가 최초 실행과 다르다: "
            f"{args.current_config.resolve()} != {cfg_real.resolve()}")
    require(sha256(cfg_real) == installed.get("sha256"),
            "최초 실행 이후 installed config 내용이 바뀌었다 — 같은 물리/계측 계약이 아니다")

    runtime_pkg = Path(str(pre.get("runtime_pkg", "")))
    hashes = pre.get("runtime_module_sha256")
    require(runtime_pkg.is_dir(), f"최초 runtime package가 현재 없다: {runtime_pkg}")
    require(args.current_runtime_pkg.resolve() == runtime_pkg.resolve(),
            f"현재 runtime package가 최초 실행과 다르다: "
            f"{args.current_runtime_pkg.resolve()} != {runtime_pkg.resolve()}")
    require(isinstance(hashes, dict) and hashes,
            "최초 preflight runtime_module_sha256가 비어 있다")
    migrations: list[dict[str, str]] = []
    for name, want in hashes.items():
        module = runtime_pkg / str(name)
        require(module.is_file(), f"최초 runtime module이 현재 없다: {module}")
        current = sha256(module)
        if current != want:
            reason = approved_runtime_migration(str(name), str(want), current)
            require(reason is not None,
                    f"최초 실행 이후 runtime module이 바뀌었다: {name}")
            migrations.append({
                "module": str(name), "before_sha256": str(want),
                "after_sha256": current, "reason": reason,
            })
    return pre, migrations


def validate_state(path: Path, schedule: ActionSchedule,
                   args: argparse.Namespace) -> dict[str, Any]:
    state = load_json(path, "stationary session state")
    require(state.get("done") is False,
            "session state가 done=true다 — 완료된 세션은 재개할 수 없다")
    require(state.get("schedule", "") == "" and int(state.get("sched_pos", 0)) == 0,
            "R120은 조건 schedule을 쓰지 않아야 한다")
    require(int(state.get("session_trials", -1)) == args.n_trials,
            f"state session_trials가 {args.n_trials}이 아니다")
    require(int(state.get("warmup_trials", -1)) == 0,
            "state warmup_trials가 0이 아니다")
    trial_idx = int(state.get("trial_idx", -1))
    trial_uid = int(state.get("trial_uid", -1))
    draw_idx = int(state.get("action_draw_index", -1))
    require(trial_idx >= 0 and trial_uid >= 0 and draw_idx >= 0,
            "state trial_idx/trial_uid/action_draw_index가 음수다")
    saved = state.get("action_schedule")
    require(isinstance(saved, dict), "state action_schedule provenance가 없다")
    try:
        restored = ActionSchedule.from_provenance(saved, verify=True)
    except Exception as exc:
        raise ResumeRefused(f"state 행동표 provenance를 재생성할 수 없다: {exc}") from exc
    require(restored.sha256() == schedule.sha256(),
            "state 행동표와 이번 resume 행동표 SHA가 다르다")
    return state


def load_ledger_read_only(path: Path) -> CensorLedger:
    require(path.is_file() and path.stat().st_size > 0, f"검열 원장이 없거나 비었다: {path}")
    raw = path.read_bytes()
    require(raw.endswith(b"\n"),
            "검열 원장 마지막 줄이 개행으로 끝나지 않는다 — 자동 수리 없이 원본 점검이 필요하다")
    try:
        for line_no, line in enumerate(raw.splitlines(), 1):
            if line.strip():
                json.loads(line)
    except Exception as exc:
        raise ResumeRefused(f"검열 원장 JSONL 손상(line {line_no}): {exc}") from exc
    with tempfile.TemporaryDirectory(prefix="r120_resume_ledger_") as td:
        copied = Path(td) / "censor_ledger.jsonl"
        shutil.copy2(path, copied)
        try:
            ledger = CensorLedger.resume_from(str(copied))
        except Exception as exc:
            raise ResumeRefused(f"검열 원장을 복원할 수 없다: {exc}") from exc
        # Detach from the temporary path; the returned object is read-only from here.
        ledger.jsonl_path = None
        return ledger


def validate_ledger(
        path: Path, schedule: ActionSchedule, state: dict[str, Any],
        args: argparse.Namespace) -> tuple[CensorLedger, list[dict[str, Any]]]:
    ledger = load_ledger_read_only(path)
    unresolved = ledger.unresolved_pending()
    require(len(unresolved) <= 1,
            f"미확정 pending이 여러 개다: {[a.draw_index for a in unresolved]}")
    prefix = ledger.strict_prefix_check(include_pending=True)
    require(not prefix, f"원장 draw prefix 무결성 실패: {prefix}")
    mismatch = ledger.verify_against_schedule(schedule)
    require(not mismatch, f"원장·행동표 불일치: {mismatch}")
    require(0 < ledger.n_retained < args.n_trials,
            f"retained={ledger.n_retained} — 1..{args.n_trials - 1}인 미완료 세션만 resume 가능")
    require(ledger.n_attempted < args.schedule_len,
            f"attempted={ledger.n_attempted}가 시도 상한 {args.schedule_len}에 도달했다")
    state_draw = int(state["action_draw_index"])
    crash_recovery: list[dict[str, Any]] = []
    if unresolved:
        pending = unresolved[0]
        # record_pending 은 행동 적용 전에 durable 하게 쓰인다. final 이 없으면 적용 여부를
        # 알 수 없으므로 **딱 마지막 한 draw** 만 crash_unresolved 로 닫을 예정으로 허용한다.
        require(pending.draw_index == ledger.n_attempted,
                f"pending draw가 final prefix 바로 다음이 아니다: "
                f"{pending.draw_index} != {ledger.n_attempted}")
        require(ledger.next_draw() == ledger.n_attempted + 1,
                "pending 포함 next_draw가 attempted+1이 아니다")
        require(ledger.next_draw() < args.schedule_len,
                f"pending을 검열하면 다음 draw {ledger.next_draw()}가 시도 상한에 닿는다")
        require(state_draw == pending.draw_index,
                f"pending과 state draw 불일치: {pending.draw_index} != {state_draw}")
        require(int(state["trial_idx"]) == pending.trial_idx,
                f"pending과 state trial_idx 불일치: "
                f"{pending.trial_idx} != {state['trial_idx']}")
        require(pending.trial_uid is not None
                and int(state["trial_uid"]) == int(pending.trial_uid),
                f"pending과 state trial_uid 불일치: "
                f"{pending.trial_uid} != {state['trial_uid']}")
        require(pending.condition in (None, ""),
                f"R120 pending condition이 비어 있지 않다: {pending.condition!r}")
        crash_recovery.append({
            "draw_index": int(pending.draw_index),
            "trial_idx": int(pending.trial_idx),
            "trial_uid": int(pending.trial_uid),
            "planned_outcome": "crash_unresolved",
            "next_draw_after_close": int(ledger.next_draw()),
        })
    else:
        require(ledger.next_draw() == ledger.n_attempted,
                "원장 next_draw와 attempted 수가 다르다")
        require(state_draw <= ledger.next_draw(),
                f"state draw가 원장보다 앞선다: {state_draw} > {ledger.next_draw()}")
        require(ledger.next_draw() - state_draw <= 1,
                f"state draw가 원장보다 2 이상 뒤처졌다: "
                f"{state_draw} vs {ledger.next_draw()}")
    final_uids = [a.trial_uid for a in ledger.attempts]
    require(all(uid is not None for uid in final_uids), "원장 final 중 trial_uid가 없는 행이 있다")
    require(len(final_uids) == len(set(final_uids)), "원장 final trial_uid가 중복됐다")
    if unresolved:
        require(unresolved[0].trial_uid not in set(final_uids),
                "pending trial_uid가 final trial_uid와 중복됐다")
    require(int(state["trial_uid"]) >= max(int(x) for x in final_uids),
            "state trial_uid가 원장 final trial_uid보다 뒤다")
    return ledger, crash_recovery


def validate_buffer(path: Path, ledger: CensorLedger) -> None:
    require(path.is_file() and path.stat().st_size > 0, f"replay buffer가 없다: {path}")
    required = ("states", "actions", "rewards", "next_states", "dones", "d_laterals")
    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [key for key in required if key not in data.files]
            require(not missing, f"replay buffer 필드 누락: {missing}")
            lengths = {key: len(data[key]) for key in required}
            require(len(set(lengths.values())) == 1, f"replay buffer 배열 길이 불일치: {lengths}")
            n = lengths["rewards"]
            require(n == ledger.n_retained,
                    f"buffer={n} != ledger retained={ledger.n_retained}")
            require(data["actions"].shape == (n, 3),
                    f"buffer action shape가 (N,3)이 아니다: {data['actions'].shape}")
            for key in ("states", "actions", "rewards", "next_states", "d_laterals"):
                require(np.isfinite(data[key]).all(), f"buffer {key}에 NaN/Inf가 있다")
            require(bool(np.asarray(data["dones"], dtype=bool).all()),
                    "stationary retained buffer의 done이 전부 true가 아니다")
            want = ledger.retained_actions().astype(np.float32)
            require(np.allclose(data["actions"], want, rtol=0.0, atol=1e-7),
                    "buffer action 순서/값이 ledger retained action과 다르다")
    except ResumeRefused:
        raise
    except Exception as exc:
        raise ResumeRefused(f"replay buffer를 읽을 수 없다: {path}: {exc}") from exc


def collect_csv(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                rows.extend(csv.DictReader(stream))
        except Exception as exc:
            raise ResumeRefused(f"CSV를 읽을 수 없다: {path}: {exc}") from exc
    return rows


def collect_event_csv(path: Path) -> tuple[list[dict[str, str]], int]:
    """Event CSV를 원본 수정 없이 읽고 EOF의 NUL-only crash tail만 무시한다.

    전원 차단 시 마지막 정상 개행 뒤 파일 할당 블록이 NUL로 남을 수 있다. 데이터 행
    내부 NUL, NUL 뒤 비-NUL, 개행에 정렬되지 않은 tail은 손상 범위를 알 수 없으므로
    계속 fail-closed한다.
    """
    try:
        raw = path.read_bytes()
        nul_at = raw.find(b"\x00")
        nul_count = 0
        if nul_at >= 0:
            tail = raw[nul_at:]
            require(nul_at > 0 and raw[nul_at - 1:nul_at] == b"\n",
                    f"event CSV NUL tail이 정상 개행 뒤에서 시작하지 않는다: {path}")
            require(bool(tail) and not tail.strip(b"\x00"),
                    f"event CSV NUL 뒤에 비-NUL 데이터가 있다: {path}")
            nul_count = len(tail)
            raw = raw[:nul_at]
        text = raw.decode("utf-8")
        rows = list(csv.DictReader(text.splitlines()))
    except ResumeRefused:
        raise
    except Exception as exc:
        raise ResumeRefused(f"event CSV를 읽을 수 없다: {path}: {exc}") from exc
    return rows, nul_count


def event_segment_token(path: Path) -> str:
    prefix = "sac_"
    require(path.name.startswith(prefix) and path.suffix == ".csv",
            f"event CSV 이름이 예상 형식이 아니다: {path}")
    token = path.stem[len(prefix):]
    require(bool(token), f"event CSV timestamp token이 비었다: {path}")
    return token


def require_noop_resume_segment(path: Path, rows: list[dict[str, str]]) -> None:
    """Accept only a resume process that stopped before any trial activity.

    Node construction always creates an event CSV and a header-only stats CSV, then
    records START.  A process stopped at that initial menu can therefore leave a new
    segment even though ledger/state/buffer/checkpoint are untouched.  Do not let that
    bookkeeping-only segment permanently poison the session, but fail closed on every
    observable sign that a trial reached the segment.
    """
    require(len(rows) == 1 and rows[0].get("event") == "START",
            f"마지막 START segment에 다른 event가 있다: {path.name}")
    require("resume=True" in rows[0].get("detail", ""),
            f"START-only segment가 resume=True 기동이 아니다: {path.name}")

    token = event_segment_token(path)
    date_dir = path.parent.parent
    stats = date_dir / "stats" / f"training_stats_{token}.csv"
    require(stats.is_file(),
            f"START-only segment의 matching training_stats가 없다: {stats}")
    try:
        with stats.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = set(reader.fieldnames or [])
            stats_rows = list(reader)
    except Exception as exc:
        raise ResumeRefused(
            f"START-only segment의 training_stats를 읽을 수 없다: {stats}: {exc}") from exc
    require({"reason", "trial_uid", "buffer_size"}.issubset(fields),
            f"START-only segment의 training_stats header가 불완전하다: {stats.name}")
    require(not stats_rows,
            f"START-only segment의 training_stats에 행이 있다: {stats.name}")

    step = path.parent / f"step_transitions_{token}.npz"
    marker = path.parent / f"marker_frames_{token}.csv"
    require(not step.exists(),
            f"START-only segment에 step transition 파일이 있다: {step.name}")
    require(not marker.exists(),
            f"START-only segment에 marker frame 파일이 있다: {marker.name}")


def validate_stats(results: Path, ledger: CensorLedger,
                   forbidden_uids: set[int] | None = None) -> int:
    paths = sorted(results.glob("*/stats/training_stats_*.csv"))
    require(paths, "training_stats CSV가 없다")
    rows = collect_csv(paths)
    # A retained R120 transition can be either a normal measurement or a terminal
    # penalty transition.  The ledger's retained trial_uid set, not reason=success,
    # is therefore the authority for which stats rows belong to the replay buffer.
    want_uids = [int(a.trial_uid) for a in ledger.attempts
                 if a.outcome == OUTCOME_RETAINED and a.trial_uid is not None]
    try:
        retained_rows = [row for row in rows
                         if row.get("trial_uid") not in (None, "")
                         and int(row["trial_uid"]) in set(want_uids)]
        got_uids = [int(row["trial_uid"]) for row in retained_rows]
    except Exception as exc:
        raise ResumeRefused(f"stats trial_uid를 읽을 수 없다: {exc}") from exc
    require(len(retained_rows) == ledger.n_retained,
            f"stats retained rows={len(retained_rows)} != ledger retained={ledger.n_retained}")
    require(len(got_uids) == len(set(got_uids)), "stats retained trial_uid가 중복됐다")
    require(set(got_uids) == set(want_uids),
            "stats retained trial_uid 집합이 ledger retained와 다르다")
    if forbidden_uids:
        present = {int(row["trial_uid"]) for row in rows
                   if row.get("trial_uid") not in (None, "")}
        require(not (present & forbidden_uids),
                f"crash pending trial_uid가 stats에 이미 있다: "
                f"{sorted(present & forbidden_uids)}")
    for row in retained_rows:
        require(row.get("buffer_size") not in (None, ""), "stats retained 행에 buffer_size가 없다")
    return len(paths)


def validate_step_logs(results: Path, ledger: CensorLedger) -> int:
    paths = sorted(results.glob("*/log/step_transitions_*.npz"))
    require(paths, "step transition NPZ가 없다")
    all_uids: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    for path in paths:
        try:
            with np.load(path, allow_pickle=False) as data:
                require("ep_id" in data.files and "action" in data.files,
                        f"step log 필드 누락: {path}")
                all_uids.append(np.asarray(data["ep_id"], dtype=np.int64))
                all_actions.append(np.asarray(data["action"], dtype=np.float32))
        except ResumeRefused:
            raise
        except Exception as exc:
            raise ResumeRefused(f"step log를 읽을 수 없다: {path}: {exc}") from exc
    uids = np.concatenate(all_uids) if all_uids else np.empty(0, dtype=np.int64)
    actions = np.concatenate(all_actions, axis=0) if all_actions else np.empty((0, 3))
    require(len(uids) == ledger.n_retained,
            f"step transitions={len(uids)} != ledger retained={ledger.n_retained}")
    require(len(set(int(x) for x in uids)) == len(uids), "step transition ep_id가 중복됐다")
    want_uids = [int(a.trial_uid) for a in ledger.attempts
                 if a.outcome == OUTCOME_RETAINED and a.trial_uid is not None]
    require(set(int(x) for x in uids) == set(want_uids),
            "step transition ep_id 집합이 ledger retained와 다르다")
    by_uid = {int(uid): actions[i] for i, uid in enumerate(uids)}
    for attempt in ledger.attempts:
        if attempt.outcome == OUTCOME_RETAINED:
            require(np.allclose(by_uid[int(attempt.trial_uid)], attempt.requested,
                                rtol=0.0, atol=1e-7),
                    f"step action이 ledger와 다르다: uid={attempt.trial_uid}")
    return len(paths)


def _event_mentions_trial(row: dict[str, str], trial_idx: int, trial_uid: int) -> bool:
    detail = row.get("detail", "")
    return bool(re.search(rf"\btrial={trial_idx}(?:/|\b)", detail)
                or re.search(rf"\buid={trial_uid}\b", detail))


def validate_events(
        results: Path, crash_recovery: list[dict[str, Any]] | None = None,
        ) -> tuple[int, str, list[str], list[dict[str, Any]]]:
    paths = sorted(results.glob("*/log/sac_*.csv"))
    require(paths, "event CSV가 없다")
    segments: list[tuple[Path, list[dict[str, str]]]] = []
    nul_tails: list[dict[str, Any]] = []
    for path in paths:
        rows, nul_count = collect_event_csv(path)
        require(rows, f"event CSV에 행이 없다: {path}")
        if nul_count:
            nul_tails.append({"segment": path.name, "nul_bytes": nul_count})
        rows.sort(key=lambda row: row.get("timestamp", ""))
        segments.append((path, rows))
    segments.sort(key=lambda item: item[1][-1].get("timestamp", ""))

    rows = [row for _, segment_rows in segments for row in segment_rows]
    forbidden = {"SS_INTEGRITY_ABORT", "SS_LEDGER_FAIL", "SS_SESSION_END"}
    bad = [row.get("event", "") for row in rows if row.get("event") in forbidden]
    require(not bad, f"재개 금지 event가 있다: {sorted(set(bad))}")

    # A resume stopped at the initial menu writes a bookkeeping-only START segment.
    # Ignore only consecutive trailing segments that prove they contain no trial data.
    ignored_start_only: list[str] = []
    while (segments and not crash_recovery
           and segments[-1][1][-1].get("event", "") == "START"):
        path, segment_rows = segments.pop()
        require_noop_resume_segment(path, segment_rows)
        ignored_start_only.append(path.name)
    require(segments,
            "START-only segment 이전에 안전한 trial 종료 event가 없다")

    last = segments[-1][1][-1].get("event", "")
    wait_return_events = {
        "SS_MEASURE", "SS_ABORT_FORWARD", "SS_LOW_FRAMES", "SS_TRIAL_DISCARD",
        "SS_ABORT", "SS_REF_FAIL", "SS_REF_REFRESH_LOW", "SS_REF_CONFIG_BAD",
        "SS_SETPARAM_FAIL", "SS_SETPARAM_FAIL_START", "SS_COMMAND_MISMATCH",
    }
    if crash_recovery:
        pending = crash_recovery[0]
        final_events = {"SS_MEASURE", "SS_ABORT_FORWARD"}
        bad_pending_final = [row.get("event", "") for row in rows
                             if row.get("event", "") in final_events
                             and _event_mentions_trial(
                                 row, pending["trial_idx"], pending["trial_uid"])]
        require(not bad_pending_final,
                f"crash pending trial에 final event가 이미 있다: {bad_pending_final}")
        # 마지막 event가 active여도 해당 draw는 검열하고 재사용하지 않는다. WAIT_RETURN
        # event면 crash tail이 유실되어 직전 완료 trial만 보이는 경우로 허용한다.
        crash_active_events = {
            "START", "SS_SESSION_START", "SS_TRIAL_START", "SS_DECIDE",
            "SS_REF_REFRESH", "SS_DLAT_SETTLE_ABORT",
        }
        require(last in wait_return_events or last in crash_active_events,
                f"crash pending과 함께 허용되지 않는 마지막 event다: {last!r}")
    else:
        require(last in wait_return_events,
                f"마지막 event가 WAIT_RETURN/IDLE 종료 event가 아니다: {last!r} — "
                "trial 종료 후 대기 상태에서 끝낸 세션만 resume 가능")
    ignored_start_only.reverse()
    return len(paths), last, ignored_start_only, nul_tails


def validate_checkpoint(results: Path, ledger: CensorLedger,
                        args: argparse.Namespace) -> dict[str, Any]:
    latest = results / "checkpoints" / "latest.pt"
    require(latest.is_file() and latest.stat().st_size > 0, f"latest checkpoint가 없다: {latest}")
    meta = load_json(results / "checkpoints" / "meta.json", "checkpoint meta")
    require(int(meta.get("total_steps", -1)) == ledger.n_retained,
            f"checkpoint total_steps={meta.get('total_steps')} != retained={ledger.n_retained}")
    require(int(meta.get("total_episodes", -1)) == ledger.n_retained,
            f"checkpoint total_episodes={meta.get('total_episodes')} != retained={ledger.n_retained}")
    contract = meta.get("contract")
    require(isinstance(contract, dict), "checkpoint meta contract가 없다")
    expected = {
        "planned_valid_trials": args.n_trials,
        "warmup_steps": args.n_trials,
        "updates_per_step": 0,
        "learning_starts": args.learning_starts,
        "online_updates_enabled": False,
        "training_stage": "offline_after_collection",
        "collection_behavior": "uniform_random",
        "lateral_source": "marker",
    }
    for key, want in expected.items():
        require(contract.get(key) == want,
                f"checkpoint contract.{key} 불일치: {contract.get(key)!r} != {want!r}")
    for key, want in (("delta_x_range_m", args.x_half),
                      ("delta_y_range_m", args.y_half),
                      ("delta_mass_range_kg", args.mass_half)):
        same_float(contract.get(key), want, f"checkpoint contract.{key}")
    return meta


def check_resume(args: argparse.Namespace) -> dict[str, Any]:
    results = args.results.resolve()
    require(results.is_dir(), f"기존 results 디렉터리가 없다: {results}")
    require(results.name and results.name == args.results.name,
            "results 경로 해석이 예상과 다르다")
    verdict = results / "session_verdict.json"
    require(not verdict.exists(),
            f"session_verdict가 이미 있다 — 완료/부적격 판정 세션은 재개 금지: {verdict}")

    initial = args.initial_preflight.resolve()
    pre, runtime_migrations = validate_initial_preflight(initial, args)
    schedule = ActionSchedule(args.seed, args.x_half, args.y_half,
                              args.mass_half, args.schedule_len)
    state = validate_state(results / "stationary_session_state.json", schedule, args)
    ledger, crash_recovery = validate_ledger(
        results / "censor_ledger.jsonl", schedule, state, args)
    validate_buffer(results / "buffer" / "replay_buffer.npz", ledger)
    event_segments, last_event, ignored_start_only, event_nul_tails = validate_events(
        results, crash_recovery)
    pending_uids = {int(item["trial_uid"]) for item in crash_recovery}
    stats_segments = validate_stats(results, ledger, pending_uids)
    step_segments = validate_step_logs(results, ledger)
    validate_checkpoint(results, ledger, args)

    return {
        "schema": "payload_rl.r120_resume_guard.v1",
        "session": results.name,
        "results_dir": str(results),
        "initial_preflight": str(initial),
        "initial_preflight_sha256": sha256(initial),
        "action_schedule_sha256": schedule.sha256(),
        "valid_retained": ledger.n_retained,
        "attempted": ledger.n_attempted,
        "censored": ledger.n_censored,
        "planned_crash_recovery": crash_recovery,
        "attempted_after_recovery": ledger.n_attempted + len(crash_recovery),
        "censored_after_recovery": ledger.n_censored + len(crash_recovery),
        "next_draw": ledger.next_draw(),
        "state_trial_idx": int(state["trial_idx"]),
        "state_trial_uid": int(state["trial_uid"]),
        "state_draw_index": int(state["action_draw_index"]),
        "stats_segments": stats_segments,
        "step_segments": step_segments,
        "event_segments": event_segments,
        "last_event": last_event,
        "ignored_start_only_event_segments": ignored_start_only,
        "ignored_event_nul_tails": event_nul_tails,
        "runtime_pkg": pre["runtime_pkg"],
        "runtime_migrations": runtime_migrations,
        "ready": True,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--initial-preflight", type=Path, required=True)
    parser.add_argument("--current-config", type=Path, required=True)
    parser.add_argument("--current-runtime-pkg", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-trials", type=int, default=120)
    parser.add_argument("--schedule-len", type=int, default=180)
    parser.add_argument("--learning-starts", type=int, default=1_000_000)
    parser.add_argument("--x-half", type=float, default=0.04)
    parser.add_argument("--y-half", type=float, default=0.06)
    parser.add_argument("--mass-half", type=float, default=2.0)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = check_resume(args)
    except ResumeRefused as exc:
        print(f"[FAIL] R120 resume 거부: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print("[ok] R120 resume artifact 정합성")
        print(f"     retained={report['valid_retained']}/120 "
              f"attempted={report['attempted']}/180 next_draw={report['next_draw']}")
        print(f"     stats/step/event segments="
              f"{report['stats_segments']}/{report['step_segments']}/{report['event_segments']}")
        if report["ignored_start_only_event_segments"]:
            print("     ignored START-only resume segments="
                  + ",".join(report["ignored_start_only_event_segments"]))
        if report["planned_crash_recovery"]:
            item = report["planned_crash_recovery"][0]
            print(f"     crash pending draw={item['draw_index']} trial={item['trial_idx']} "
                  "→ crash_unresolved 예정 (재사용 금지)")
        if report["ignored_event_nul_tails"]:
            print("     ignored EOF NUL-only event tails="
                  + ",".join(f"{x['segment']}:{x['nul_bytes']}B"
                             for x in report["ignored_event_nul_tails"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
