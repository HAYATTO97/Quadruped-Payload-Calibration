#!/usr/bin/env python3
"""Hardware-free adversarial checks for the official R120 resume path."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "payload_rl"))

from payload_rl.collection_integrity import (  # noqa: E402
    ActionSchedule, CensorLedger, OUTCOME_RETAINED,
)


GUARD = ROOT / "tools" / "check_r120_resume.py"
LAUNCHER = ROOT / "scripts" / "s2_collect_sitea_r120.sh"
WRAPPER = ROOT / "scripts" / "s2_resume_sitea_r120.sh"
COLLECTION_INTEGRITY = ROOT / "payload_rl" / "payload_rl" / "collection_integrity.py"
COLLECTION_INTEGRITY_V3_SHA = (
    "e972f08c03c0adde779d3fbd085ce6209edfd5173f33de94e7547b0034214c4e"
)
SEED = 20260826
FAILS: list[str] = []


def check(cond: bool, name: str, note: str = "") -> None:
    print(f"  {'OK  ' if cond else 'FAIL'} {name}" + (f" — {note}" if note else ""))
    if not cond:
        FAILS.append(name)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def build_fixture(root: Path, n: int = 3) -> dict[str, Path]:
    session = "sitea_4.0m_r120_test"
    results = root / session
    config = root / "runtime" / "sac_stationary_config.yaml"
    runtime = root / "runtime" / "payload_rl"
    module = runtime / "sac_calibrator.py"
    migrated_module = runtime / "collection_integrity.py"
    config.parent.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)
    config.write_text("contract: r120\n", encoding="utf-8")
    module.write_text("# frozen runtime\n", encoding="utf-8")
    migrated_module.write_bytes(COLLECTION_INTEGRITY.read_bytes())

    schedule = ActionSchedule(SEED, 0.04, 0.06, 2.0, 180)
    ledger_path = results / "censor_ledger.jsonl"
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger = CensorLedger(str(ledger_path))
    for i in range(n):
        action = schedule.draw(i).astype(np.float32)
        ledger.record_pending(i, i + 1, "", action, trial_uid=i + 1)
        ledger.record(i, i + 1, "", action, OUTCOME_RETAINED,
                      commanded=action, apply_ok=True, trial_uid=i + 1)

    preflight = root / f"{session}_preflight.json"
    write_json(preflight, {
        "session": session,
        "installed_config": {
            "path": str(config), "realpath": str(config), "sha256": digest(config),
        },
        "runtime_pkg": str(runtime),
        "runtime_module_sha256": {
            module.name: digest(module),
            migrated_module.name: COLLECTION_INTEGRITY_V3_SHA,
        },
        "contract": {
            "n_trials": 120, "warmup_steps": 120, "updates_per_step": 0,
            "learning_starts": 1_000_000, "x_half": 0.04, "y_half": 0.06,
            "mass_half": 2.0, "action_seed": SEED, "action_schedule_len": 180,
            "behavior": "commanded_uniform_random",
        },
    })

    write_json(results / "stationary_session_state.json", {
        "schedule": "", "sched_pos": 0, "trial_idx": n, "trial_uid": n,
        "session_trials": 120, "warmup_trials": 0, "done": False,
        "updated_at": 1.0, "process_ts": "20260827_120000",
        "melon_schedule_path": "", "melon_schedule_sha256": "",
        "action_draw_index": n - 1, "action_schedule": schedule.provenance(),
    })

    actions = schedule.actions[:n].astype(np.float32)
    buffer_path = results / "buffer" / "replay_buffer.npz"
    buffer_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        buffer_path,
        states=np.zeros((n, 35), dtype=np.float32), actions=actions,
        rewards=np.arange(n, dtype=np.float32),
        next_states=np.zeros((n, 35), dtype=np.float32),
        dones=np.ones(n, dtype=np.bool_), d_laterals=np.linspace(0.01, 0.03, n),
    )

    stats = results / "20260827" / "stats" / "training_stats_20260827_120000.csv"
    stats.parent.mkdir(parents=True, exist_ok=True)
    with stats.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["reason", "trial_uid", "buffer_size"])
        writer.writeheader()
        for i in range(n):
            writer.writerow({"reason": "success", "trial_uid": i + 1, "buffer_size": i + 1})

    log_dir = results / "20260827" / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(log_dir / "step_transitions_20260827_120000.npz",
                        ep_id=np.arange(1, n + 1, dtype=np.int32), action=actions)
    with (log_dir / "sac_20260827_120000.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp", "event", "detail"])
        writer.writeheader()
        writer.writerow({"timestamp": "2026-08-27T12:00:00.000",
                         "event": "SS_TRIAL_START", "detail": "trial=1"})
        writer.writerow({"timestamp": "2026-08-27T12:00:10.000",
                         "event": "SS_MEASURE", "detail": f"trial={n}"})

    checkpoint = results / "checkpoints" / "latest.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"synthetic checkpoint")
    write_json(results / "checkpoints" / "meta.json", {
        "total_episodes": n, "total_steps": n,
        "contract": {
            "planned_valid_trials": 120, "warmup_steps": 120,
            "updates_per_step": 0, "learning_starts": 1_000_000,
            "online_updates_enabled": False, "training_stage": "offline_after_collection",
            "collection_behavior": "uniform_random", "lateral_source": "marker",
            "delta_x_range_m": 0.04, "delta_y_range_m": 0.06,
            "delta_mass_range_kg": 2.0,
        },
    })
    return {
        "results": results, "preflight": preflight, "config": config,
        "runtime": runtime, "module": module, "buffer": buffer_path,
        "state": results / "stationary_session_state.json",
        "ledger": ledger_path, "events": log_dir / "sac_20260827_120000.csv",
        "meta": results / "checkpoints" / "meta.json",
    }


def run_guard(paths: dict[str, Path]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([
        sys.executable, str(GUARD),
        "--results", str(paths["results"]),
        "--initial-preflight", str(paths["preflight"]),
        "--current-config", str(paths["config"]),
        "--current-runtime-pkg", str(paths["runtime"]),
        "--seed", str(SEED), "--json",
    ], capture_output=True, text=True)


def case(name: str, mutate=None, expect: str | None = None) -> dict | None:
    with tempfile.TemporaryDirectory(prefix="r120_resume_test_") as td:
        paths = build_fixture(Path(td))
        if mutate is not None:
            mutate(paths)
        result = run_guard(paths)
        out = result.stdout + result.stderr
        if expect is None:
            check(result.returncode == 0, name, f"rc={result.returncode} {out[:100]}")
            if result.returncode == 0:
                report = json.loads(result.stdout)
                check(report.get("ready") is True and report.get("valid_retained") == 3,
                      "정상 report = ready/retained 3")
                migrations = report.get("runtime_migrations") or []
                check(len(migrations) == 1
                      and migrations[0].get("module") == "collection_integrity.py"
                      and migrations[0].get("before_sha256") == COLLECTION_INTEGRITY_V3_SHA,
                      "승인된 runtime old→new migration이 report에 고정 기록")
                return report
        else:
            check(result.returncode != 0, name, f"rc={result.returncode}")
            check(expect in out, f"{name} 정확한 거부 사유", expect)
    return None


def add_start_only_segment(paths: dict[str, Path], *, stats_row: bool = False,
                           step_file: bool = False, marker_file: bool = False,
                           resume: bool = True,
                           token: str = "20260827_130000") -> None:
    log_dir = paths["results"] / "20260827" / "log"
    hhmmss = token.rsplit("_", 1)[-1]
    timestamp = (f"2026-08-27T{hhmmss[0:2]}:{hhmmss[2:4]}:{hhmmss[4:6]}.000")
    with (log_dir / f"sac_{token}.csv").open(
            "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp", "event", "detail"])
        writer.writeheader()
        writer.writerow({
            "timestamp": timestamp, "event": "START",
            "detail": f"session resume={resume} episodes=3 buffer=3",
        })
    stats = paths["results"] / "20260827" / "stats" / f"training_stats_{token}.csv"
    with stats.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["reason", "trial_uid", "buffer_size"])
        writer.writeheader()
        if stats_row:
            writer.writerow({"reason": "success", "trial_uid": 4, "buffer_size": 4})
    if step_file:
        np.savez_compressed(log_dir / f"step_transitions_{token}.npz",
                            ep_id=np.array([4], dtype=np.int32),
                            action=np.zeros((1, 3), dtype=np.float32))
    if marker_file:
        (log_dir / f"marker_frames_{token}.csv").write_text(
            "timestamp,trial_uid\n2026-08-27T13:00:01.000,4\n", encoding="utf-8")


def add_crash_pending(paths: dict[str, Path], *, update_state: bool = True,
                      requested=None, event: str | None = None,
                      stats_row: bool = False) -> None:
    schedule = ActionSchedule(SEED, 0.04, 0.06, 2.0, 180)
    action = (schedule.draw(3).astype(np.float32).tolist()
              if requested is None else requested)
    with paths["ledger"].open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "phase": "pending", "draw_index": 3, "trial_idx": 4,
            "trial_uid": 4, "condition": "", "requested": action,
            "commanded": None, "apply_ok": None, "outcome": "pending",
            "note": "", "mismatch": [],
        }) + "\n")
    if update_state:
        state = json.loads(paths["state"].read_text())
        state.update({"trial_idx": 4, "trial_uid": 4, "action_draw_index": 3})
        write_json(paths["state"], state)
    if event is not None:
        with paths["events"].open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow([
                "2026-08-27T12:01:00.000", event, "trial=4 uid=4"])
    if stats_row:
        stats = (paths["results"] / "20260827" / "stats" /
                 "training_stats_20260827_120000.csv")
        with stats.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["success", 4, 4])


def main() -> int:
    FAILS.clear()
    print("1) launcher/wrapper 정적 계약")
    launcher = LAUNCHER.read_text(encoding="utf-8")
    wrapper = WRAPPER.read_text(encoding="utf-8")
    check("--resume" in launcher and "RESUME=1" in launcher, "fresh launcher에 명시적 resume mode")
    check("check_r120_resume.py" in launcher, "실행 전 artifact guard 호출")
    check("resume:=$([" in launcher, "resume mode만 resume:=true 전달")
    check("--resume" in wrapper and "exec bash" in wrapper, "별도 resume 명령은 공통 계약 구현 호출")
    check("resume:=true" not in wrapper, "wrapper 단독 우회 파라미터 없음")

    print("\n2) 정상 fixture")
    case("정합한 미완료 세션 resume PASS")

    def empty_resume(paths):
        add_start_only_segment(paths)
    report = case("trial 전 종료된 START-only resume segment 허용", empty_resume)
    if report is not None:
        check(report.get("last_event") == "SS_MEASURE",
              "START-only 이전 안전 종료 event를 권위로 유지")
        check(report.get("ignored_start_only_event_segments")
              == ["sac_20260827_130000.csv"],
              "무시한 START-only segment를 report에 기록")

    def repeated_empty_resume(paths):
        add_start_only_segment(paths, token="20260827_130000")
        add_start_only_segment(paths, token="20260827_140000")
    report = case("연속 START-only resume segment도 모두 무작업이면 허용",
                  repeated_empty_resume)
    if report is not None:
        check(report.get("ignored_start_only_event_segments") == [
            "sac_20260827_130000.csv", "sac_20260827_140000.csv"],
            "연속 무작업 segment를 시간순 report에 기록")

    def crash_pending_with_nul(paths):
        add_crash_pending(paths, event="SS_REF_REFRESH")
        with paths["events"].open("ab") as stream:
            stream.write(b"\x00" * 1287)
    report = case("마지막 pending + active event + EOF NUL-only tail 복구 허용",
                  crash_pending_with_nul)
    if report is not None:
        recovery = report.get("planned_crash_recovery") or []
        check(len(recovery) == 1
              and recovery[0].get("draw_index") == 3
              and recovery[0].get("trial_uid") == 4
              and recovery[0].get("planned_outcome") == "crash_unresolved",
              "pending draw를 crash_unresolved 예정으로 report")
        check(report.get("attempted_after_recovery") == 4
              and report.get("censored_after_recovery") == 1
              and report.get("next_draw") == 4,
              "복구 후 attempted/censored/next_draw 명시")
        check(report.get("ignored_event_nul_tails") == [{
            "segment": "sac_20260827_120000.csv", "nul_bytes": 1287}],
            "무시한 EOF NUL-only 크기를 report")

    def wait_boundary_nul(paths):
        with paths["events"].open("ab") as stream:
            stream.write(b"\x00" * 64)
    report = case("pending 없는 WAIT_RETURN segment의 EOF NUL-only tail도 허용",
                  wait_boundary_nul)
    if report is not None:
        check(report.get("ignored_event_nul_tails") == [{
            "segment": "sac_20260827_120000.csv", "nul_bytes": 64}],
            "WAIT_RETURN NUL tail report")

    print("\n3) 적대 fixture는 fail-closed")

    def pending_state_mismatch(paths):
        add_crash_pending(paths, update_state=False)
    case("pending과 state가 불일치하면 거부", pending_state_mismatch,
         "pending과 state draw 불일치")

    def pending_schedule_mismatch(paths):
        add_crash_pending(paths, requested=[0.0, 0.0, 0.0])
    case("pending requested가 고정 행동표와 다르면 거부", pending_schedule_mismatch,
         "원장·행동표 불일치")

    def pending_with_stats(paths):
        add_crash_pending(paths, stats_row=True)
    case("pending trial_uid의 stats 행이 있으면 거부", pending_with_stats,
         "crash pending trial_uid가 stats에 이미 있다")

    def pending_with_final_event(paths):
        add_crash_pending(paths, event="SS_MEASURE")
    case("pending trial의 final event가 있으면 거부", pending_with_final_event,
         "crash pending trial에 final event가 이미 있다")

    def pending_with_unknown_event(paths):
        add_crash_pending(paths, event="UNRECOGNIZED_ACTIVE")
    case("pending과 알 수 없는 마지막 event 조합은 거부", pending_with_unknown_event,
         "허용되지 않는 마지막 event")

    def two_pending(paths):
        add_crash_pending(paths)
        schedule = ActionSchedule(SEED, 0.04, 0.06, 2.0, 180)
        with paths["ledger"].open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({
                "phase": "pending", "draw_index": 4, "trial_idx": 5,
                "trial_uid": 5, "condition": "",
                "requested": schedule.draw(4).astype(np.float32).tolist(),
                "commanded": None, "apply_ok": None, "outcome": "pending",
                "note": "", "mismatch": [],
            }) + "\n")
    case("미확정 pending이 여러 개면 거부", two_pending,
         "미확정 pending이 여러 개")

    def nul_inside_row(paths):
        raw = paths["events"].read_bytes()
        pos = raw.index(b"SS_MEASURE") + 2
        paths["events"].write_bytes(raw[:pos] + b"\x00" + raw[pos + 1:])
    case("event 행 내부 NUL은 거부", nul_inside_row,
         "NUL tail이 정상 개행 뒤에서 시작하지 않는다")

    def nul_then_data(paths):
        with paths["events"].open("ab") as stream:
            stream.write(b"\x00" * 8 + b"not-zero")
    case("EOF NUL 뒤 비-NUL 데이터는 거부", nul_then_data,
         "NUL 뒤에 비-NUL 데이터")

    def tamper_buffer(paths):
        with np.load(paths["buffer"], allow_pickle=False) as old:
            values = {key: old[key].copy() for key in old.files}
        values["actions"][1, 0] += 0.01
        np.savez_compressed(paths["buffer"], **values)
    case("buffer action 변조 거부", tamper_buffer, "buffer action")

    def tamper_runtime(paths):
        paths["module"].write_text("# changed runtime\n", encoding="utf-8")
    case("최초 실행 뒤 runtime 변경 거부", tamper_runtime, "runtime module이 바뀌었다")

    def done_state(paths):
        state = json.loads(paths["state"].read_text())
        state["done"] = True
        write_json(paths["state"], state)
    case("완료 state 거부", done_state, "done=true")

    def active_event(paths):
        with paths["events"].open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(["2026-08-27T12:01:00.000", "SS_TRIAL_START", "trial=4"])
    case("trial 진행 중 종료 흔적 거부", active_event, "WAIT_RETURN/IDLE")

    def start_with_stats(paths):
        add_start_only_segment(paths, stats_row=True)
    case("START segment에 stats 행이 있으면 거부", start_with_stats,
         "training_stats에 행")

    def start_with_bad_stats_header(paths):
        add_start_only_segment(paths)
        stats = (paths["results"] / "20260827" / "stats" /
                 "training_stats_20260827_130000.csv")
        stats.write_text("not_a_contract_field\n", encoding="utf-8")
    case("START segment의 stats header가 손상되면 거부", start_with_bad_stats_header,
         "training_stats header가 불완전")

    def start_with_step(paths):
        add_start_only_segment(paths, step_file=True)
    case("START segment에 step transition이 있으면 거부", start_with_step,
         "step transition 파일")

    def start_with_marker(paths):
        add_start_only_segment(paths, marker_file=True)
    case("START segment에 marker frame이 있으면 거부", start_with_marker,
         "marker frame 파일")

    def fresh_start(paths):
        add_start_only_segment(paths, resume=False)
    case("resume가 아닌 START-only segment 거부", fresh_start,
         "resume=True 기동이 아니다")

    def stale_meta(paths):
        meta = json.loads(paths["meta"].read_text())
        meta["total_steps"] = 2
        write_json(paths["meta"], meta)
    case("stale checkpoint meta 거부", stale_meta, "checkpoint total_steps")

    print()
    if FAILS:
        print(f"실패 {len(FAILS)}건: {', '.join(FAILS)}")
        return 1
    print("전부 통과")
    return 0


def test_r120_resume_guard_adversarial() -> None:
    assert main() == 0


if __name__ == "__main__":
    raise SystemExit(main())
