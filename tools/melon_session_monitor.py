#!/usr/bin/env python3
"""Read-only contract monitor for the L0-L7 melon collection.

The monitor never starts or moves the robot.  It binds resume state to the
exact schedule, records the operator's load acknowledgement, and counts only
successful finite transitions at the acknowledged true mass.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Sequence, Tuple


SCHEMA = "payload_rl.melon_collection_state.v1"


@dataclass(frozen=True)
class CollectionLevel:
    level: int
    melon_ids: Tuple[str, ...]
    added_g: float
    true_mass_kg: float
    required_valid: int


@dataclass(frozen=True)
class AuditReport:
    level: int
    valid_count: int
    required_valid: int
    complete: bool
    rejected_count: int


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ids(value: str) -> Tuple[str, ...]:
    value = value.strip()
    return () if value.lower() in ("", "empty") else tuple(value.split("+"))


def load_levels(path: str) -> Tuple[CollectionLevel, ...]:
    with open(path, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    levels = tuple(CollectionLevel(
        level=int(row["level"]), melon_ids=_ids(row["melon_ids"]),
        added_g=float(row["added_g"]), true_mass_kg=float(row["true_mass_kg"]),
        required_valid=int(row["valid_trials"])) for row in rows)
    if tuple(level.level for level in levels) != tuple(range(8)):
        raise ValueError("collection schedule must contain L0-L7 exactly once")
    if any(level.required_valid != 15 for level in levels):
        raise ValueError("every level must require exactly 15 valid transitions")
    if abs(levels[0].true_mass_kg - 9.0) > 1e-9:
        raise ValueError("logging baseline must be 9.000 kg")
    if any("8" in level.melon_ids for level in levels):
        raise ValueError("melon #8 is held out and prohibited during collection")
    return levels


def _write_state(state: dict) -> None:
    path = state.get("_state_path")
    if not path:
        return
    serializable = {k: v for k, v in state.items() if not k.startswith("_")}
    tmp = str(path) + ".tmp"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as stream:
        json.dump(serializable, stream, indent=2, sort_keys=True)
    os.replace(tmp, path)


def initialize_state(schedule_path: str, state_path: str) -> dict:
    schedule_hash = _sha256(schedule_path)
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as stream:
            state = json.load(stream)
        if state.get("schema") != SCHEMA:
            raise ValueError("collection state schema mismatch")
        if state.get("schedule_sha256") != schedule_hash:
            raise ValueError("collection schedule mismatch; refusing unsafe resume")
    else:
        load_levels(schedule_path)  # validate before first binding
        state = {
            "schema": SCHEMA,
            "schedule_sha256": schedule_hash,
            "acknowledged_level": None,
            "completed_levels": [],
            "valid_uids_by_level": {},
        }
    state["_state_path"] = state_path
    _write_state(state)
    return state


def acknowledge_load(state: dict, level: CollectionLevel, fsm_state: str,
                     melon_ids: Sequence[str] | None = None,
                     true_mass_kg: float | None = None) -> dict:
    if fsm_state != "SS_WAIT_RETURN":
        raise ValueError("physical load acknowledgement is allowed only in SS_WAIT_RETURN")
    completed = set(map(int, state.get("completed_levels", [])))
    if level.level > 0 and level.level - 1 not in completed:
        raise ValueError(
            f"L{level.level - 1} is not complete; refusing to advance to L{level.level}")
    actual_ids = tuple(melon_ids) if melon_ids is not None else level.melon_ids
    actual_mass = float(true_mass_kg) if true_mass_kg is not None else level.true_mass_kg
    if actual_ids != level.melon_ids:
        raise ValueError(f"melon IDs mismatch: expected {level.melon_ids}, got {actual_ids}")
    if "8" in actual_ids:
        raise ValueError("melon #8 is prohibited during training collection")
    if abs(actual_mass - level.true_mass_kg) > 0.0005:
        raise ValueError(
            f"true mass mismatch: expected {level.true_mass_kg:.4f}, got {actual_mass:.4f}")
    state["acknowledged_level"] = level.level
    state["acknowledged_melon_ids"] = list(level.melon_ids)
    state["acknowledged_true_mass_kg"] = level.true_mass_kg
    _write_state(state)
    return state


def audit_stats(state: dict, level: CollectionLevel,
                stats_paths: Iterable[str]) -> AuditReport:
    if state.get("acknowledged_level") != level.level:
        raise ValueError(f"L{level.level} has not been acknowledged")
    valid = set(state.get("valid_uids_by_level", {}).get(str(level.level), []))
    rejected = 0
    for path in stats_paths:
        with open(path, newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = f"{os.path.abspath(path)}::{row.get('trial_uid', '')}"
                try:
                    metric = float(row.get("d_lat_rms", "nan"))
                    mass = float(row.get("true_mass_kg", "nan"))
                except ValueError:
                    rejected += 1
                    continue
                accepted = (row.get("reason") == "success" and math.isfinite(metric)
                            and abs(mass - level.true_mass_kg) <= 0.0005)
                if accepted:
                    valid.add(key)
                else:
                    rejected += 1
    count = len(valid)
    state.setdefault("valid_uids_by_level", {})[str(level.level)] = sorted(valid)
    if count >= level.required_valid:
        completed = set(map(int, state.get("completed_levels", [])))
        completed.add(level.level)
        state["completed_levels"] = sorted(completed)
    _write_state(state)
    return AuditReport(level.level, count, level.required_valid,
                       count >= level.required_valid, rejected)


def _verify_g2(path: str) -> None:
    with open(path, encoding="utf-8") as stream:
        report = json.load(stream)
    if report.get("passed") is not True:
        raise ValueError("G2 report is absent or FAIL; collection is blocked")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--g2-report")
    parser.add_argument("--level", type=int)
    parser.add_argument("--ack", action="store_true")
    parser.add_argument("--fsm-state", default="")
    parser.add_argument("--melon-ids")
    parser.add_argument("--true-mass-kg", type=float)
    parser.add_argument("--stats", nargs="*")
    args = parser.parse_args()

    if args.g2_report:
        _verify_g2(args.g2_report)
    levels = load_levels(args.schedule)
    state = initialize_state(args.schedule, args.state)
    if args.level is None:
        print(json.dumps({k: v for k, v in state.items() if not k.startswith("_")}, indent=2))
        return
    if not 0 <= args.level < len(levels):
        parser.error("--level must be 0..7")
    level = levels[args.level]
    if args.ack:
        if args.melon_ids is None or args.true_mass_kg is None:
            parser.error("--ack requires --melon-ids and --true-mass-kg")
        state = acknowledge_load(state, level, args.fsm_state,
                                 _ids(args.melon_ids), args.true_mass_kg)
        print(f"ACK L{level.level}: {args.melon_ids}, {level.true_mass_kg:.4f} kg")
    if args.stats is not None:
        report = audit_stats(state, level, args.stats)
        print(json.dumps(report.__dict__, indent=2))


if __name__ == "__main__":
    main()
