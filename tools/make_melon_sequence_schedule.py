#!/usr/bin/env python3
"""참외 sequence-v2 balanced schedule 생성 (하드웨어 불필요).

기존 v1 산출물(`experiments/melon_202608/generated/`)은 건드리지 않고 별도 폴더에 쓴다.
behavior_target_y grid 가 비어 있으면 아무것도 만들지 않고 실패한다 (fail-closed).

  python3 tools/make_melon_sequence_schedule.py --panel-repeats 2
"""

import argparse
import csv
import hashlib
import json
import os
import sys

import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.melon_action import ActionBoundError, require_grid   # noqa: E402
from payload_rl.melon_protocol import load_registry                  # noqa: E402
from payload_rl.melon_sequence import (PANEL_SIZE, STEPS_PER_SEQUENCE,  # noqa: E402
                                       build_schedule, position_counts,
                                       schedule_sha256, valid_transition_slots,
                                       verify_schedule)

FIELDS = ["sequence_id", "panel_repeat", "step_idx", "added_melon_id",
          "cumulative_melon_ids", "added_mass_g", "logged_true_mass_kg",
          "behavior_target_y", "sequence_done"]


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(
        ROOT, "payload_rl", "config", "melon_sequence_v2.yaml"))
    ap.add_argument("--registry", default=os.path.join(
        ROOT, "experiments", "melon_202608", "melons.json"))
    ap.add_argument("--out-dir", default=os.path.join(
        ROOT, "experiments", "melon_202608", "generated_sequence_v2"))
    ap.add_argument("--panel-repeats", type=int, default=None,
                    help="기본은 config 의 pilot_panel_repeats")
    ap.add_argument("--dry-run", action="store_true",
                    help="파일을 쓰지 않고 검증만 한다")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)["melon_sequence_v2"]
    repeats = (args.panel_repeats if args.panel_repeats is not None
               else int(cfg["pilot_panel_repeats"]))

    try:
        grid = require_grid(cfg.get("behavior_target_y_grid"),
                            f"{args.config}:behavior_target_y_grid "
                            f"(source={cfg.get('behavior_target_y_grid_source')})")
    except ActionBoundError as exc:
        print(f"FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2

    registry = load_registry(args.registry)
    rows = build_schedule(
        registry.masses_g, registry.baseline_kg, target_grid=grid,
        sequence_start_y=float(cfg["sequence_start_y"]),
        delta_y_limit=float(cfg["delta_y_limit"]),
        cumulative_y_limit=float(cfg["cumulative_y_limit"]),
        panel_repeats=repeats, seed=int(cfg["schedule_seed"]),
        training_ids=registry.training_ids)
    verify_schedule(rows, panel_repeats=repeats,
                    sequence_start_y=float(cfg["sequence_start_y"]),
                    delta_y_limit=float(cfg["delta_y_limit"]),
                    cumulative_y_limit=float(cfg["cumulative_y_limit"]),
                    training_ids=registry.training_ids)
    digest = schedule_sha256(rows)
    slots = valid_transition_slots(rows)
    counts = position_counts(rows)
    summary = {
        "sequences": PANEL_SIZE * repeats,
        "steps_per_sequence": STEPS_PER_SEQUENCE,
        "valid_transition_slots": slots,
        "schedule_sha256": digest,
        "position_balance": sorted({v for v in counts.values()}),
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f"sequence_v2_panel{repeats}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.as_row()[k] for k in FIELDS})
    manifest = {
        "schema": "payload_rl.melon_sequence_schedule_manifest.v2",
        "config": os.path.realpath(args.config),
        "config_sha256": sha256_file(args.config),
        "registry": os.path.realpath(args.registry),
        "registry_sha256": sha256_file(args.registry),
        "schedule_csv": os.path.realpath(csv_path),
        "schedule_csv_sha256": sha256_file(csv_path),
        "schedule_sha256": digest,
        "schedule_seed": int(cfg["schedule_seed"]),
        "panel_repeats": repeats,
        "primary_objective": cfg["primary_objective"],
        "reference_objective": cfg["reference_objective"],
        "gamma_mdp": float(cfg["gamma_mdp"]),
        "gamma_bandit": float(cfg["gamma_bandit"]),
        "delta_y_limit": float(cfg["delta_y_limit"]),
        "cumulative_y_limit": float(cfg["cumulative_y_limit"]),
        "sequence_start_y": float(cfg["sequence_start_y"]),
        "behavior_target_y_grid": list(grid),
        "behavior_target_y_grid_source": cfg.get("behavior_target_y_grid_source"),
        "training_ids": list(registry.training_ids),
        "validation_only_id": "8",
        **summary,
    }
    manifest_path = os.path.join(args.out_dir, f"manifest_panel{repeats}.json")
    with open(manifest_path, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(csv_path)
    print(manifest_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
