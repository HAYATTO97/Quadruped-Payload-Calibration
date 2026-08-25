#!/usr/bin/env python3
"""Export audited melon training and held-out validation schedules."""

import argparse
import csv
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
from payload_rl.melon_protocol import (  # noqa: E402
    load_registry, training_levels, validation_schedule)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", default=os.path.join(
        ROOT, "experiments", "melon_202608", "melons.json"))
    parser.add_argument("--out-dir", default=os.path.join(
        ROOT, "experiments", "melon_202608", "generated"))
    parser.add_argument("--seed", type=int, default=20260814)
    args = parser.parse_args()
    registry = load_registry(args.registry)
    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, "training_levels.csv")
    with open(train_path, "w", newline="", encoding="utf-8") as stream:
        # lineterminator 를 명시하지 않으면 csv 가 CRLF 를 쓴다 (RFC 4180 기본값).
        # 리눅스 저장소에서는 `git diff --check` 가 꼬리 공백으로 잡는다 (2026-08-25 실측 343줄).
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["level", "melon_ids", "added_g", "true_mass_kg", "valid_trials"])
        for level in training_levels(registry):
            writer.writerow([level.level, "+".join(level.melon_ids) or "empty",
                             f"{level.added_g:.1f}",
                             f"{level.logged_true_mass_kg:.4f}", level.trials])
    validation_path = os.path.join(args.out_dir, "validation_schedule.csv")
    with open(validation_path, "w", newline="", encoding="utf-8") as stream:
        # lineterminator 를 명시하지 않으면 csv 가 CRLF 를 쓴다 (RFC 4180 기본값).
        # 리눅스 저장소에서는 `git diff --check` 가 꼬리 공백으로 잡는다 (2026-08-25 실측 343줄).
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sequence", "pass", "load_id", "block", "position",
                         "condition", "melon_ids", "added_g", "true_mass_kg"])
        for trial in validation_schedule(registry, args.seed):
            writer.writerow([trial.sequence, trial.pass_idx, trial.load_id,
                             trial.block, trial.position, trial.condition,
                             "+".join(trial.melon_ids), f"{trial.added_g:.1f}",
                             f"{trial.logged_true_mass_kg:.4f}"])
    manifest = {
        "schema": "payload_rl.melon_schedule_manifest.v1",
        "registry": os.path.realpath(args.registry), "seed": args.seed,
        "training_csv": os.path.realpath(train_path),
        "validation_csv": os.path.realpath(validation_path)}
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(train_path)
    print(validation_path)


if __name__ == "__main__":
    main()
