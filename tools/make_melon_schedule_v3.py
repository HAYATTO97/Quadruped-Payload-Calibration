#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 schedule 도구 — READY 점검 · DEV / MIXED / UNSEEN schedule 생성(CSV + manifest). amendment 2026-09-08.

  check  : config READY 보고 + registry/split 정합. **아무것도 쓰지 않는다.** READY=NO 면 exit 2.
           ※ check 는 배정 함수를 호출하지 않는다 — D10/DEV target 균형 amendment 의 유효 조건은 `dev` 가 실제로 schedule 을 생성하는 것이다.
  dev    : 8 sequence × 9 step (panel_repeats 1|2), Williams N=8, target 균형(도달 가능 level 내)·coverage 검증
  mixed  : DEV8 + TEST1 4 = 12개 13 step, 4 order 직접 생성({dev_first,test_first}×{BC,CB}), step 단위 mass 라벨
  unseen : TEST1 + TEST2 = 8개 9 step, Williams N=8 부분행 4, BC/CB 2:2

물리값이 비어 있으면 dev/mixed/unseen 은 시작하지 않는다(fail-closed). 기존 파일은 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C      # noqa: E402
from payload_rl import melon_registry_v3 as R    # noqa: E402
from payload_rl import melon_sequence_v3 as S    # noqa: E402
from payload_rl.melon_ros_adapter_v3 import describe_check  # noqa: E402


def load_context(cfg_path: str, registry_path: str, split_path: str):
    cfg = C.load_config_v3(cfg_path)
    reg = R.load_registry_v3(registry_path)
    with open(split_path, encoding="utf-8") as fh:
        split = R.verify_split_manifest(json.load(fh), reg)
    return cfg, reg, split


def schedule_config(cfg: C.ConfigV3) -> S.ScheduleConfig:
    cfg.require_ready("schedule 생성")
    p = cfg.raw["physical"]
    bounds = S.ResidualBoundsV3(float(p["delta_y_limit"]), float(p["absolute_y_min"]), float(p["absolute_y_max"]))
    of = C.optional_physical_float
    return S.ScheduleConfig(anchor_y=float(p["fixed_b_anchor_y"]), behavior_grid=tuple(float(v) for v in p["behavior_target_y_grid"]),
                            bounds=bounds, base_true_mass_kg=of(p, "logging_base_true_mass_kg"),
                            max_melon_count=int(p["max_melon_count"]), max_added_mass_kg=of(p, "max_added_mass_kg"),
                            max_total_logged_mass_kg=of(p, "max_total_logged_mass_kg"), arms=tuple(str(a) for a in cfg.design["arms"]),
                            mass_caps_enforced=cfg.mass_caps_enforced())


def cmd_check(args) -> int:
    cfg = C.load_config_v3(args.config)
    rep = cfg.ready_report()
    print("\n".join(rep.lines()))
    print("adapter:", json.dumps(describe_check(), ensure_ascii=False))
    ok = rep.ready
    if args.registry and args.split:
        try:
            reg = R.load_registry_v3(args.registry)
            with open(args.split, encoding="utf-8") as fh:
                R.verify_split_manifest(json.load(fh), reg)
            print("registry/split: OK")
        except Exception as exc:                        # noqa: BLE001
            print(f"registry/split: FAIL — {exc}")
            ok = False
    if ok:
        try:
            cfg.validate_physical()
            print("physical consistency: OK")
        except C.ConfigError as exc:
            print(f"physical consistency: FAIL — {exc}")
            ok = False
    print("CHECK", "PASS" if ok else "FAIL (READY=NO — 물리값 승인 전에는 정상)")
    return 0 if ok else 2


def _write(rows, manifest, out_prefix: str) -> int:
    csv_path, man_path = out_prefix + ".csv", out_prefix + "_manifest.json"
    for p in (csv_path, man_path):
        if os.path.exists(p):
            sys.exit(f"ERROR: {p} 가 이미 있다 — 덮어쓰지 않는다")
    S.write_schedule_csv(rows, csv_path)
    with open(man_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"rows={manifest['n_rows']} sequences={manifest['n_sequences']} sha256={manifest['schedule_sha256']}")
    print(f"→ {csv_path}\n→ {man_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "payload_rl", "config", "melon_sequence_v3.yaml"))
    ap.add_argument("--registry", default="")
    ap.add_argument("--split", default="")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    d = sub.add_parser("dev"); d.add_argument("--out-prefix", required=True); d.add_argument("--panel-repeats", type=int, default=1)
    u = sub.add_parser("unseen"); u.add_argument("--out-prefix", required=True)
    x = sub.add_parser("mixed"); x.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    if args.cmd == "check":
        return cmd_check(args)
    if not args.registry or not args.split:
        sys.exit("ERROR: dev/mixed/unseen 에는 --registry 와 --split 이 필요하다")
    cfg, reg, split = load_context(args.config, args.registry, args.split)
    sc = schedule_config(cfg)
    dsg = cfg.design
    if args.cmd == "dev":
        if int(args.panel_repeats) != int(dsg["dev_panel_repeats"]):
            sys.exit(f"ERROR: --panel-repeats {args.panel_repeats} ≠ config design.dev_panel_repeats {dsg['dev_panel_repeats']} — DEV 72 pin 밖 schedule 은 만들지 않는다")
        rows = S.build_dev_schedule(reg, split, sc, order_seed=int(dsg["dev_order_seed"]),
                                    target_seed=int(dsg["dev_target_seed"]), panel_repeats=int(dsg["dev_panel_repeats"]))
        seeds = {"order_seed": dsg["dev_order_seed"], "target_seed": dsg["dev_target_seed"], "panel_repeats": int(dsg["dev_panel_repeats"])}
        role = S.ROLE_DEV
    elif args.cmd == "unseen":
        rows = S.build_unseen_schedule(reg, split, sc, row_seed=int(dsg["unseen_row_seed"]))
        seeds = {"row_seed": dsg["unseen_row_seed"]}
        role = S.ROLE_UNSEEN
    else:
        rows = S.build_mixed_schedule(reg, split, sc, perm_seed=int(dsg["mixed_perm_seed"]))
        seeds = {"perm_seed": dsg["mixed_perm_seed"]}
        role = S.ROLE_MIXED
    manifest = S.schedule_manifest(rows, split=split, cfg=sc, seeds=seeds, role=role)
    manifest["config_sha256"] = cfg.sha256
    return _write(rows, manifest, args.out_prefix)


if __name__ == "__main__":
    sys.exit(main())
