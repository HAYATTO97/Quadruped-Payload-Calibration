#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 commissioning manifest 기록 도구 — 단계 적재 시운전에서 **운영자가 관측한 값을 기록**한다(ROS 없음, 판정 규칙 없음).

  python tools/melon_commissioning_v3.py record --registry R.json --split S.json --out C.json \\
         --stage "n_melons=0,total_added_g=0,y=-0.0283,max_roll_deg=0.9,max_pitch_deg=2.1,note=..." [--stage ...] \\
         --operator NAME --verdict pass|fail --config-sha256 SHA

이 도구는 안전 상한·범위를 **결정하지 않는다**. 관측을 구조화해 sha256 을 가진 산출물로 만들 뿐이며, 그 값을 config 에 넣는 것은
사용자 승인(결정 기록) 이다. 기존 파일은 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_registry_v3 as R          # noqa: E402

SCHEMA = "payload_rl.melon_commissioning_manifest.v3"
REQUIRED_STAGE_KEYS = ("n_melons", "total_added_g", "y", "max_roll_deg", "max_pitch_deg")


def parse_stage(text: str) -> dict:
    out = {}
    for part in text.split(","):
        if not part.strip():
            continue
        if "=" not in part:
            raise SystemExit(f"stage 항목 형식 오류: {part!r} (key=value)")
        k, v = part.split("=", 1)
        k = k.strip(); v = v.strip()
        if k == "note":
            out[k] = v
        else:
            try:
                out[k] = float(v)
            except ValueError:
                raise SystemExit(f"stage {k} 값이 숫자가 아니다: {v!r}")
    missing = [k for k in REQUIRED_STAGE_KEYS if k not in out]
    if missing:
        raise SystemExit(f"stage 에 필수 항목 누락: {missing}")
    if int(out["n_melons"]) != out["n_melons"] or out["n_melons"] < 0:
        raise SystemExit("n_melons 는 0 이상 정수")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--registry", required=True); r.add_argument("--split", required=True); r.add_argument("--out", required=True)
    r.add_argument("--stage", action="append", required=True); r.add_argument("--operator", required=True)
    r.add_argument("--verdict", required=True, choices=("pass", "fail"))
    r.add_argument("--config-sha256", default="", help="(구) 선언 문자열. runner 결합 검증은 --config 의 core sha 만 통과한다")
    r.add_argument("--config", default="", help="config yaml — physical.commissioning_manifest 를 제외한 core sha256 을 계산해 결합한다(권장)")
    r.add_argument("--note", default="")
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"ERROR: {args.out} 가 이미 있다 — 덮어쓰지 않는다")
    if bool(args.config) == bool(args.config_sha256):
        sys.exit("ERROR: --config 또는 --config-sha256 중 하나만")
    if args.config:
        from payload_rl import melon_config_v3 as C
        cfg_sha, binding = C.load_config_v3(args.config).core_sha256(), "core_sha256 (physical.commissioning_manifest excluded)"
    else:
        cfg_sha, binding = args.config_sha256, "declared string (runner 결합 검증 불통과 — 기록용)"
    reg = R.load_registry_v3(args.registry)
    with open(args.split, encoding="utf-8") as fh:
        split = R.verify_split_manifest(json.load(fh), reg)
    stages = [parse_stage(s) for s in args.stage]
    if [s["n_melons"] for s in stages] != sorted(s["n_melons"] for s in stages):
        sys.exit("ERROR: stage 는 n_melons 오름차순이어야 한다(단계 적재)")
    if stages[0]["n_melons"] != 0:
        sys.exit("ERROR: 첫 stage 는 n_melons=0(빈 바구니) 이어야 한다")
    body = {"schema": SCHEMA, "recorded_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "operator": args.operator,
            "registry_sha256": split.registry_sha256, "split_sha256": split.manifest()["split_sha256"], "config_sha256": cfg_sha, "config_binding": binding,
            "stages": stages, "verdict": args.verdict, "note": args.note,
            "disclaimer": "운영자 관측 기록이다. 안전 상한·범위 결정이 아니며 config 기입은 별도 사용자 승인(결정 기록) 을 요구한다"}
    body["manifest_sha256"] = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(body, fh, ensure_ascii=False, indent=2)
    file_sha = R.sha256_file(args.out)
    print(f"commissioning manifest → {args.out}\nfile sha256={file_sha}\nstages={len(stages)} verdict={args.verdict}")
    print("config 기입: physical.commissioning_manifest.path/sha256 에 위 경로·file sha256 (사용자 승인 후)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
