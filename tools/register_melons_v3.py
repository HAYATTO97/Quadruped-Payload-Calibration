#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 registry 도구 — 템플릿 생성 · 검증 · 2층 5/3 split manifest 작성.

  template : 빈 registry JSON 을 만든다 (질량은 사람이 채운다 — 코드가 만들지 않는다)
  validate : registry 를 파싱해 채택 round·중앙값·hash 를 출력한다 (쓰지 않는다)
  split    : split manifest JSON 을 쓴다 (기존 파일은 덮어쓰지 않는다)

실험 원본 트리(`~/chamdog_ws/results/...`) 안에는 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_registry_v3 as R  # noqa: E402


def _refuse_overwrite(path: str) -> None:
    if os.path.exists(path):
        sys.exit(f"ERROR: {path} 가 이미 있다 — 덮어쓰지 않는다")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template"); t.add_argument("--out", required=True)
    v = sub.add_parser("validate"); v.add_argument("--registry", required=True)
    s = sub.add_parser("split"); s.add_argument("--registry", required=True); s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=R.SPLIT_SEED_DEFAULT)
    args = ap.parse_args()

    if args.cmd == "template":
        _refuse_overwrite(args.out)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(R.registry_template(), fh, ensure_ascii=False, indent=2)
        print(f"템플릿 작성: {args.out} (질량 비어 있음 — 채우기 전에는 validate 가 거부한다)")
        return 0

    reg = R.load_registry_v3(args.registry)
    print(f"registry OK: {len(reg.melons)}개  sha256={reg.source_sha256[:16]}…  scale={reg.scale.scale_id} "
          f"res={reg.scale.resolution_g} g")
    for mid in R.MELON_IDS:
        m = reg.melons[mid]
        print(f"  {mid}: {m.mass_g:8.2f} g  (adopted round {m.adopted_round}, rounds {len(m.rounds)})")
    if args.cmd == "validate":
        return 0
    _refuse_overwrite(args.out)
    split = R.split_stratified(reg, args.seed)
    manifest = split.manifest()
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"DEV  ={list(split.dev_ids)}\nTEST1={list(split.test1_ids)}\nTEST2={list(split.test2_ids)}\nstrata={[list(s) for s in split.strata]}\n"
          f"split_sha256={manifest['split_sha256']}\n→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
