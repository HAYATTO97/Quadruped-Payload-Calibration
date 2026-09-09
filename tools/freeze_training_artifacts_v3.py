#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 frozen training manifest — C(ensemble)/G(GP) 산출물을 **이 실험**의 DEV buffer·DEV schedule·split/registry/config/feature 에 묶는다.
Codex 2026-09-09 R3: 산출물 manifest 의 자기 선언 hash 만 믿지 않고, 파일 hash 를 다시 계산해 대조한 뒤 동결한다.
MIXED/UNSEEN 평가(run_melon_v3.py --training-manifest) 는 이 파일 없이는 시작하지 않는다.

  python tools/freeze_training_artifacts_v3.py --config C.yaml --registry R.json --split S.json \\
        --dev-buffer RUN/dev_collect/dev_buffer_v3.npz --dev-schedule RUN/dev.csv [--dev-schedule-manifest RUN/dev_manifest.json] \\
        [--ensemble-manifest RUN/train/c_median_ensemble_manifest.json] [--gp-manifest RUN/train/gp_response_manifest.json] \\
        --out RUN/train/frozen_training_manifest_v3.json

- arms 는 config design.arms 를 따른다(C 가 있으면 ensemble, G 가 있으면 gp 필수).
- 기존 파일은 덮어쓰지 않는다. 평가 결과를 보고 다시 만들지 않는다(frozen).
exit: 0 완료, 3 대조 실패/입력 오류.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C                # noqa: E402
from payload_rl import melon_runner_v3 as RN               # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--registry", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--dev-buffer", required=True); ap.add_argument("--dev-schedule", required=True)
    ap.add_argument("--dev-schedule-manifest", default="", help="기본: <dev-schedule 에서 .csv 를 뗀 것>_manifest.json — verify_inputs(DEV) 를 통과해야 동결한다")
    ap.add_argument("--ensemble-manifest", default=""); ap.add_argument("--gp-manifest", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        print(f"ERROR: {args.out} 가 이미 있다 — 덮어쓰지 않는다(frozen)", file=sys.stderr); return 3
    try:
        cfg = C.load_config_v3(args.config)
        man = args.dev_schedule_manifest or (args.dev_schedule[:-4] if args.dev_schedule.endswith(".csv") else args.dev_schedule) + "_manifest.json"
        doc = RN.freeze_training_artifacts(config=cfg, registry_path=args.registry, split_path=args.split, dev_buffer_path=args.dev_buffer,
                                           dev_schedule_path=args.dev_schedule, dev_schedule_manifest_path=man, ensemble_manifest_path=args.ensemble_manifest,
                                           gp_manifest_path=args.gp_manifest)
    except Exception as exc:                                  # noqa: BLE001
        print(f"ERROR: 동결 거부 — {exc}", file=sys.stderr); return 3
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=2, default=float)
    os.replace(tmp, args.out)
    print(json.dumps({"out": args.out, "training_manifest_sha256": doc["training_manifest_sha256"], "arms": doc["arms"],
                      "dev_buffer_sha256": doc["dev_buffer_sha256"], "dev_schedule_sha256": doc["dev_schedule_sha256"],
                      "artifacts": {k: v.get("manifest_sha256") for k, v in doc["artifacts"].items()}}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
