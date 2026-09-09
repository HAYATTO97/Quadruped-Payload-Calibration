#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 production 학습 CLI — frozen DEV buffer → LOSO 진단 보고 + 최종 5-seed median ensemble.

  python tools/train_melon_v3.py --buffer DEV_buffer.npz --config melon_sequence_v3.yaml --out-dir OUT [--quick]

buffer 는 v3 collector 산출(metadata.schema_v3)이어야 하고 role 은 DEV 만 허용한다. config 의 delta_y_limit 등
물리값이 비어 있으면 학습을 시작하지 않는다(READY 게이트). 기존 산출 디렉터리는 덮어쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C            # noqa: E402
from payload_rl import melon_features_v3 as F          # noqa: E402
from payload_rl import melon_train_v3 as T             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buffer", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--schedule-sha256", default="")
    ap.add_argument("--quick", action="store_true", help="테스트용 짧은 학습")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if os.path.exists(args.out_dir) and os.listdir(args.out_dir):
        sys.exit(f"ERROR: {args.out_dir} 가 비어 있지 않다 — 덮어쓰지 않는다")
    cfg = C.load_config_v3(args.config)
    cfg.require_ready("학습")
    delta = float(cfg.physical("delta_y_limit"))
    buffer, meta, data = T.load_v3_buffer(args.buffer)
    g2 = str(cfg.design.get("g2_report_path") or "")
    spec = F.spec_from_g2_v3(g2) if g2 else F.fallback_spec()
    try:
        binding = T.assert_buffer_bound_to_config(meta, config_sha256=cfg.sha256, spec=spec)     # buffer ↔ config/feature 결합 (Codex R4)
    except T.TrainingContractErrorV3 as exc:
        sys.exit(f"ERROR: {exc}")
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    report = T.full_report(data, buffer, meta, spec=spec, design=cfg.design, delta_y_limit=delta,
                           dataset_sha256=T.sha256_file(args.buffer),
                           schedule_sha256=args.schedule_sha256 or str(meta.get("schedule_sha256", "")),
                           out_dir=args.out_dir, device=args.device, quick=args.quick)
    report.update({"config_sha256": cfg.sha256, "buffer_path": os.path.abspath(args.buffer), "buffer_binding": binding,
                   "elapsed_s": time.time() - t0, "fallback_features_used": spec.fallback_used})
    with open(os.path.join(args.out_dir, "train_report_v3.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, default=float)
    p = report["objectives"][T.OBJ_PRIMARY]
    print(f"[primary] LOSO folds={p['n_folds']} seeds={p['n_seeds']} r2={p['mean_r2']:.3f} gap→behavior={p['mean_abs_gap_to_behavior']:.4f}"
          f"  sd(seed means)={p['sd_of_seed_means']:.4f}")
    print(f"[bc] pulls_toward_behavior={report['bc_directionality']['pulls_toward_behavior']}")
    print(f"[gp] {report['gp_response_baseline']}")
    print(f"[C] ensemble members={report['final_adaptive_c']['n_members']} fallback_features={spec.fallback_used}")
    print(f"→ {args.out_dir}/train_report_v3.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
