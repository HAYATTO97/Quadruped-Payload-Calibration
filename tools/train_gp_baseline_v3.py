#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 G 팔 학습 CLI — DEV buffer(npz) → GP signed-bias 응답모형 manifest(JSON, numpy 전용 재구성).

  python tools/train_gp_baseline_v3.py --buffer RUN/dev_collect/dev_buffer_v3.npz --config C.yaml --out RUN/train/gp_response_manifest.json

- buffer 는 v3 collector 산출·DEV 전용(load_v3_buffer 가 거부). 입력 FeatureSpec 은 config(g2_report_path 또는 fallback) 로 C 와 동일.
- 하이퍼파라미터는 DEV 주변 우도로만. 평가 결과로 재학습하지 않는다. 기존 파일은 덮어쓰지 않는다. yolo_env/torch_env 어디서나 실행 가능(scipy·numpy).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# GP 문제는 72행 규모라 BLAS 다중 스레드가 이득이 없고, 병렬 pytest/다른 학습과 겹치면 코어 과점(9코어 900%)으로 수십 분 정체를 만든다(2026-09-09 관찰).
# numpy import 전에 1 스레드로 고정(사용자가 명시하면 존중).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C                                   # noqa: E402
from payload_rl.melon_features_v3 import fallback_spec, spec_from_g2_v3       # noqa: E402
from payload_rl.melon_gp_baseline_v3 import fit_gp_response                   # noqa: E402
from payload_rl.melon_train_v3 import (TrainingContractErrorV3, assert_buffer_bound_to_config,   # noqa: E402
                                       load_v3_buffer, sha256_file)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--buffer", required=True); ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--restarts", type=int, default=4)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"ERROR: {args.out} 가 이미 있다 — 덮어쓰지 않는다")
    cfg = C.load_config_v3(args.config)
    g2 = str(cfg.design.get("g2_report_path") or "").strip()
    spec = spec_from_g2_v3(g2) if g2 else fallback_spec()
    buffer, meta, _ = load_v3_buffer(args.buffer)
    if "G" not in [str(a) for a in cfg.design.get("arms", [])]:
        sys.exit("ERROR: config design.arms 에 G 가 없다 — G 팔을 쓰지 않는 설계에서는 학습하지 않는다")
    try:
        assert_buffer_bound_to_config(meta, config_sha256=cfg.sha256, spec=spec)       # buffer ↔ config/feature 결합 (Codex R4)
    except TrainingContractErrorV3 as exc:
        sys.exit(f"ERROR: {exc}")
    model = fit_gp_response(buffer.arrays(), spec=spec, seed=args.seed, n_restarts=args.restarts)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    body = model.save(args.out, dataset_sha256=sha256_file(args.buffer), schedule_sha256=str(meta.get("schedule_sha256", "")))
    print(json.dumps({"out": args.out, "model_sha256": body["model_sha256"], "n_train": model.n, "input_dim": model.input_dim,
                      "features": spec.names, "length_scales_standardized": body["length_scales_standardized"],
                      "neg_log_marginal_likelihood": body["fit"]["neg_log_marginal_likelihood"], "dataset_sha256": body["dataset_sha256"],
                      "hyperparameter_bound_hits": body["fit"]["hyperparameter_bound_hits"], "dev_loso": body["fit"]["dev_loso"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
