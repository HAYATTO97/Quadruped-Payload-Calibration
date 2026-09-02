#!/usr/bin/env bash
# 무보정 대비 개선 물리시험(A0 4팔, protocol expc_a0_v1) 런처 — 공통 런처를 프로토콜 pin 으로 부른다.
# 사전등록 v2: results/payload_rl/docs/exploratory_a0_physical_prereg_20260902_v2.md
#   bash scripts/s2_exploratory_a0.sh --check <세션명>
#   bash scripts/s2_exploratory_a0.sh <세션명>
set -euo pipefail
EXPC_PROTOCOL=expc_a0_v1 exec bash "$(cd "$(dirname "$0")" && pwd)/s2_exploratory_c.sh" "$@"
