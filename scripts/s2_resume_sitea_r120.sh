#!/bin/bash
# R120 동일 세션 재개 전용 진입점.
# 실제 계약·runtime parity·artifact 정합성 검사는 fresh launcher와 한 구현을 공유한다.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "$SCRIPT_DIR/s2_collect_sitea_r120.sh" --resume "$@"
