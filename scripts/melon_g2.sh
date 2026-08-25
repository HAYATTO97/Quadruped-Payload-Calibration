#!/usr/bin/env bash
# 정지 센서 수집만 수행한다. 보행/offset 명령을 발행하지 않는다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/results/payload_rl/melon_g2/$STAMP"
mkdir -p "$OUT"
set +u
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
python "$ROOT/tools/g2_capture.py" --output "$OUT/windows.json" --seconds 20
source /home/cv_test/yolo_env/bin/activate
PYTHONPATH="$ROOT/payload_rl" python "$ROOT/tools/g2_analyze.py" \
  --windows "$OUT/windows.json" --output "$OUT/g2_report.json"
echo "G2 report: $OUT/g2_report.json"
