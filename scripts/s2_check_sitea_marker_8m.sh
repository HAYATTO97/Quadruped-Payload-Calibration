#!/usr/bin/env bash
# Observation-only Site-A 8 m Marker reference repeatability check.
# This script never publishes robot motion, mode, action, or payload parameters.
set -euo pipefail

ROOT="/home/cv_test/payload_rl_project"
WS="/home/cv_test/chamdog_ws"
PY="/home/cv_test/torch_env/bin/python3"
TOPIC="/zed/zed_node/rgb/image_rect_color"
OUT="$ROOT/results/payload_rl/marker_reference"

set +u
source "$WS/install/setup.bash"
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
export ROS_LOG_DIR="/tmp/payload_ros_log"
mkdir -p "$ROS_LOG_DIR" "$OUT"

if [[ "${1:-}" == "--check" ]]; then
  "$PY" -c 'import cv2, numpy, pupil_apriltags, rclpy; print("PASS imports")'
  "$PY" -m py_compile \
    "$ROOT/payload_rl/payload_rl/marker_reference_quality.py" \
    "$ROOT/tools/check_sitea_marker_reference.py"
  echo "PASS observation-only checker"
  echo "  topic: $TOPIC"
  echo "  output: $OUT"
  echo "  motion publishers: none"
  exit 0
fi

ZED_PID=""
cleanup() {
  if [[ -n "$ZED_PID" ]] && kill -0 "$ZED_PID" 2>/dev/null; then
    kill -INT "$ZED_PID" 2>/dev/null || true
    wait "$ZED_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if timeout 5 ros2 topic list --no-daemon 2>/dev/null | grep -qx "$TOPIC"; then
  echo "ZED raw topic already present; reusing existing camera process."
else
  stamp="$(date +%Y%m%d_%H%M%S)"
  zed_log="$OUT/zed_sitea_8m_${stamp}.log"
  echo "Starting ZED observation process -> $zed_log"
  bash "$ROOT/scripts/s2_zed.sh" >"$zed_log" 2>&1 &
  ZED_PID=$!
  ready=0
  for _ in $(seq 1 45); do
    if timeout 3 ros2 topic list --no-daemon 2>/dev/null | grep -qx "$TOPIC"; then
      ready=1
      break
    fi
    if ! kill -0 "$ZED_PID" 2>/dev/null; then
      echo "ZED process exited before topic became ready. See $zed_log" >&2
      exit 1
    fi
    sleep 1
  done
  if [[ "$ready" != "1" ]]; then
    echo "ZED topic did not appear within 45s. See $zed_log" >&2
    exit 1
  fi
fi

echo
echo "OBSERVATION ONLY — no robot motion commands will be published."
echo "사용자가 로봇을 Site-A 마커 정면 약 8 m에 정지시키고 물리 E-stop을 확보하세요."
read -r -p "로봇이 완전히 정지했고 마커가 보이면 Enter (취소: Ctrl+C): "

"$PY" "$ROOT/tools/check_sitea_marker_reference.py" \
  --topic "$TOPIC" \
  --target-distance-m 8.0 \
  --window-size 5 \
  --projection-distances-m 0,2,4,6.5 \
  --endpoint-distance-m 6.5 \
  --duration-sec 30 \
  --output-dir "$OUT" \
  "$@"
