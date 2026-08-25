#!/usr/bin/env bash
# 저장된 검증 rosbag을 Foxglove로 재생한다. 로봇/실시간 센서 노드는 먼저 종료할 것.
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "사용: FOXGLOVE_PORT=8765 $0 <rosbag_directory> [more_bag_directories...]" >&2; exit 2
fi
PORT="${FOXGLOVE_PORT:-8765}"
for BAG in "$@"; do
  [ -d "$BAG" ] && [ -f "$BAG/metadata.yaml" ] || {
    echo "유효한 rosbag 디렉터리가 아님: $BAG" >&2; exit 1; }
done
set +u
source /opt/ros/humble/setup.bash
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID="${REPLAY_ROS_DOMAIN_ID:-124}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
echo "[재생 전용] ROS_DOMAIN_ID=$ROS_DOMAIN_ID (실기 기본 123과 분리)"
echo "Foxglove 연결: ws://$(hostname -I | awk '{print $1}'):$PORT"
ros2 run foxglove_bridge foxglove_bridge --ros-args \
  -p port:="$PORT" -p address:=0.0.0.0 -p use_compression:=true \
  -p use_sim_time:=true &
BRIDGE_PID=$!
trap 'kill "$BRIDGE_PID" 2>/dev/null || true; wait "$BRIDGE_PID" 2>/dev/null || true' EXIT INT TERM
sleep 2
kill -0 "$BRIDGE_PID" 2>/dev/null || { echo "foxglove_bridge 기동 실패" >&2; exit 1; }
for BAG in "$@"; do
  echo "재생: $BAG"
  ros2 bag play "$BAG" --clock
done
