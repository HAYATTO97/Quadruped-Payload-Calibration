#!/usr/bin/env bash
# Unitree L2 LiDAR 드라이버를 payload_rl 환경(도메인 123, CycloneDDS)에서 실행.
# 토픽 /unilidar/cloud, /unilidar/imu 가 도메인 123 에 올라가 payload_rl 노드가 구독 가능.
#
# 사용법:
#   bash scripts/lidar_up.sh          # 노드만 (headless)
#   bash scripts/lidar_up.sh --rviz   # rviz2 도 함께
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVER_WS="$HOME/unilidar_sdk2/unitree_lidar_ros2"
PARAMS="$PROJ_DIR/config/unilidar_l2.yaml"

# --- ROS / DDS 환경 (payload_rl 과 동일해야 토픽 공유됨) ---
# ROS setup.bash 는 미설정 변수(AMENT_TRACE_SETUP_FILES 등)를 참조하므로 -u 를 잠시 끈다.
set +u
source /opt/ros/humble/setup.bash
source "$DRIVER_WS/install/setup.bash"
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.cyclonedds.xml"

# --- 사전 점검: host IP(192.168.1.2) 존재 + 라이다 도달 여부 ---
if ! ip -br addr show eno1 | grep -q "192.168.1.2/"; then
  echo "[경고] eno1 에 192.168.1.2 가 없습니다. 먼저 실행:"
  echo "       sudo nmcli connection modify ghost +ipv4.addresses 192.168.1.2/24 && sudo nmcli connection up ghost"
fi
if ! ping -c1 -W1 192.168.1.62 >/dev/null 2>&1; then
  echo "[경고] 라이다(192.168.1.62)가 ping 에 응답하지 않습니다. 전원/랜선/허브를 확인하세요."
  echo "       (드라이버는 계속 실행되며, 라이다 복귀 시 자동으로 데이터가 들어옵니다.)"
fi

echo "[lidar_up] params=$PARAMS  domain=$ROS_DOMAIN_ID  rmw=$RMW_IMPLEMENTATION"

if [[ "${1:-}" == "--rviz" ]]; then
  ( sleep 2 && rviz2 -d "$DRIVER_WS/install/unitree_lidar_ros2/share/unitree_lidar_ros2/view.rviz" >/dev/null 2>&1 & )
fi

exec ros2 run unitree_lidar_ros2 unitree_lidar_ros2_node --ros-args --params-file "$PARAMS"
