#!/usr/bin/env bash
# Foxglove bridge 를 payload_rl 환경(도메인 123, CycloneDDS)에서 띄운다.
# 원격 PC 의 Foxglove 에서 ws://<이 PC의 IP>:8765 로 접속하면 토픽·TF 가 그대로 보인다.
#
# 사용:
#   bash scripts/foxglove_up.sh          # 기본 포트 8765
#   bash scripts/foxglove_up.sh 9000     # 포트 지정
set -euo pipefail

PORT="${1:-8765}"

# ROS setup 스크립트는 미설정 변수를 참조하므로 -u 를 잠시 끈다.
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.cyclonedds.xml"

echo "[foxglove_up] port=$PORT  domain=$ROS_DOMAIN_ID"
echo "[foxglove_up] 접속 주소 후보:"
ip -4 -br addr show | awk '{for(i=3;i<=NF;i++) printf "    ws://%s:'"$PORT"'  (%s)\n", substr($i,1,index($i,"/")-1), $1}'
echo "[foxglove_up] 레이아웃: payload_rl/config/foxglove_layout.json (Foxglove 에서 import)"

exec ros2 run foxglove_bridge foxglove_bridge \
  --ros-args \
  -p port:="$PORT" \
  -p address:=0.0.0.0 \
  -p send_buffer_limit:=100000000 \
  -p use_compression:=true
