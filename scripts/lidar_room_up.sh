#!/usr/bin/env bash
# 라이다 방 좌표 노드를 payload_rl 환경(도메인 123, CycloneDDS)에서 실행.
# 선행: bash scripts/lidar_up.sh (드라이버). Foxglove 로 보려면 scripts/foxglove_up.sh.
#
# 사용:
#   bash scripts/lidar_room_up.sh --fit 340,225            # 섹터 지정
#   bash scripts/lidar_room_up.sh --fit 340,225 --pick far # 가장 바깥 벽 기준
#   bash scripts/lidar_room_up.sh --fit 340,225 --tag 3way # 세션 이름 붙이기
# 기준 재설정:
#   ros2 service call /lidar_room/set_reference std_srvs/srv/Trigger
#
# 기록: 켜면 항상 CSV 를 쓴다. 이름이 내용을 말한다 —
#   --tag 있음: lidar_room_<ts>_<tag>.csv
#   --tag 없음: lidar_room_<ts>_idle.csv → 실제 trial 이 붙으면 _idle 이 빠진다
# **FSM 없이 손으로 도는 세션(줄자 비교 등)은 --tag 를 반드시 줄 것** — 안 주면
# trial 이 안 붙어 _idle 로 남는다.
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ROS setup.bash 는 미설정 변수를 참조하므로 -u 를 잠시 끈다.
set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.cyclonedds.xml"

echo "[lidar_room_up] domain=$ROS_DOMAIN_ID  args: $*"
echo "[lidar_room_up] Foxglove: 3D 패널 Display frame 을 'room' 으로 — 벽이 고정되고 로봇이 움직인다"

exec python3 "$PROJ_DIR/tools/lidar_room_node.py" "$@"
