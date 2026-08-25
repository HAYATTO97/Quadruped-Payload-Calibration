#!/usr/bin/env bash
# LiDAR 드라이버를 소유·감시하는 워치독. `lidar_up.sh` 대신 이걸 띄운다.
#
# 왜 — 2026-08-14 실기에서 드라이버가 기동 5분 만에 조용히 발행을 멈췄다(프로세스는
# 생존, ping 정상). 54회 세션은 1.5~2.5시간이라 그 사이 몇 번이고 멎을 수 있다.
# 워치독이 클라우드 무수신을 감지해 드라이버만 되살리고, 재기동 시각을 CSV 로 남긴다.
# 주행 중 동결 자체는 LidarWallGuard 가 `lidar_frozen` 으로 이미 중단시킨다 —
# 이건 "다음 trial 을 위해 살려 두는" 별개의 방어선이다.
#
# 사용:
#   bash scripts/lidar_watchdog.sh                 # 기본값 (무수신 3s → 재기동)
#   bash scripts/lidar_watchdog.sh --stall-sec 5   # 임계 조정
#
# Ctrl-C 하면 드라이버도 같이 내려간다. `lidar_up.sh` 를 따로 띄우지 말 것 —
# 워치독이 시작할 때 기존 드라이버를 정리한다.
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

set +u
source /opt/ros/humble/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.cyclonedds.xml"

exec python3 "$PROJ_DIR/tools/lidar_watchdog.py" "$@"
