#!/usr/bin/env bash
# 터미널 3: 마커 모니터 (배치 확인: 검출● / d≈4m / |y|<0.3 / |yaw|<3°)
set -euo pipefail
set +u
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
exec ros2 run payload_rl marker_monitor --ros-args -p state_topic:=/payload_rl/marker_state
