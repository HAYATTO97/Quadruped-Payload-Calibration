#!/bin/bash
# 터미널 3: 마커 모니터 (배치 확인: 검출● / d≈4m / |y|<0.3 / |yaw|<3°)
source ~/chamdog_ws/install/setup.bash
exec ros2 run payload_rl marker_monitor --ros-args -p state_topic:=/payload_rl/marker_state
