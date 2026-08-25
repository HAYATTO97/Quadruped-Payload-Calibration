#!/usr/bin/env bash
# 터미널 1: ZED 카메라 (payload_rl override 적용)
set -euo pipefail
set +u
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i \
  ros_params_override_path:="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/zed_override.yaml"
