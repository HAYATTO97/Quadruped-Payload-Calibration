#!/bin/bash
# 터미널 1: ZED 카메라 (payload_rl override 적용)
source ~/chamdog_ws/install/setup.bash
exec ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed2i \
  ros_params_override_path:=$(ros2 pkg prefix payload_rl)/share/payload_rl/config/zed_override.yaml
