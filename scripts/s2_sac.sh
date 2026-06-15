#!/bin/bash
# 터미널 2: SAC 메인 (fresh 정지 세션 시작)
# 사용: bash s2_sac.sh [추가 -p 인자...]
#   예) 이어서: -p resume:=true  /  야간 검출: -p detector_profile:=day
source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
export PYTHONFAULTHANDLER=1   # glibc 크래시 재발 시 Python 스택 확보 (1차 trial 43 SIGABRT 대비)
exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file $(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true -p auto_continue:=false \
  -p resume:=false -p rich_display:=false "$@"
