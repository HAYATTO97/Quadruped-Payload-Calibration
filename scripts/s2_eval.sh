#!/bin/bash
# 학습 결과 실기 검증 (3-way, 고정 적재)
# 사용: bash s2_eval.sh A|B|C
#   A = no-op 무보정 (0, 0, 8.0)        — 바닥 baseline
#   B = GP θ̂      (0, -0.03, 9.0)      — BO/GP 추정값
#   C = SAC clean82 actor (deterministic) — 오프라인 best ckpt
# 각 10 trial. eval_mode 라 buffer/checkpoint/학습 전부 차단 (수집 buffer 무오염).
source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
export PYTHONFAULTHANDLER=1

BASE="ros2 run payload_rl sac_calibrator --ros-args \
  --params-file $(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true -p auto_continue:=false \
  -p eval_mode:=true -p resume:=true -p ss_n_trials:=10 -p rich_display:=false"

CKPT=~/chamdog_ws/results/payload_rl_stationary/offline_ckpts/clean82_20260612_163535_best.pt

case "$1" in
  A) echo "[eval A] no-op (0, 0, 8.0)"
     exec $BASE -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
       -p ss_delta_xy_range:=0.001 -p ss_delta_mass_range:=0.001 ;;
  B) echo "[eval B] GP theta-hat (0, -0.03, 9.0)"
     exec $BASE -p init_offset_x:=0.0 -p init_offset_y:=-0.03 -p payload_mass:=9.0 \
       -p ss_delta_xy_range:=0.001 -p ss_delta_mass_range:=0.001 ;;
  C) echo "[eval C] SAC clean82 deterministic (init 0/0/8.0, delta 기본범위)"
     exec $BASE -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
       -p eval_ckpt_path:=$CKPT ;;
  *) echo "사용법: bash s2_eval.sh A|B|C"; exit 1 ;;
esac
