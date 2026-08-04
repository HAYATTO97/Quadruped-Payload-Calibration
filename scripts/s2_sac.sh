#!/bin/bash
# 터미널 2: SAC 메인 (fresh 정지 세션 시작 — 학습 데이터 수집)
#
# 사용: bash s2_sac.sh <param초> <walk초> <stop초> [추가 -p 인자...]
#   예) 이어서: bash s2_sac.sh 3.0 1.4 0.9 -p resume:=true
#       야간 검출: bash s2_sac.sh 3.0 1.4 0.9 -p detector_profile:=day
#
# 정착 시간을 인자로 강제한다 (평가 스크립트와 같은 게이트, _settle_args.sh 공유).
# 수집에서 지배적인 값은 ss_post_action_settle_sec 다 — 액션이 offset 을 바꾼 직후
# 이만큼만 기다리고 전진을 시작한다. 실제 정착보다 짧으면 과도분이 남은 상태로 걷게 되고,
# 큰 액션일수록 과도분이 크므로 보상이 상태 의존적으로 치우친다. 그러면 정책이
# "큰 보정은 나쁘다" 를 학습한다 — 계통 편향이라 표본을 늘려도 안 지워진다.
# (config 기본값은 post_action 0.8 / walk 1.0 / post_forward 0.5 로 전부 미실측이고,
#  pre_standstill 은 기본 0.0 이다. 예전에는 이 스크립트가 넷 다 안 넘겨서 그 값들이 그대로 쓰였다.)
set -euo pipefail

SETTLE_USAGE_NAME="s2_sac.sh"
source "$(dirname "$0")/_settle_args.sh" "$@"

source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
export PYTHONFAULTHANDLER=1   # glibc 크래시 재발 시 Python 스택 확보 (1차 trial 43 SIGABRT 대비)

# ss_checkpoint_every_trials=1 — 기본 5 면 AprilTag 크래시(간헐, 근본 수정 없음) 때 최대
# 4 trial(≈15분)이 버퍼에서 사라진다. 표본 하나가 4분이니 매 trial 저장이 남는 장사다.
echo "[sac 수집] 정착 대기: param ${SETTLE_PARAM}s / walk ${SETTLE_WALK}s / stop ${SETTLE_STOP}s"
exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file $(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true -p auto_continue:=false \
  -p resume:=false -p rich_display:=false \
  -p ss_pre_standstill_settle_sec:="$SETTLE_PARAM" \
  -p ss_post_action_settle_sec:="$SETTLE_PARAM" \
  -p ss_walk_settle_sec:="$SETTLE_WALK" \
  -p ss_post_forward_settle_sec:="$SETTLE_STOP" \
  -p ss_checkpoint_every_trials:=1 \
  "${SETTLE_REST[@]}"
