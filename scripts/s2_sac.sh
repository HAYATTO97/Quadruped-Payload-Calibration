#!/bin/bash
# 터미널 2: SAC 메인 (fresh 정지 세션 시작 — 학습 데이터 수집)
#
# ⚠ 페이로드·라이다 구성 (08-10 v2): 라이다(L2)는 **장착 + 드라이버 ON(모터 회전)** 으로
#   수집한다 (`bash scripts/lidar_up.sh`) — 질량·CoG 만이 아니라 **회전 진동이 IMU(obs)에
#   들어가므로**, 이후 라이다 캠페인과 관측 분포까지 맞추기 위해서다.
#   lidar_room_node 도 같이 켜서 CSV 를 남긴다 (`lidar_room_up.sh --exclude auto --tag <세션명>`):
#   ① 이 값은 A 장소에선 **계측으로 신뢰하지 않는다** — 기둥·물체로 벽 피팅이 오염된다.
#      목적은 파이프라인 실증(1.3h 내구·CSV·조인) + 깨끗한 구간의 덤 표본. 보상은 마커.
#   ② 라이다 스택은 ROS_DOMAIN_ID=123 격리라 **fsm_label 태깅·calibrator lidar_* 컬럼이
#      안 붙는다** (실기 미확인이던 통합의 실제 구멍) → --tag 필수, 분석은 사후 시간
#      조인(tools/join_marker_lidar.py — 원래 이 방식이 권위다).
#   ③ 세션 초에 마커 Hz 확인 — 3.55Hz 에서 떨어지면 **room node 만** 죽인다 (드라이버는
#      유지 = 진동 동일성 보존). worklog 2026-08-10.
#
# 사용: bash s2_sac.sh [<param초> <walk초> <stop초>] [추가 -p 인자...]
#   예) 그냥: bash s2_sac.sh                       (config 의 정착 시간으로)
#       이어서: bash s2_sac.sh -p resume:=true
#       정착 시간만 바꿔서: bash s2_sac.sh 3.0 1.4 0.9
#       야간 검출: bash s2_sac.sh -p detector_profile:=day
#
# 정착 시간은 선택이다 (평가 스크립트와 공유, _settle_args.sh). 생략하면 params-file 값으로
# 돌고 그 값이 화면에 찍힌다. 수집에서 지배적인 값은 ss_post_action_settle_sec 다 —
# 액션이 offset 을 바꾼 직후 이만큼만 기다리고 전진을 시작한다. 실제 정착보다 짧으면
# 과도분이 남은 상태로 걷게 되고, 큰 액션일수록 과도분이 크므로 보상이 상태 의존적으로
# 치우친다. 그러면 정책이 "큰 보정은 나쁘다" 를 학습한다 — 계통 편향이라 표본을 늘려도
# 안 지워진다. config 값(post_action 0.8 / walk 1.0 / post_forward 0.5, pre_standstill 은
# 노드 기본 0.0)은 전부 measure_settle.py 실측 전 임시값이다.
set -euo pipefail

SETTLE_USAGE_NAME="s2_sac.sh"
source "$(dirname "$0")/_settle_args.sh" "$@"
source "$(dirname "$0")/_artifacts.sh"

# colcon 의 setup.bash 는 COLCON_TRACE 를 미정의 상태로 참조한다 — set -u 아래서는
# "unbound variable" 로 죽는다 (스크립트가 시작조차 못 한다). source 구간만 -u 를 끈다.
set +u
source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
set -u
export PYTHONFAULTHANDLER=1   # glibc 크래시 재발 시 Python 스택 확보 (1차 trial 43 SIGABRT 대비)

CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"
BASE="$(artifacts_results_dir "$CFG" "${SETTLE_REST[@]}")"

# 이전 세션의 버퍼·체크포인트를 날짜 붙여 옮긴다 (덮어쓰기 방지).
# 이 스크립트는 기본이 resume:=false 라 빈 버퍼로 시작하고, 매 trial 체크포인트에서
# buffer/replay_buffer.npz 와 checkpoints/latest.pt 를 새 값으로 쓴다.
# 보관을 안 하면 직전 수집분이 그 시점에 사라진다 — 근거는 _artifacts.sh 주석.
#
# -p resume:=true 로 이어서 돌릴 때도 보관은 한 뒤, 그 보관본을 복사해 되돌린다.
# 세션 시작 시점의 스냅샷이 남으므로 이어 쓰다 죽어도 되돌아갈 지점이 있다.
_sac_resume=false
for _a in "${SETTLE_REST[@]}"; do
  case "$_a" in resume:=*) _sac_resume="${_a#resume:=}" ;; esac
done
_sac_stamp="$(date +%Y%m%d_%H%M%S)"
artifacts_archive "$BASE" "$_sac_stamp"
if [ "$_sac_resume" = "true" ]; then
  artifacts_restore "$BASE" "$_sac_stamp"
fi
unset _a

# ss_checkpoint_every_trials=1 — 기본 5 면 AprilTag 크래시(간헐, 08-06 직렬화로 수정) 때
# 최대 4 trial 이 버퍼에서 사라진다. 표본 하나가 ~43초(08-05 실측 101 trial 77분,
# "4분/표본" 은 틀린 값이었다)라도 저장 비용이 사실상 0 이라 매 trial 저장이 남는 장사다.
if [ "$_sac_resume" = "true" ]; then
  echo "[sac 수집] 이어서 (resume=true) — 기존 buffer/checkpoints 를 그대로 쓴다"
else
  echo "[sac 수집] fresh 세션 (resume=false)"
fi
settle_report "$CFG"
exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true -p auto_continue:=false \
  -p resume:=false -p rich_display:=false \
  -p ss_checkpoint_every_trials:=1 \
  "${SETTLE_ROS_ARGS[@]}" \
  "${SETTLE_REST[@]}"
