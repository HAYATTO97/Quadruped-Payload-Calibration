#!/bin/bash
# 3-way 재평가 — 무작위 완전블록(RCB) 세션. 조건을 trial 마다 바꿔서 시간 효과를 상쇄한다.
#
# 사용: bash s2_eval_rcb.sh <정착대기초>
#   예: bash s2_eval_rcb.sh 3.0
#
# 정착대기초는 반드시 tools/measure_settle.py 로 실측한 값을 넣는다. 이 값이 0 이면
# 보정값을 바꾼 직후에 자세를 측정하게 되고, 그게 06-12 평가에서 각 세션 첫 trial 을
# 오염시킨 원인이다. RCB 는 매 trial 조건이 바뀌므로 전 trial 이 그 상태가 된다.
#
# 설계·분석 계획: results/payload_rl/docs/payload_rl_eval_protocol_20260728.md
set -euo pipefail

SETTLE="${1:-}"
if [ -z "$SETTLE" ]; then
  echo "사용법: bash s2_eval_rcb.sh <정착대기초>"
  echo "  먼저 실측: python3 tools/measure_settle.py --repeat 3 --dwell 20"
  echo "  summary.txt 의 '권장 ss_pre_standstill_settle_sec' 값을 넣는다"
  exit 1
fi
if [ "$(echo "$SETTLE <= 0" | bc -l)" = "1" ]; then
  echo "정착대기초가 0 이하다 ($SETTLE). 실측값을 넣어야 한다 — 위 주석 참고."
  exit 1
fi

source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
export PYTHONFAULTHANDLER=1

CKPT=~/chamdog_ws/results/payload_rl_stationary/offline_ckpts/clean82_20260612_163535_best.pt

# 시드 20260728 으로 생성한 확정 스케줄 (18 블록 × 3 조건 = 54 trial).
# 6가지 순열을 각 3회씩 배치해 블록 내 위치가 완전 균형(각 조건 1st/2nd/3rd 정확히 6회)이다.
# 프로토콜 문서에 같은 값이 박혀 있다 — 수정하지 말 것.
SCHED="B,A,C,B,A,C,B,C,A,B,A,C,C,A,B,A,C,B,B,C,A,A,C,B,C,A,B,C,B,A,C,B,A,B,C,A,C,B,A,A,B,C,C,A,B,A,B,C,A,B,C,A,C,B"

# 조건 C 설정으로 노드를 띄운다 (delta range 기본값 + ckpt 로드).
#   ss_delta_xy_range 는 노드 기동 시 MDP·actor scale 에 고정돼 런타임 변경이 안 되므로,
#   A/B 는 정책 호출을 건너뛰는 방식으로 구현했다 (stationary_fsm._do_decide).
#   init_offset_*/payload_mass = C 의 출발점. 06-12 C 와 동일하게 (0, 0, 8.0) 으로 맞춘다.
# ss_n_trials 는 폐기 trial 재시행 여유. 스케줄 54칸을 다 소비하면 세션이 스스로 끝난다.
# 기준선 재고정 파라미터를 여기서도 명시한다 — params-file 은 install/share 의 사본이라
#   colcon build 를 빼먹으면 옛 값(1.0s 고정 sleep = 재고정 65% 실패)이 그대로 살아 있다.
# warm-up 5 trial 은 A,B,C,A,B 로 순환한다 — 스케줄을 소비하지 않고 분석에서도 빠지지만
#   (warmup=1) 조건 전환·정착 대기·C 정책 호출·신규 CSV 컬럼을 실기에서 점검하는 구간이다.
#   여기서 로그를 보고 이상이 없을 때만 본 세션으로 넘어간다.
echo "[eval RCB] 54 trial (18 블록) + warm-up 5 (A,B,C,A,B), 정착 대기 ${SETTLE}s"
exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p auto_continue:=false -p eval_mode:=true -p resume:=true -p rich_display:=false \
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
  -p eval_ckpt_path:="$CKPT" \
  -p ss_n_trials:=90 \
  -p ss_warmup_trials:=5 \
  -p ss_pre_standstill_settle_sec:="$SETTLE" \
  -p ss_post_action_settle_sec:="$SETTLE" \
  -p ss_eval_schedule:="$SCHED" \
  -p ss_eval_offsets_a:="[0.0, 0.0, 8.0]" \
  -p ss_eval_offsets_b:="[0.0, -0.03, 9.0]" \
  -p ss_walk_settle_sec:=1.0 \
  -p ss_ref_refresh_sec:=4.0 \
  -p ss_ref_refresh_min_frames:=5 \
  -p ss_ref_discard_on_low:=true
