#!/bin/bash
# 3-way 재평가 — 무작위 완전블록(RCB) 세션. 조건을 trial 마다 바꿔서 시간 효과를 상쇄한다.
#
# 사용: bash s2_eval_rcb.sh [<param초> <walk초> <stop초>]
#   예: bash s2_eval_rcb.sh 3.0 1.4 0.9   /  bash s2_eval_rcb.sh   (config 값으로)
#
# 정착 시간 셋은 tools/measure_settle.py 로 실측한 값을 쓴다. 생략하면 params-file 값으로
# 돌고 그 값이 화면에 찍힌다. 이 값이 0 이면 보정값을 바꾼 직후에 자세를 측정하게 되고,
# 그게 06-12 평가에서 각 세션 첫 trial 을 오염시킨 원인이다. RCB 는 매 trial 조건이
# 바뀌므로 전 trial 이 그 상태가 된다 — 평가에서는 특히 실측값을 쓸 것.
# 인자 매핑은 _settle_args.sh 에 있다 (수집 스크립트와 공유).
#
# 설계·분석 계획: results/payload_rl/docs/payload_rl_eval_protocol_20260728.md
set -euo pipefail

SETTLE_USAGE_NAME="s2_eval_rcb.sh"
source "$(dirname "$0")/_settle_args.sh" "$@"
source "$(dirname "$0")/_artifacts.sh"

# colcon 의 setup.bash 는 COLCON_TRACE 를 미정의 상태로 참조한다 — set -u 아래서는
# "unbound variable" 로 죽는다. source 구간만 -u 를 끈다.
set +u
source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
set -u
export PYTHONFAULTHANDLER=1

CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"
BASE="$(artifacts_results_dir "$CFG" "${SETTLE_REST[@]}")"

# 평가할 정책 — 기본은 offline_ckpts 의 최신 *_best.pt (= 방금 재학습한 것).
# 특정 ckpt 로 평가하려면 EVAL_CKPT 로 지정한다:
#   EVAL_CKPT=$BASE/offline_ckpts/clean82_20260612_163535_best.pt bash scripts/s2_eval_rcb.sh 3.0 1.4 0.9
# 06-12 3-way 와 같은 정책은 clean82_20260612_163535_best.pt 다. 최신으로 돌리면
# 그때 결과와 직접 비교할 수 없다 — 조건 C 의 정책이 바뀌기 때문이다.
CKPT="${EVAL_CKPT:-$(artifacts_latest_ckpt "$BASE" || true)}"
if [ -z "$CKPT" ]; then
  echo "평가할 체크포인트가 없다: $BASE/offline_ckpts/ 가 비었다." >&2
  echo "  먼저 오프라인 학습을 돌리거나 EVAL_CKPT=<경로> 로 지정할 것." >&2
  exit 1
fi
if [ ! -f "$CKPT" ]; then
  echo "체크포인트 파일이 없다: $CKPT" >&2
  exit 1
fi

# 시드 20260728 으로 생성한 확정 스케줄 (18 블록 × 3 조건 = 54 trial).
# 6가지 순열을 각 3회씩 배치해 블록 내 위치가 완전 균형(각 조건 1st/2nd/3rd 정확히 6회)이다.
# 프로토콜 문서에 같은 값이 박혀 있다 — 수정하지 말 것.
SCHED="B,A,C,B,A,C,B,C,A,B,A,C,C,A,B,A,C,B,B,C,A,A,C,B,C,A,B,C,B,A,C,B,A,B,C,A,C,B,A,A,B,C,C,A,B,A,B,C,A,B,C,A,C,B"

# 조건 C 설정으로 노드를 띄운다 (delta range 기본값 + ckpt 로드).
#   ss_delta_xy_range 는 노드 기동 시 MDP·actor scale 에 고정돼 런타임 변경이 안 되므로,
#   A/B 는 정책 호출을 건너뛰는 방식으로 구현했다 (stationary_fsm._do_decide).
#   init_offset_*/payload_mass = C 의 출발점. **정책이 학습된 지점과 같아야 한다.**
#     2026-08-07 정정: (0, 0, 8.0) → (0, -0.02, 9.0).
#     옛 값은 06-12 의 1차 평가 설정이었고 그때는 맞았다 — 1차 정책 clean82 가 (0,0,8.0)
#     에서 학습됐기 때문이다. 그런데 06-12 저녁에 GP 결과로 탐색 상자를 **재중심**했다
#     (init_offset_y 0→-0.02, payload_mass 8→9. 근거: GP y* CI 가 0 배제, mass 경계포화).
#     07-31 에 새로 쓴 이 스크립트가 1차 설정을 그대로 가져오는 바람에, 2차 설계로 학습된
#     정책을 학습 분포 밖에서 평가하게 됐다.
#     08-05 버퍼 99 표본의 offset_y·payload_mass 는 **고유값이 하나씩**이다
#     (randomize_init_offset: false). 그 점을 벗어나면 전부 외삽이다.
#     실측 결과(폐기 세션 discarded_20260807_114928_c_ood): C 액션이 사실상 0 이 되어
#     (dy=+0.0006~+0.0018) 조건 A 와 같은 지점에 섰다. 1시간을 돌려도 "RL 효과 없음"
#     이라는 인공 결론만 나온다.
#   한계(논문에 명시할 것): 그래서 C 는 A(0,0,8.0)와 **다른 지점에서 출발한다.**
#     C vs A 는 "RL 단독" 이 아니라 "재중심 init + RL" 을 잰다. 출발점까지 맞추려면
#     randomize_init_offset: true 로 재수집해야 하고 그건 별도 일정이다.
# ss_n_trials 는 폐기 trial 재시행 여유. 스케줄 54칸을 다 소비하면 세션이 스스로 끝난다.
# 기준선 재고정 파라미터를 여기서도 명시한다 — params-file 은 install/share 의 사본이라
#   colcon build 를 빼먹으면 옛 값(1.0s 고정 sleep = 재고정 65% 실패)이 그대로 살아 있다.
# warm-up 5 trial 은 A,B,C,A,B 로 순환한다 — 스케줄을 소비하지 않고 분석에서도 빠지지만
#   (warmup=1) 조건 전환·정착 대기·C 정책 호출·신규 CSV 컬럼을 실기에서 점검하는 구간이다.
#   여기서 로그를 보고 이상이 없을 때만 본 세션으로 넘어간다.
echo "[eval RCB] 54 trial (18 블록) + warm-up 5 (A,B,C,A,B)"
echo "           정책 ckpt: $CKPT${EVAL_CKPT:+  (EVAL_CKPT 지정)}"
echo "           조건별 출발점 — A ( 0.000,  0.000, 8.0kg) 무보정"
echo "                          B ( 0.000, -0.030, 9.0kg) 고정 보정"
echo "                          C ( 0.000, -0.020, 9.0kg) RL 출발점 = 학습 분포"
echo "           ※ C 의 첫 warm-up trial 에서 적용 offset 을 확인할 것 —"
echo "             dy 가 0 근처면 정책이 죽은 것이니 즉시 중단 (08-07 폐기 사례)"
settle_report "$CFG"
exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p auto_continue:=false -p eval_mode:=true -p resume:=true -p rich_display:=false \
  -p init_offset_x:=0.0 -p init_offset_y:=-0.02 -p payload_mass:=9.0 \
  -p eval_ckpt_path:="$CKPT" \
  -p ss_n_trials:=90 \
  -p ss_warmup_trials:=5 \
  -p ss_eval_schedule:="$SCHED" \
  -p ss_eval_offsets_a:="[0.0, 0.0, 8.0]" \
  -p ss_eval_offsets_b:="[0.0, -0.03, 9.0]" \
  -p ss_ref_refresh_sec:=4.0 \
  -p ss_ref_refresh_min_frames:=5 \
  -p ss_ref_discard_on_low:=true \
  "${SETTLE_ROS_ARGS[@]}" \
  "${SETTLE_REST[@]}"
