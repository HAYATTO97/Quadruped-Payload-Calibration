#!/bin/bash
# offset_y sweep — 조건 B 용 GP 자료를 **사전 고정 설계**로 수집한다.
#
# 사용: bash scripts/s2_sweep_y.sh [--check] [<param초> <walk초> <stop초>]
#
# 왜 이 스크립트가 따로 있나 (worklog 2026-08-20)
#   08-10 수집(현 조건 B 의 근거)은 첫 32 step 만 무작위였고 이후 온라인 정책이 탐색을
#   좁혔다 — 마지막 1/3 의 offset_y sd 0.044→0.029, 양수 쪽 절단. 설계가 y<-0.04 로 쏠려
#   (45개 vs 최적점 근방 20개) 2차항이 유의해진 상태로 GP 가 적합됐다(t=+2.81).
#   08-20 검증에서 조건 B(-0.04)의 |bias| 가 무보정 A 와 통계적으로 동일했고(t=-0.03),
#   오늘 자료로 재적합한 최적점은 y* = -0.0211 ± 0.0023 으로 1.5 cm 어긋났다.
#   이 스크립트는 **정책을 호출하지 않고** 사전 고정 수준만 적용해 그 결함을 없앤다.
#
# 설계
#   - offset_y 10수준(0.01 간격, -0.06 ~ +0.03) × 10블록 = 100 trial
#   - 최적점 -0.021 을 사이에 두고 양쪽에 leverage 확보 + 곡률 추정 가능
#   - y >= +0.045 는 제외 — 08-10 에서 그 구간 4건이 전부 폐기됐다 (한계 0.5 m)
#   - 수준 -0.04 와 0.0 은 오늘 조건 B·A 와 정확히 같다 → 내부 정합성 교차검증
#   - 블록마다 순서를 섞어 시간·배터리 교란이 수준과 공선이 되지 않게 한다
#   - x = 0, declared mass = 8.0 고정 (조건 A 와 동일 — y 축 단독 비교)
#
# 이 스크립트는 정책 ckpt 를 쓰지 않는다. 기존 Site-A A/B/C 평가 경로
# (s2_eval_rcb.sh, s2_eval_sitea_rcb.sh)와 그 산출물은 건드리지 않는다.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 수준·블록·시드 — 바꾸면 SCHED 도 같이 재생성해야 한다 (아래 --check 가 검사한다)
LEVELS="-0.06,-0.05,-0.04,-0.03,-0.02,-0.01,0.0,0.01,0.02,0.03"
BLOCKS=10
SEED=20260820

CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi

GEN="$(~/torch_env/bin/python3 "$ROOT/tools/make_sweep_y_schedule.py" \
        --levels-list="$LEVELS" --blocks "$BLOCKS" --seed "$SEED")"
SWEEP_Y="$(printf '%s\n' "$GEN" | sed -n 's/^ss_eval_sweep_y:=//p')"
SCHED="$(printf '%s\n' "$GEN" | sed -n 's/^ss_eval_schedule:=//p')"
SLOTS="$(printf '%s\n' "$SCHED" | tr ',' '\n' | grep -c .)"
[ -n "$SWEEP_Y" ] && [ -n "$SCHED" ] || { echo "스케줄 생성 실패" >&2; exit 1; }
[ "$SLOTS" = "100" ] || { echo "칸 수가 $SLOTS — 100 이어야 한다" >&2; exit 1; }

RESULTS_DIR="${SWEEP_RESULTS_DIR:-$HOME/chamdog_ws/results/payload_rl_stationary/sweep_y_4.0m_20260820}"

echo "[sweep y] 100 trial (10수준 × 10블록) + warm-up 3"
echo "          수준: $SWEEP_Y"
echo "          결과: $RESULTS_DIR"
echo "          x=0.0, declared mass=8.0 고정 · 정책 호출 없음 · rosbag 활성"
echo "          칸 수: $SLOTS"

if [ "$CHECK" = 1 ]; then
  echo "READY=YES (스케줄 생성·검증만. 실제 센서 준비는 현장에서 별도 확인)"
  exit 0
fi

source "$ROOT/scripts/_settle_args.sh" "$@" 2>/dev/null || true
set +u
source ~/torch_env/bin/activate
source ~/chamdog_ws/install/setup.bash
set -u
export PYTHONFAULTHANDLER=1
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"

CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"

exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p auto_continue:=false -p eval_mode:=true -p resume:=true -p rich_display:=false \
  -p results_dir:="$RESULTS_DIR" \
  -p enable_rosbag:=true \
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
  -p ss_n_trials:=160 \
  -p ss_warmup_trials:=3 \
  -p ss_eval_schedule:="$SCHED" \
  -p ss_eval_sweep_y:="$SWEEP_Y" \
  -p ss_eval_offsets_a:="[0.0, 0.0, 8.0]" \
  -p ss_ref_refresh_sec:=4.0 \
  -p ss_ref_refresh_min_frames:=5 \
  -p ss_ref_discard_on_low:=true \
  "${SETTLE_ROS_ARGS[@]:-}" \
  "${SETTLE_REST[@]:-}"
