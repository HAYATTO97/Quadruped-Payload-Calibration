# 정착 시간 3종을 선택적 위치 인자로 받는다. 수집(s2_sac)·평가(s2_eval_rcb)가 공유한다.
#
# 인자를 주면 그 값으로 노드 파라미터를 덮어쓰고, 안 주면 params-file 의 값으로 돈다.
# 대신 안 줬을 때는 실제로 쓰이는 값을 화면에 찍는다 — 정착 시간이 조용히 쓰이는 게
# 문제였지, 인자로 받는 것 자체가 목적은 아니었다. (2026-08-04: 3인자 강제 → 선택으로 완화)
#
# 왜 이 값이 중요한가 — 보정값을 바꾼 직후에 자세를 측정하면 과도분이 그대로 수치에 들어간다.
# 평가에서는 그 trial 이 오염되고, 수집에서는 보상이 상태 의존적으로 치우쳐서
# (큰 액션 = 큰 과도분 = 큰 오차) 정책이 "큰 보정은 나쁘다" 를 학습한다. 평균으로 안 지워진다.
#
# 왜 공유하나 — 같은 게이트를 두 스크립트에 복사해 두면 한쪽만 고쳐져서 조용히 갈라진다.
#
# 세 값의 출처는 tools/measure_settle.py 의 세 모드다:
#   param → ss_pre_standstill_settle_sec, ss_post_action_settle_sec  (offset/mass 계단 변화)
#   walk  → ss_walk_settle_sec                                       (stand → walk 전환)
#   stop  → ss_post_forward_settle_sec                               (전진 → 정지 감속)
# 실측했으면 config/sac_stationary_config.yaml 에 한 번 써두는 편이 낫다. 그러면 인자 없이
# 돌려도 실측값이 쓰이고, 특정 세션만 다르게 하고 싶을 때만 인자를 준다.
#
# 사용: source "$(dirname "$0")/_settle_args.sh" "$@"
#       그 뒤 노드 실행에 "${SETTLE_ROS_ARGS[@]}" 를 붙이고, 남은 인자는 "${SETTLE_REST[@]}".

_settle_usage() {
  local me="${SETTLE_USAGE_NAME:-$(basename "${BASH_SOURCE[1]}")}"
  echo "사용법: bash $me [<param초> <walk초> <stop초>] [추가 -p 인자...]"
  echo
  echo "  정착 시간을 생략하면 params-file 값으로 돈다."
  echo "  실측하려면:"
  echo "    python3 tools/measure_settle.py --mode param --repeat 3 --dwell 20"
  echo "    python3 tools/measure_settle.py --mode walk  --repeat 5 --dwell 20"
  echo "    python3 tools/measure_settle.py --mode stop  --repeat 3 --allow-forward"
  echo "  각 summary.txt 의 '권장 ...' 값을 순서대로 넣는다."
  echo "  첫 실행은 하드웨어 미검증이므로 --repeat 1 로 시작할 것."
} >&2

_settle_is_num() { [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]]; }

SETTLE_PARAM=""; SETTLE_WALK=""; SETTLE_STOP=""
SETTLE_ROS_ARGS=()
SETTLE_REST=("$@")

# 앞 3개가 전부 숫자일 때만 정착 시간으로 해석한다. 첫 인자가 -p 로 시작하는 등
# 숫자가 아니면 정착 시간을 생략한 것으로 본다.
if [ "$#" -ge 3 ] && _settle_is_num "$1" && _settle_is_num "$2" && _settle_is_num "$3"; then
  SETTLE_PARAM="$1"; SETTLE_WALK="$2"; SETTLE_STOP="$3"
  shift 3
  SETTLE_REST=("$@")
  for _pair in "param:$SETTLE_PARAM" "walk:$SETTLE_WALK" "stop:$SETTLE_STOP"; do
    _name="${_pair%%:*}"; _val="${_pair#*:}"
    if [ "$(echo "$_val <= 0" | bc -l)" = "1" ]; then
      echo "정착 시간 '$_name' 이 0 이하다 ($_val). 실측값을 넣어야 한다 — 위 안내 참고." >&2
      _settle_usage
      exit 1
    fi
  done
  unset _pair _name _val
  SETTLE_ROS_ARGS=(
    -p ss_pre_standstill_settle_sec:="$SETTLE_PARAM"
    -p ss_post_action_settle_sec:="$SETTLE_PARAM"
    -p ss_walk_settle_sec:="$SETTLE_WALK"
    -p ss_post_forward_settle_sec:="$SETTLE_STOP"
  )
elif [ "$#" -ge 1 ] && _settle_is_num "$1"; then
  # 숫자를 주다 말았다 — 3개를 다 줘야 한다. 1~2개만 주면 나머지가 config 값으로
  # 남아 섞인 상태가 되므로 여기서 멈춘다.
  echo "정착 시간은 3개를 다 줘야 한다 (param walk stop). 받은 숫자: $#개" >&2
  _settle_usage
  exit 1
fi

# 인자를 안 준 경우: 실제로 쓰이는 값을 찍는다 (조용히 쓰이는 것만 막으면 된다).
# params-file 에 없는 pre_standstill 은 노드 기본값 0.0 이다.
settle_report() {
  local cfg="$1" v
  if [ ${#SETTLE_ROS_ARGS[@]} -gt 0 ]; then
    echo "정착 대기(인자 지정): param ${SETTLE_PARAM}s / walk ${SETTLE_WALK}s / stop ${SETTLE_STOP}s"
    return 0
  fi
  echo "정착 대기(params-file 값 — 인자 생략):"
  for v in ss_pre_standstill_settle_sec ss_post_action_settle_sec \
           ss_walk_settle_sec ss_post_forward_settle_sec; do
    local got
    got=$(sed -n "s/^[[:space:]]*${v}:[[:space:]]*\([0-9.]*\).*/\1/p" "$cfg" 2>/dev/null | head -1)
    echo "  ${v} = ${got:-0.0 (노드 기본값 — params-file 에 없음)}"
  done
  echo "  ※ 이 값들은 measure_settle.py 실측 전 임시값이다. 실측하면 config 에 반영할 것."
}
