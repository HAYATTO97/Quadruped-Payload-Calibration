# 정착 시간 3종을 위치 인자로 받아 검증한다. 수집(s2_sac)·평가(s2_eval_rcb)가 공유한다.
#
# 왜 공유하나 — 같은 게이트를 두 스크립트에 복사해 두면 한쪽만 고쳐져서 조용히 갈라진다.
# 정착 시간이 어긋난 채로 돌아간 세션은 나중에 알아도 데이터를 못 살린다.
#
# 왜 강제하나 — 보정값을 바꾼 직후에 자세를 측정하면 과도분이 그대로 수치에 들어간다.
# 평가에서는 그 trial 이 오염되고, 수집에서는 보상이 상태 의존적으로 치우쳐서
# (큰 액션 = 큰 과도분 = 큰 오차) 정책이 "큰 보정은 나쁘다" 를 학습한다. 평균으로 안 지워진다.
#
# 세 값의 출처는 tools/measure_settle.py 의 세 모드다:
#   param → ss_pre_standstill_settle_sec, ss_post_action_settle_sec  (offset/mass 계단 변화)
#   walk  → ss_walk_settle_sec                                       (stand → walk 전환)
#   stop  → ss_post_forward_settle_sec                               (전진 → 정지 감속)
#
# 사용: source "$(dirname "$0")/_settle_args.sh" "$@"
#       그 뒤 $SETTLE_PARAM $SETTLE_WALK $SETTLE_STOP 를 쓰고, 남은 인자는 "${SETTLE_REST[@]}".

_settle_usage() {
  local me="${SETTLE_USAGE_NAME:-$(basename "${BASH_SOURCE[1]}")}"
  echo "사용법: bash $me <param초> <walk초> <stop초> [추가 -p 인자...]"
  echo
  echo "  세 값 모두 tools/measure_settle.py 로 실측한 값을 넣는다:"
  echo "    python3 tools/measure_settle.py --mode param --repeat 3 --dwell 20"
  echo "    python3 tools/measure_settle.py --mode walk  --repeat 5 --dwell 20"
  echo "    python3 tools/measure_settle.py --mode stop  --repeat 3 --allow-forward"
  echo "  각 summary.txt 의 '권장 ...' 값을 순서대로 넣는다."
  echo "  첫 실행은 하드웨어 미검증이므로 --repeat 1 로 시작할 것."
} >&2

if [ "$#" -lt 3 ]; then
  _settle_usage
  exit 1
fi

SETTLE_PARAM="$1"
SETTLE_WALK="$2"
SETTLE_STOP="$3"
shift 3
SETTLE_REST=("$@")

for _pair in "param:$SETTLE_PARAM" "walk:$SETTLE_WALK" "stop:$SETTLE_STOP"; do
  _name="${_pair%%:*}"
  _val="${_pair#*:}"
  # 숫자인지 먼저 본다 — bc 는 빈 문자열이나 문자를 0 으로 삼켜서 통과시킨다.
  if ! [[ "$_val" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "정착 시간 '$_name' 이 숫자가 아니다 ('$_val')." >&2
    _settle_usage
    exit 1
  fi
  if [ "$(echo "$_val <= 0" | bc -l)" = "1" ]; then
    echo "정착 시간 '$_name' 이 0 이하다 ($_val). 실측값을 넣어야 한다 — 위 안내 참고." >&2
    exit 1
  fi
done
unset _pair _name _val
