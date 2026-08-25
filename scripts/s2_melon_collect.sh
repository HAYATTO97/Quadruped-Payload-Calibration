#!/bin/bash
# L0-L7 중 한 수준에서 성공 transition 15개를 수집한다. 로봇을 자동 이동하지 않는다.
#
# 필수 사전 확인 예:
#   export ACK_MELON_IDS=1+2
#   export ACK_TRUE_MASS_KG=9.5397
#   bash scripts/s2_melon_collect.sh 2 results/.../g2_report.json
# 노드 기동 후 별도 터미널에서 같은 실측값을 계속 제공한다:
#   ros2 topic pub -r 1 /payload_rl/true_mass_kg std_msgs/msg/Float32 '{data: 9.5397}'
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LEVEL="${1:?usage: $0 LEVEL(0..7) G2_PASS_REPORT.json [extra ros -p args...]}"
G2_REPORT="${2:?G2 PASS report is required}"
shift 2

SCHEDULE="$ROOT/experiments/melon_202608/generated/training_levels.csv"
STATE="$ROOT/experiments/melon_202608/generated/collection_state.json"
MONITOR="$ROOT/tools/melon_session_monitor.py"
: "${ACK_MELON_IDS:?set ACK_MELON_IDS to empty or the exact plus-separated IDs}"
: "${ACK_TRUE_MASS_KG:?set ACK_TRUE_MASS_KG to the exact baseline+melon mass}"

source /home/cv_test/torch_env/bin/activate
python "$MONITOR" --schedule "$SCHEDULE" --state "$STATE" \
  --g2-report "$G2_REPORT" --level "$LEVEL" --ack \
  --fsm-state SS_WAIT_RETURN --melon-ids "$ACK_MELON_IDS" \
  --true-mass-kg "$ACK_TRUE_MASS_KG"

# 성공한 측정만 FSM schedule을 소비한다. 폐기 attempt는 C가 유지되므로 15 attempts가
# 아니라 정확히 15 valid transitions에서 종료한다. 60은 폐기 재시도 상한일 뿐이다.
VALID_SCHEDULE="C,C,C,C,C,C,C,C,C,C,C,C,C,C,C"
if [ "$LEVEL" -eq 0 ]; then
  RESUME=false
else
  # L1-L7은 직전 수준의 replay buffer/checkpoint를 이어 받아 최종 120개로 누적한다.
  RESUME=true
fi
echo "L${LEVEL}: true_mass topic이 ${ACK_TRUE_MASS_KG} kg인지 확인 후 [f]로 시작"
echo "종료 후 monitor: python $MONITOR --schedule $SCHEDULE --state $STATE --level $LEVEL --stats <training_stats.csv>"
exec bash "$ROOT/scripts/s2_sac.sh" \
  -p eval_mode:=false -p ss_warmup_trials:=0 -p ss_n_trials:=60 \
  -p ss_buffer_success_only:=true \
  -p ss_eval_schedule:="$VALID_SCHEDULE" -p ss_eval_condition:=C \
  -p resume:="$RESUME" "$@"
