#!/usr/bin/env bash
# bandit_2x2 systemd 작업 완료를 기다린 뒤 선택된 SAC-35D 폭으로 재학습한다.
set -euo pipefail

UNIT="${BANDIT_UNIT:-payload-bandit-2x2-20260813.service}"
LOG="${BANDIT_LOG:-results/payload_rl/model_select/bandit_2x2_20260813_run.log}"
BUFFER="${BANDIT_BUFFER:-/home/cv_test/chamdog_ws/results/payload_rl_stationary/buffer/buffer_filtered_pose_flip.npz}"

while systemctl --user is-active --quiet "$UNIT"; do
  sleep 60
done

state="$(systemctl --user show "$UNIT" -p Result --value 2>/dev/null || true)"
if [ "$state" != "success" ]; then
  echo "ERROR: $UNIT 종료 상태=$state — 재학습하지 않는다." >&2
  exit 1
fi
grep -q '^  \[저장\] ' "$LOG" || {
  echo "ERROR: 2x2 로그에 최종 저장 기록이 없다 — 재학습하지 않는다." >&2
  exit 1
}

JSON="$(awk '/^  \[저장\] /{p=$2} END{print p}' "$LOG")"
[ -f "$JSON" ] || { echo "ERROR: 결과 JSON 없음: $JSON" >&2; exit 1; }
# 사전 확정 선택 규칙: 허용 후보 중 mean OPE 최대. fold/seed 산포는 보고만 한다.
H="$(/home/cv_test/yolo_env/bin/python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))["results"]["width_sweep"]["35D"]
print(max(d, key=lambda h: d[h]["ope_mean"]))
' "$JSON")"
case "$H" in 16|32|64|128|256|512|1024) ;; *) echo "ERROR: 선택 폭 이상: $H" >&2; exit 1;; esac

echo "2x2 완료: $JSON"
echo "SAC-35D 선택 폭: hidden=$H"
echo "$H" > results/payload_rl/model_select/selected_hidden_20260813.txt

exec bash scripts/s3_offline.sh --sac-only --no-filter \
  --buffer "$BUFFER" --hidden "$H" --seed 42 --steps 20000 --tag "b0811_h${H}_selected"
