#!/usr/bin/env bash
# 기존 2x2 완료 → 35D 512 → 조건부 1024 → 최종 폭 seed42 재학습.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
UNIT="payload-bandit-2x2-20260813.service"
LOG="results/payload_rl/model_select/bandit_2x2_20260813_run.log"
BUFFER="/home/cv_test/chamdog_ws/results/payload_rl_stationary/buffer/buffer_filtered_pose_flip.npz"
while systemctl --user is-active --quiet "$UNIT"; do sleep 30; done
RESULT="$(systemctl --user show "$UNIT" -p Result --value 2>/dev/null || true)"
[ "$RESULT" = "success" ] || { echo "2x2 unit 실패: Result=$RESULT" >&2; exit 1; }
grep -q '^  \[저장\] ' "$LOG" || { echo "2x2 final artifact 없음" >&2; exit 1; }
BASE="$(awk '/^  \[저장\] /{p=$2} END{print p}' "$LOG")"
[ -f "$BASE" ] || { echo "2x2 결과 파일 없음: $BASE" >&2; exit 1; }
OUT512="results/payload_rl/model_select/boundary_35d_512_20260813.json"
/home/cv_test/yolo_env/bin/python3 -u tools/bandit_2x2.py --widths 512 \
  --width-inputs 35D --width-only --out "$OUT512"
FINAL=256
if /home/cv_test/yolo_env/bin/python3 tools/select_boundary_width.py \
    --base "$BASE" --extension "$OUT512" --lower 256 --upper 512; then
  OUT1024="results/payload_rl/model_select/boundary_35d_1024_20260813.json"
  /home/cv_test/yolo_env/bin/python3 -u tools/bandit_2x2.py --widths 1024 \
    --width-inputs 35D --width-only --out "$OUT1024"
  if /home/cv_test/yolo_env/bin/python3 tools/select_boundary_width.py \
      --base "$OUT512" --extension "$OUT1024" --lower 512 --upper 1024; then
    FINAL=1024
  else FINAL=512; fi
fi
echo "$FINAL" > results/payload_rl/model_select/selected_hidden_20260813.txt
echo "FINAL hidden=$FINAL seed=42"
exec bash scripts/s3_offline.sh --sac-only --no-filter --buffer "$BUFFER" \
  --hidden "$FINAL" --seed 42 --steps 20000 --tag "b0811_h${FINAL}_selected"
