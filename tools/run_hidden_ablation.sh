#!/usr/bin/env bash
# C축 ablation — critic/actor hidden width 16/32/128 (hardware-free)
# 정본 계약: results/payload_rl/docs/phase1_next_prereg_20260824.md
set -euo pipefail

PROJECT=/home/cv_test/payload_rl_project
BUFFER=/home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1/buffer/replay_buffer.npz
TORCH_PY=/home/cv_test/torch_env/bin/python3
YOLO_PY=/home/cv_test/yolo_env/bin/python3

CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi
OUT="$(realpath -m "${1:?출력 디렉토리를 주세요}")"

SPLIT_SEED=20260821
SEEDS=(11 12 13)
HIDDENS=(16 32 128)
STEPS=15000
BATCH=16

[ -f "$BUFFER" ] || { echo "[FAIL] frozen buffer 없음: $BUFFER" >&2; exit 1; }
[ -x "$TORCH_PY" ] || { echo "[FAIL] torch interpreter 없음: $TORCH_PY" >&2; exit 1; }
[ -x "$YOLO_PY" ] || { echo "[FAIL] analysis interpreter 없음: $YOLO_PY" >&2; exit 1; }
grep -q -- '--entropy-coords' "$PROJECT/payload_rl/payload_rl/train.py" \
  || { echo "[FAIL] train.py에 entropy 좌표 계약이 없다" >&2; exit 1; }
grep -q 'automatic_policy_promotion.*False' "$PROJECT/tools/summarize_hidden_ablation.py" \
  || { echo "[FAIL] 요약기의 자동 승격 금지 계약이 없다" >&2; exit 1; }

if [ "$CHECK" = "1" ]; then
  echo "[ok] frozen buffer·해석기·train/summarizer 계약 확인"
  echo "[ok] hidden ${HIDDENS[*]} / seeds ${SEEDS[*]} / steps $STEPS / normalized entropy"
  echo "[ok] final checkpoint만 채점; _best.pt 자동 승격 없음"
  echo "[--check] ROS·로봇·sync/build·출력 디렉토리 생성 없음"
  exit 0
fi

mkdir -p "$OUT/ckpt" "$OUT/logs" "$OUT/eval"

echo "== C축 ablation: hidden x seed =="
echo "   buffer $BUFFER"
echo "   hidden ${HIDDENS[*]} / init seeds ${SEEDS[*]} / split-seed $SPLIT_SEED"
echo "   fixed steps $STEPS; _best.pt와 validation early stop은 선택에 사용하지 않음"

cd "$PROJECT/payload_rl"
for HIDDEN in "${HIDDENS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    TAG="c_axis_h${HIDDEN}_seed${SEED}"
    echo
    echo "---- $TAG ----"
    FINAL=""
    if compgen -G "$OUT/ckpt/${TAG}_*.pt" > /dev/null; then
      FINAL="$(find "$OUT/ckpt" -maxdepth 1 -type f -name "${TAG}_*.pt" ! -name "*_best.pt" | sort | head -1)"
    fi
    if [ -n "$FINAL" ]; then
      echo "  [skip] 기존 final checkpoint 재사용: $FINAL"
    else
      PYTHONPATH="$PROJECT/payload_rl" "$TORCH_PY" -m payload_rl.train \
        --mode offline_sac --buffer "$BUFFER" --out-tag "$TAG" \
        --ckpt-dir "$OUT/ckpt" --log-dir "$OUT/logs" \
        --steps "$STEPS" --batch-size "$BATCH" --hidden "$HIDDEN" \
        --eval-interval 500 --save-interval 15000 --patience 0 --min-delta 0.01 \
        --val-ratio 0.20 --val-split random --split-seed "$SPLIT_SEED" \
        --seed "$SEED" --gamma 0.0 --entropy-coords normalized \
        2>&1 | tee "$OUT/logs/${TAG}_train.txt"
      FINAL="$(find "$OUT/ckpt" -maxdepth 1 -type f -name "${TAG}_*.pt" ! -name "*_best.pt" | sort | head -1)"
    fi
    [ -n "$FINAL" ] || { echo "[FAIL] final checkpoint 없음: $TAG" >&2; exit 1; }

    for STATES in all temporal-val; do
      "$YOLO_PY" "$PROJECT/tools/eval_policy_response.py" \
        --ckpt "$FINAL" --buffer "$BUFFER" --states "$STATES" \
        --sweep-xm buffer --label "${TAG}/${STATES}" \
        --out-json "$OUT/eval/${TAG}_${STATES}.json" \
        2>&1 | tee -a "$OUT/eval/${TAG}_eval.txt"
    done
  done
done

"$YOLO_PY" "$PROJECT/tools/summarize_hidden_ablation.py" \
  --eval-dir "$OUT/eval" \
  --out-json "$OUT/hidden_ablation_summary.json" \
  --out-md "$OUT/hidden_ablation_summary.md"

echo
echo "== 완료: $OUT =="
