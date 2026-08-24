#!/usr/bin/env bash
# A축 ablation — 엔트로피 좌표계 수정 전/후 (hardware-free, 로봇·ROS 미접촉)
#
# 사전등록 (2026-08-21, Codex/Claude 합의 후 실행 전 고정):
#   주 지표   median |det_dy - y*|
#   보조      예측 |bias|, 시간 hold-out(뒤 20%) 재채점
#   판정      normalized 3 seed 중앙값 < real 3 seed 중앙값  AND  < 0.010 m
#               → "좌표계가 dy≈0 의 주원인"  (0.010 m x slope 3.002 = |bias| 0.030)
#             개선은 있으나 0.010 초과 → "부분 원인" (Q 경계 부착이 남은 후보)
#             개선 없음 → "좌표계는 원인이 아니다"
#   분할      --split-seed 20260821 고정, --seed 만 변화 (분할 운과 학습 seed 분리)
#
# 사용: tools/run_entropy_ablation.sh <출력디렉토리>
set -euo pipefail

PROJECT=/home/cv_test/payload_rl_project
BUFFER=/home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1/buffer/replay_buffer.npz
# 아래에서 cd 하므로 **절대 경로**로 고정한다 (2026-08-21: 상대 경로를 쓰다가 산출물이
# payload_rl/results/ 밑으로 새고, eval 디렉토리가 없어 tee 가 죽었다)
OUT="$(realpath -m "${1:?출력 디렉토리를 주세요}")"
TORCH_PY=~/torch_env/bin/python3
YOLO_PY=~/yolo_env/bin/python3

SPLIT_SEED=20260821
SEEDS=(11 12 13)
STEPS=15000
HIDDEN=128
BATCH=16

# 같은 경로로 재실행하면 **끝난 셀은 건너뛴다**(중단 복구용). 새 실험이면 경로를 바꿀 것.
mkdir -p "$OUT/ckpt" "$OUT/logs" "$OUT/eval"

echo "== A축 ablation: entropy_coords x seed =="
echo "   buffer  $BUFFER"
echo "   split-seed $SPLIT_SEED (고정) / init seeds ${SEEDS[*]}"
echo "   steps $STEPS  hidden $HIDDEN  batch $BATCH"

cd "$PROJECT/payload_rl"
for COORDS in normalized real; do
  for SEED in "${SEEDS[@]}"; do
    TAG="a_axis_${COORDS}_seed${SEED}"
    echo; echo "---- $TAG ----"
    if compgen -G "$OUT/ckpt/${TAG}_*_best.pt" > /dev/null; then
      echo "  [skip] 이미 있는 best ckpt 를 재사용한다"
    else
    PYTHONPATH="$PROJECT/payload_rl" "$TORCH_PY" -m payload_rl.train \
      --mode offline_sac --buffer "$BUFFER" --out-tag "$TAG" \
      --ckpt-dir "$OUT/ckpt" --log-dir "$OUT/logs" \
      --steps "$STEPS" --batch-size "$BATCH" --hidden "$HIDDEN" \
      --eval-interval 500 --save-interval 5000 --patience 10 --min-delta 0.01 \
      --val-ratio 0.20 --val-split random --split-seed "$SPLIT_SEED" \
      --seed "$SEED" --gamma 0.0 --entropy-coords "$COORDS" \
      2>&1 | tee "$OUT/logs/${TAG}_train.txt"
    fi

    BEST=$(ls -1 "$OUT/ckpt/${TAG}"_*_best.pt | head -1)
    for STATES in all temporal-val; do
      "$YOLO_PY" "$PROJECT/tools/eval_policy_response.py" \
        --ckpt "$BEST" --buffer "$BUFFER" --states "$STATES" \
        --box-half 0.04 --sweep-xm buffer --label "${TAG}/${STATES}" \
        --out-json "$OUT/eval/${TAG}_${STATES}.json" \
        2>&1 | tee -a "$OUT/eval/${TAG}_eval.txt"
    done
  done
done
echo; echo "== 완료: $OUT =="
