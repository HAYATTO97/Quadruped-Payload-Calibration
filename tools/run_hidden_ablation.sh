#!/usr/bin/env bash
# C축 ablation — critic/actor hidden width 16/32/128 (hardware-free)
# 정본 계약: results/payload_rl/docs/phase1_next_prereg_20260824.md
set -euo pipefail

PROJECT=/home/cv_test/payload_rl_project
BUFFER=/home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1/buffer/replay_buffer.npz
TORCH_PY=/home/cv_test/torch_env/bin/python3
YOLO_PY=/home/cv_test/yolo_env/bin/python3

CHECK=0
# VAL_SPLIT: 학습의 train/val 분할 방식. 기본 random 은 2026-08-24 첫 실행
# (`phase1_next_prereg_20260824.md`, c_axis_hidden_v1) 재현용으로 유지한다.
# temporal 은 뒤쪽 20% 를 학습에서 완전히 빼서 채점의 `--states temporal-val` 과 같은
# 행으로 만든다 — 계약은 `phase1_c_axis_temporal_holdout_prereg_20260824.md`.
VAL_SPLIT=random
while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --val-split) VAL_SPLIT="${2:?--val-split 에 random|temporal 을 주세요}"; shift 2 ;;
    *) break ;;
  esac
done
case "$VAL_SPLIT" in
  random|temporal) ;;
  *) echo "[FAIL] --val-split 은 random|temporal 이어야 한다: $VAL_SPLIT" >&2; exit 1 ;;
esac
OUT="$(realpath -m "${1:?출력 디렉토리를 주세요}")"

# q_sweep 격자·box_edge_frac 의 기준 반폭. **명시적으로 고정한다** — 예전엔
# eval_policy_response.py 의 기본값 0.04 에 암묵 의존했고, 그 값은 ckpt 실제 행동 상자
# (±0.042743, `_action_bounds_from_data` margin 0.05 로 자료에서 유도)도 config 상자
# (y ±0.06)도 아니다. 우연히 O100 수집 상자(절대 ±0.04)와 같아서 "정책이 수집 상자 경계에
# 있다" 는 읽기가 성립했다. 값을 바꾸면 81553df 의 산출물과 비교할 수 없으므로 유지한다.
BOX_HALF=0.04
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
  echo "[ok] final checkpoint만 채점(tag 당 1개 아니면 hard fail); _best.pt 자동 승격 없음"
  echo "[ok] box-half $BOX_HALF 명시 고정 (기본값 암묵 의존 없음)"
  echo "[ok] val-split $VAL_SPLIT (temporal = 뒤쪽 20% 를 학습에서 제외 = 진짜 hold-out)"
  echo "[--check] ROS·로봇·sync/build·출력 디렉토리 생성 없음"
  exit 0
fi

mkdir -p "$OUT/ckpt" "$OUT/logs" "$OUT/eval"

# tag 의 final checkpoint(`_best.pt` 제외)를 돌려준다. 0개면 빈 문자열, 2개 이상이면 hard fail.
# 주의: hard fail 은 command substitution 안의 `exit 1` 이 `set -e` 로 대입문을 실패시켜
# 전파된다(실측 확인). 호출을 `if [ -n "$(pick_final ...)" ]` 처럼 조건문에 감싸면
# 그 상태가 삼켜져 모호한 채로 계속 진행하므로, 반드시 단독 대입으로 호출할 것.
pick_final() {
  local tag="$1" n
  local -a hits=()
  while IFS= read -r f; do hits+=("$f"); done < <(
    find "$OUT/ckpt" -maxdepth 1 -type f -name "${tag}_*.pt" ! -name "*_best.pt" | sort)
  n=${#hits[@]}
  if [ "$n" -eq 0 ]; then printf ''; return 0; fi
  if [ "$n" -gt 1 ]; then
    echo "[FAIL] $tag 의 final checkpoint 가 ${n}개다 — 어느 것을 채점할지 모호하다:" >&2
    printf '        %s\n' "${hits[@]}" >&2
    echo "        새 출력 디렉토리를 쓰거나 의도한 것 하나만 남기고 지울 것." >&2
    exit 1
  fi
  printf '%s' "${hits[0]}"
}

echo "== C축 ablation: hidden x seed =="
echo "   buffer $BUFFER"
echo "   hidden ${HIDDENS[*]} / init seeds ${SEEDS[*]} / split-seed $SPLIT_SEED"
echo "   val-split $VAL_SPLIT / box-half $BOX_HALF"
echo "   fixed steps $STEPS; _best.pt와 validation early stop은 선택에 사용하지 않음"

cd "$PROJECT/payload_rl"
for HIDDEN in "${HIDDENS[@]}"; do
  for SEED in "${SEEDS[@]}"; do
    TAG="c_axis_h${HIDDEN}_seed${SEED}"
    echo
    echo "---- $TAG ----"
    # final checkpoint 는 tag 당 정확히 1개여야 한다. 이름에 timestamp 가 들어가므로
    # 같은 OUT 으로 재실행하면 2개가 생기고, 예전 구현(`sort | head -1`)은 그때 **더 오래된**
    # 것을 조용히 채점하고 `[skip]` 이 그걸 영구 재사용했다. 모호하면 멈춘다.
    FINAL="$(pick_final "$TAG")"
    if [ -n "$FINAL" ]; then
      echo "  [skip] 기존 final checkpoint 재사용: $FINAL"
    else
      PYTHONPATH="$PROJECT/payload_rl" "$TORCH_PY" -m payload_rl.train \
        --mode offline_sac --buffer "$BUFFER" --out-tag "$TAG" \
        --ckpt-dir "$OUT/ckpt" --log-dir "$OUT/logs" \
        --steps "$STEPS" --batch-size "$BATCH" --hidden "$HIDDEN" \
        --eval-interval 500 --save-interval 15000 --patience 0 --min-delta 0.01 \
        --val-ratio 0.20 --val-split "$VAL_SPLIT" --split-seed "$SPLIT_SEED" \
        --seed "$SEED" --gamma 0.0 --entropy-coords normalized \
        2>&1 | tee "$OUT/logs/${TAG}_train.txt"
      FINAL="$(pick_final "$TAG")"
    fi
    [ -n "$FINAL" ] || { echo "[FAIL] final checkpoint 없음: $TAG" >&2; exit 1; }

    for STATES in all temporal-val; do
      "$YOLO_PY" "$PROJECT/tools/eval_policy_response.py" \
        --ckpt "$FINAL" --buffer "$BUFFER" --states "$STATES" \
        --sweep-xm buffer --box-half "$BOX_HALF" --label "${TAG}/${STATES}" \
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
