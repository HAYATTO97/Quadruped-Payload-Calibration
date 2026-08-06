#!/bin/bash
# 책상 작업: 수집된 버퍼로 (0) pose flip 오측 제거, (1) offline SAC 재학습 → 조건 C 정책,
# (2) GP 재적합 → 조건 B 의 θ̂.
#
# 사용: bash scripts/s3_offline.sh [--tag <이름>] [--session YYYYMMDD] [--steps N]
#                                 [--sac-only | --gp-only] [--no-filter]
#   예) bash scripts/s3_offline.sh                              # 필터+학습+GP
#       bash scripts/s3_offline.sh --no-filter --tag raw        # 필터 없이 (비교용)
#       bash scripts/s3_offline.sh --gp-only --session 20260612 # 06-12 재현
#
# 로봇 불필요. 두 단계는 서로 독립이고 둘 다 3-way 평가에 쓰인다:
#   조건 B = GP 가 낸 θ̂ 를 고정 offset 으로 적용
#   조건 C = offline SAC 정책이 매 trial offset 을 낸다
#
# ── 파이썬 환경이 둘로 갈린다 (2026-08-06 확인) ──────────────────────────────
#   SAC 학습 → ~/torch_env   (torch 있음. sklearn 없음)
#   GP  적합 → ~/yolo_env    (sklearn 1.7.2 + numpy 1.26.4. torch 불필요)
#   시스템 python3 는 numpy 2.2.6 vs scipy 불일치로 import 자체가 죽는다
#   ("numpy.core.multiarray failed to import") — 쓰면 안 된다.
# 한 환경으로 합치려면 torch_env 에 scikit-learn 을 넣으면 되지만, torch 와
# numpy 버전이 얽혀 있어 건드리지 않았다.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO="$PWD"
BASE=~/chamdog_ws/results/payload_rl_stationary

TAG=""; SESSION=""; STEPS=20000; DO_SAC=1; DO_GP=1; DO_FILTER=1; VARIANT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --tag)     TAG="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --steps)   STEPS="$2"; shift 2 ;;
    --sac-only) DO_GP=0; shift ;;
    --gp-only)  DO_SAC=0; shift ;;
    --no-filter) DO_FILTER=0; shift ;;
    # 머리 주석이 곧 사용법이다. 줄 번호를 박으면 주석을 고칠 때마다 어긋나므로
    # 첫 비주석 줄 직전까지 찍는다.
    -h|--help) awk 'NR>1 && !/^#/{exit} NR>1{sub(/^# ?/,""); print}' "$0"; exit 0 ;;
    *) echo "알 수 없는 인자: $1" >&2; exit 1 ;;
  esac
done

for e in ~/torch_env ~/yolo_env; do
  [ -x "$e/bin/python3" ] || { echo "환경이 없다: $e" >&2; exit 1; }
done

# ── 0. pose flip 필터 ────────────────────────────────────────────────────────
# 단일 프레임 AprilTag pose 튐으로 잘못 종료된 trial 을 뺀다. 물리적으로 불가능한
# 횡방향 속도(기본 2.0 m/s 초과)를 기준으로 하므로 "결과가 마음에 안 들어서" 가 아니다.
# 08-05 세션 실측: 진짜 한계 초과 21건은 0.11~0.68 m/s, flip 1건만 5.51 m/s 였다.
VARIANT="original"
if [ "$DO_SAC" = 1 ] && [ "$DO_FILTER" = 1 ]; then
  echo "════════════════════════════════════════════════════════════"
  echo "[0/2] pose flip 필터  (~/torch_env)"
  echo "════════════════════════════════════════════════════════════"
  FILT_ARGS=()
  [ -n "$SESSION" ] && FILT_ARGS+=(--session "$SESSION")
  ( cd "$REPO/payload_rl" && ~/torch_env/bin/python3 -m payload_rl.filter_buffer \
      --mode pose_flip "${FILT_ARGS[@]}" )
  VARIANT="pose_flip"
  echo
fi

# ── 1. offline SAC 재학습 ────────────────────────────────────────────────────
if [ "$DO_SAC" = 1 ]; then
  # 어느 버퍼를 쓰는지 먼저 찍는다. train.py 의 _resolve_buffer_dir() 은 live buffer/ 를
  # 우선하고 비어 있으면 보관본 중 최신을 고른다 — 조용히 갈리면 학습 결과 해석이 틀어진다.
  BUF="$(PYTHONPATH="$REPO/payload_rl" ~/torch_env/bin/python3 -c \
    'from payload_rl.train import _resolve_buffer_dir; print(_resolve_buffer_dir())')"
  case "$VARIANT" in
    pose_flip) NPZ="buffer_filtered_pose_flip.npz" ;;
    *)         NPZ="replay_buffer.npz" ;;
  esac
  N="$(~/torch_env/bin/python3 -c \
    "import numpy;print(len(numpy.load('$BUF/$NPZ')['states']))" 2>/dev/null || echo '?')"
  # 태그 기본값은 표본 수로 짓는다 — 나중에 ckpt 이름만 보고 어느 데이터인지 알 수 있다.
  [ -n "$TAG" ] || TAG="full${N}"

  echo "════════════════════════════════════════════════════════════"
  echo "[1/2] offline SAC 재학습  (~/torch_env)"
  echo "  버퍼   : $BUF/$NPZ  (표본 $N, variant=$VARIANT)"
  echo "  태그   : $TAG    step 상한: $STEPS  (gamma=0 밴딧, early stop)"
  echo "  산출물 : $BASE/offline_ckpts/${TAG}_<ts>_best.pt"
  echo "════════════════════════════════════════════════════════════"
  ( cd "$REPO/payload_rl" && ~/torch_env/bin/python3 -m payload_rl.train \
      --mode offline_sac --buffer-variant "$VARIANT" \
      --steps "$STEPS" --gamma 0.0 --out-tag "$TAG" )

  CKPT="$(ls -t "$BASE"/offline_ckpts/${TAG}_*_best.pt 2>/dev/null | head -1 || true)"
  echo
  echo "→ 학습 완료: ${CKPT:-(생성물 없음)}"
  echo "  이 ckpt 가 평가의 조건 C 다. s2_eval_rcb.sh 는 offline_ckpts 의 최신 *_best.pt"
  echo "  를 자동으로 고르므로 그대로 두면 이게 쓰인다 (EVAL_CKPT 로 덮어쓸 수 있다)."
  echo
fi

# ── 2. GP 재적합 ─────────────────────────────────────────────────────────────
if [ "$DO_GP" = 1 ]; then
  echo "════════════════════════════════════════════════════════════"
  echo "[2/2] GP 재적합 → θ̂  (~/yolo_env)"
  echo "  세션   : ${SESSION:-(최신 자동)}"
  echo "  산출물 : 표준출력 (θ̂ 와 사후 불확실성)"
  echo "════════════════════════════════════════════════════════════"
  GP_ARGS=()
  [ -n "$SESSION" ] && GP_ARGS+=(--session "$SESSION")
  ( cd "$REPO/payload_rl" && PYTHONPATH="$REPO/payload_rl" \
      ~/yolo_env/bin/python3 -m payload_rl.gp_estimate "${GP_ARGS[@]}" )
  echo
  echo "→ θ̂ 를 평가 조건 B 에 넣으려면 scripts/s2_eval_rcb.sh 의"
  echo "  ss_eval_offsets_b:=\"[offset_x, offset_y, mass]\" 를 위 값으로 바꾼다."
fi
