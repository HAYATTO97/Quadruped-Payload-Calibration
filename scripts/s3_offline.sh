#!/bin/bash
# 책상 작업: 수집된 버퍼로 (0) pose flip 오측 제거, (1) offline SAC 재학습 → 조건 C 정책,
# (2) GP 재적합 → 조건 B 의 θ̂.
#
# 사용: bash scripts/s3_offline.sh [--tag <이름>] [--session YYYYMMDD] [--steps N] [--hidden N] [--seed N]
#                                 [--buffer <npz경로>] [--list]
#                                 [--sac-only | --gp-only] [--no-filter]
#   예) bash scripts/s3_offline.sh                              # 필터+학습+GP (live 버퍼)
#       bash scripts/s3_offline.sh --list                       # 쓸 수 있는 버퍼·세션 목록
#       bash scripts/s3_offline.sh --no-filter --tag raw        # 필터 없이 (비교용)
#       bash scripts/s3_offline.sh --gp-only --session 20260612 # 06-12 재현
#       bash scripts/s3_offline.sh --session 20260810 --tag a_fixed \
#            --buffer ~/chamdog_ws/results/payload_rl_stationary/buffer_20260811_090000/replay_buffer.npz
#            # ↑ 보관된 옛 버퍼로 학습 (수집이 이미 buffer/ 를 교체한 뒤에도 가능)
#
# --buffer 를 주면 --session 도 함께 줘야 한다 (--sac-only --no-filter 제외).
#   필터와 GP 는 버퍼 파일이 아니라 **그 세션의 stats CSV** 를 읽는다. 버퍼만 옛것으로
#   바꾸면 필터가 다른 세션의 인덱스로 엉뚱한 표본을 지우고, GP 가 다른 세션에 적합된다.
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

TAG=""; SESSION=""; STEPS=20000; HIDDEN=0; SEED=42; DO_SAC=1; DO_GP=1; DO_FILTER=1; VARIANT=""
BUFFER=""; DO_LIST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tag)     TAG="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --steps)   STEPS="$2"; shift 2 ;;
    --hidden)  HIDDEN="$2"; shift 2 ;;
    --seed)    SEED="$2"; shift 2 ;;
    --buffer)  BUFFER="$2"; shift 2 ;;
    --list)    DO_LIST=1; shift ;;
    --sac-only) DO_GP=0; shift ;;
    --gp-only)  DO_SAC=0; shift ;;
    --no-filter) DO_FILTER=0; shift ;;
    # 머리 주석이 곧 사용법이다. 줄 번호를 박으면 주석을 고칠 때마다 어긋나므로
    # 첫 비주석 줄 직전까지 찍는다.
    -h|--help) awk 'NR>1 && !/^#/{exit} NR>1{sub(/^# ?/,""); print}' "$0"; exit 0 ;;
    *) echo "알 수 없는 인자: $1" >&2; exit 1 ;;
  esac
done

case "$SEED" in ''|*[!0-9-]*) echo "--seed 는 정수여야 한다: $SEED" >&2; exit 2;; esac

for e in ~/torch_env ~/yolo_env; do
  [ -x "$e/bin/python3" ] || { echo "환경이 없다: $e" >&2; exit 1; }
done

# ── --list: 쓸 수 있는 버퍼와 stats 세션을 보여주고 끝 ──────────────────────
if [ "$DO_LIST" = 1 ]; then
  echo "── 버퍼 (--buffer 에 줄 경로) ──"
  for d in "$BASE"/buffer "$BASE"/buffer_*; do
    [ -d "$d" ] || continue
    for f in "$d"/*.npz; do
      [ -f "$f" ] || continue
      n="$(~/torch_env/bin/python3 -c \
        "import numpy;print(len(numpy.load('$f')['states']))" 2>/dev/null || echo '?')"
      printf '  %-78s %5s표본  %s\n' "$f" "$n" "$(date -r "$f" +%m-%d\ %H:%M)"
    done
  done
  echo
  echo "── stats 세션 (--session 에 줄 값 — 필터·GP 가 읽는 것) ──"
  for d in "$BASE"/2*/; do
    [ -d "$d/stats" ] || continue
    printf '  %s  (%s)\n' "$(basename "$d")" \
      "$(ls "$d/stats"/training_stats_*.csv 2>/dev/null | xargs -rn1 basename | tr '\n' ' ')"
  done
  exit 0
fi

# ── --buffer 가드: 필터·GP 는 stats 를 읽으므로 세션 짝이 필수 ───────────────
if [ -n "$BUFFER" ]; then
  BUFFER="$(readlink -f "$BUFFER" || true)"
  [ -f "$BUFFER" ] || { echo "버퍼 파일이 없다: $BUFFER" >&2; exit 1; }
  if { [ "$DO_FILTER" = 1 ] && [ "$DO_SAC" = 1 ]; } || [ "$DO_GP" = 1 ]; then
    if [ -z "$SESSION" ]; then
      echo "--buffer 를 쓰면 --session YYYYMMDD 도 함께 줘야 한다." >&2
      echo "  필터·GP 는 버퍼가 아니라 그 세션의 stats CSV 를 읽는다 — 짝이 어긋나면" >&2
      echo "  필터가 다른 세션 인덱스로 엉뚱한 표본을 지우고, GP 가 다른 세션에 적합된다." >&2
      echo "  (세션 목록: bash scripts/s3_offline.sh --list)" >&2
      exit 1
    fi
  fi
fi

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
  # 지정 버퍼면 필터 입출력을 그 버퍼 옆으로 — live buffer/ 를 건드리지 않는다
  [ -n "$BUFFER" ] && FILT_ARGS+=(--buffer "$BUFFER" --out-dir "$(dirname "$BUFFER")")
  ( cd "$REPO/payload_rl" && ~/torch_env/bin/python3 -m payload_rl.filter_buffer \
      --mode pose_flip "${FILT_ARGS[@]}" )
  VARIANT="pose_flip"
  echo
fi

# ── 1. offline SAC 재학습 ────────────────────────────────────────────────────
if [ "$DO_SAC" = 1 ]; then
  # 어느 버퍼를 쓰는지 먼저 찍는다. train.py 의 _resolve_buffer_dir() 은 live buffer/ 를
  # 우선하고 비어 있으면 보관본 중 최신을 고른다 — 조용히 갈리면 학습 결과 해석이 틀어진다.
  if [ -n "$BUFFER" ]; then
    case "$VARIANT" in
      pose_flip) NPZ_PATH="$(dirname "$BUFFER")/buffer_filtered_pose_flip.npz"
                 # 필터가 파일을 안 만들었으면(제외 0건 등) 원본으로
                 [ -f "$NPZ_PATH" ] || NPZ_PATH="$BUFFER" ;;
      *)         NPZ_PATH="$BUFFER" ;;
    esac
  else
    BUF="$(PYTHONPATH="$REPO/payload_rl" ~/torch_env/bin/python3 -c \
      'from payload_rl.train import _resolve_buffer_dir; print(_resolve_buffer_dir())')"
    case "$VARIANT" in
      pose_flip) NPZ="buffer_filtered_pose_flip.npz" ;;
      *)         NPZ="replay_buffer.npz" ;;
    esac
    NPZ_PATH="$BUF/$NPZ"
  fi
  N="$(~/torch_env/bin/python3 -c \
    "import numpy;print(len(numpy.load('$NPZ_PATH')['states']))" 2>/dev/null || echo '?')"
  # 태그 기본값은 표본 수로 짓는다 — 나중에 ckpt 이름만 보고 어느 데이터인지 알 수 있다.
  # 세션이 지정됐으면 세션도 붙인다 (장소·날짜가 다른 같은 표본 수 ckpt 끼리 안 섞이게).
  [ -n "$TAG" ] || TAG="full${N}${SESSION:+_s$SESSION}"

  echo "════════════════════════════════════════════════════════════"
  echo "[1/2] offline SAC 재학습  (~/torch_env)"
  echo "  버퍼   : $NPZ_PATH  (표본 $N, variant=$VARIANT)"
  echo "  태그   : $TAG    step 상한: $STEPS  seed=$SEED (gamma=0 밴딧, early stop)"
  echo "  산출물 : $BASE/offline_ckpts/${TAG}_<ts>_best.pt"
  echo "════════════════════════════════════════════════════════════"
  TRAIN_ARCH_ARGS=()
  [ "$HIDDEN" -gt 0 ] && TRAIN_ARCH_ARGS+=(--hidden "$HIDDEN")
  ( cd "$REPO/payload_rl" && ~/torch_env/bin/python3 -m payload_rl.train \
      --mode offline_sac --buffer "$NPZ_PATH" \
      --steps "$STEPS" --seed "$SEED" --gamma 0.0 --out-tag "$TAG" "${TRAIN_ARCH_ARGS[@]}" )

  CKPT="$(ls -t "$BASE"/offline_ckpts/${TAG}_*_best.pt 2>/dev/null | head -1 || true)"
  echo
  echo "→ 학습 완료: ${CKPT:-(생성물 없음)}"
  if [ -n "$CKPT" ]; then
    MANIFEST_HIDDEN="$HIDDEN"
    if [ "$MANIFEST_HIDDEN" -le 0 ]; then
      MANIFEST_HIDDEN="$(PYTHONPATH="$REPO/payload_rl" ~/torch_env/bin/python3 -c \
        'from payload_rl.train import config_hidden; h,_=config_hidden(); print(h)')"
    fi
    ~/torch_env/bin/python3 "$REPO/tools/checkpoint_manifest.py" \
      --buffer "$NPZ_PATH" --checkpoint "$CKPT" --seed "$SEED" \
      --hidden "$MANIFEST_HIDDEN" --steps "$STEPS"
  fi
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
