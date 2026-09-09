#!/usr/bin/env bash
# 참외 sequence-v3 런처 — 기본/--check 는 비이동·무쓰기·무ROS. 실제 모드는 명시 flag + preflight + 정확한 숫자 승인 없이는 거부.
#
#   bash scripts/s2_melon_v3.sh --check [--registry R.json --split S.json] [--config C.yaml]
#   PAYLOAD_RL_RUN_PY=~/torch_env/bin/python3 MELON_V3_ALLOW_ROS=1 \
#   bash scripts/s2_melon_v3.sh --run --role dev --schedule DEV.csv --schedule-sha256 SHA --registry R.json --split S.json \
#        --result-dir DIR --speed 0.1 --duration 20 --settle 1.0 --approve "<정확한 숫자 문자열>"
#
# 계약: 빈 물리값 → READY=NO → rc 2. --run 은 (i) READY (ii) 검출기 가능 인터프리터 preflight(rc 5) (iii) MELON_V3_ALLOW_ROS=1
# (iv) 승인 문자열이 preflight 계산값과 정확히 같음 — 을 모두 통과해도 MELON_V3_RUNTIME_REVIEWED=1(런타임 계약 독립 검토 완료, 사용자 결정 기록) 이 없으면 rc 4.
#   통과 시 tools/run_melon_v3.py 를 exec 한다(환경: SCHEDULE_MANIFEST, RUN_ID, ENSEMBLE_MANIFEST(mixed/unseen, C 팔),
#   GP_MANIFEST(mixed/unseen, G 팔 — schedule 팔 순서에 G 가 있으면 필수), TRAINING_MANIFEST(mixed/unseen 필수 — tools/freeze_training_artifacts_v3.py 산출,
#   C/G 산출물을 DEV buffer·schedule·split/registry/config/feature 에 묶은 frozen manifest), DISCARD_PENDING, ABANDON_ATTEMPT("SEQ:사유", DEV 만)).
# pin 9 모듈을 부르지 않는다. 패키지 설치를 하지 않는다.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_CHECK="${PAYLOAD_RL_PY:-$HOME/yolo_env/bin/python3}"          # --check 용 (검출기 불필요)
PY_RUN="${PAYLOAD_RL_RUN_PY:-$HOME/torch_env/bin/python3}"        # --run 용 (pupil_apriltags+rclpy 필요; pinned 노드와 동일 env)
CONFIG="$ROOT/payload_rl/config/melon_sequence_v3.yaml"
MODE="check"; ROLE=""; SCHEDULE=""; SCHED_SHA=""; REGISTRY=""; SPLIT=""; RESULT_DIR=""; APPROVE=""; SPEED=""; DURATION=""; SETTLE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --check) MODE="check"; shift;;
    --run) MODE="run"; shift;;
    --config) CONFIG="$2"; shift 2;;
    --role) ROLE="$2"; shift 2;;
    --schedule) SCHEDULE="$2"; shift 2;;
    --schedule-sha256) SCHED_SHA="$2"; shift 2;;
    --registry) REGISTRY="$2"; shift 2;;
    --split) SPLIT="$2"; shift 2;;
    --result-dir) RESULT_DIR="$2"; shift 2;;
    --approve) APPROVE="$2"; shift 2;;
    --speed) SPEED="$2"; shift 2;;
    --duration) DURATION="$2"; shift 2;;
    --settle) SETTLE="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 64;;
  esac
done

echo "[s2_melon_v3] mode=$MODE config=$CONFIG"
CHECK_ARGS=(--config "$CONFIG")
[[ -n "$REGISTRY" ]] && CHECK_ARGS+=(--registry "$REGISTRY")
[[ -n "$SPLIT" ]] && CHECK_ARGS+=(--split "$SPLIT")
set +e
"$PY_CHECK" "$ROOT/tools/make_melon_schedule_v3.py" "${CHECK_ARGS[@]}" check
RC=$?
set -e
if [[ "$MODE" == "check" ]]; then
  echo "[s2_melon_v3] --check 종료 rc=$RC (0=READY, 2=READY=NO — 물리값 승인 전에는 정상). --run 은 PAYLOAD_RL_RUN_PY(기본 torch_env) 로 preflight 를 거친다."
  exit $RC
fi

# ── run 모드: 모든 게이트가 열려야 한다 (순서: READY → 인자 → preflight(의존) → ROS 허용 → 승인 문자열) ──
if [[ $RC -ne 0 ]]; then echo "[s2_melon_v3] READY=NO — run 거부" >&2; exit 2; fi
[[ -n "$ROLE" && -n "$SCHEDULE" && -n "$SCHED_SHA" && -n "$RESULT_DIR" && -n "$APPROVE" && -n "$SPEED" && -n "$DURATION" && -n "$SETTLE" ]] \
  || { echo "[s2_melon_v3] --role/--schedule/--schedule-sha256/--result-dir/--speed/--duration/--settle/--approve 필수" >&2; exit 3; }
[[ -f "$SCHEDULE" ]] || { echo "[s2_melon_v3] schedule 파일이 없다: $SCHEDULE" >&2; exit 3; }
ACTUAL_SHA="$(sha256sum "$SCHEDULE" | cut -c1-64)"
if [[ "$ACTUAL_SHA" != "$SCHED_SHA" ]]; then
  echo "[s2_melon_v3] --schedule-sha256 ($SCHED_SHA) 가 실제 파일 hash ($ACTUAL_SHA) 와 다르다 — 승인 문자열에 주장값을 넣지 않는다" >&2; exit 3
fi
[[ -x "$PY_RUN" ]] || { echo "[s2_melon_v3] 실행 인터프리터가 없다: $PY_RUN (PAYLOAD_RL_RUN_PY)" >&2; exit 5; }
set +e
"$PY_RUN" "$ROOT/tools/melon_preflight_v3.py" --config "$CONFIG"
PRC=$?
set -e
if [[ $PRC -ne 0 ]]; then echo "[s2_melon_v3] preflight 실패 rc=$PRC — ROS/이동 전에 중단 (5=검출기/ROS 의존 누락, 설치 금지)" >&2; exit $PRC; fi
[[ "${MELON_V3_ALLOW_ROS:-0}" == "1" ]] || { echo "[s2_melon_v3] MELON_V3_ALLOW_ROS=1 없음 — ROS 기동 거부 (물리 실행 미승인)" >&2; exit 3; }
EXPECTED="$("$PY_RUN" "$ROOT/tools/melon_preflight_v3.py" --config "$CONFIG" --schedule-sha256 "$SCHED_SHA" \
             --speed "$SPEED" --duration "$DURATION" --settle "$SETTLE" --expected-approval)"
if [[ "$APPROVE" != "$EXPECTED" ]]; then
  echo "[s2_melon_v3] 승인 문자열 불일치 — 정확히 다음을 --approve 로 다시 입력해야 한다:" >&2
  echo "  $EXPECTED" >&2
  exit 3
fi
if [[ "${MELON_V3_RUNTIME_REVIEWED:-0}" != "1" ]]; then
  echo "[s2_melon_v3] 승인 일치. 런타임 계약(runner·Marker parity·commissioning)의 독립 검토 완료 표식(MELON_V3_RUNTIME_REVIEWED=1, 사용자 결정 기록 필요) 이 없어 이동을 차단한다 — rc 4." >&2
  exit 4
fi
[[ -n "${SCHEDULE_MANIFEST:-}" ]] || SCHEDULE_MANIFEST="${SCHEDULE%.csv}_manifest.json"
RUN_ID="${RUN_ID:-melon_v3_${ROLE}_$(date +%Y%m%d_%H%M%S)}"
echo "[s2_melon_v3] runner 실행: role=$ROLE run_id=$RUN_ID result_dir=$RESULT_DIR"
exec "$PY_RUN" "$ROOT/tools/run_melon_v3.py" --config "$CONFIG" --registry "$REGISTRY" --split "$SPLIT" --role "$ROLE" \
  --schedule "$SCHEDULE" --schedule-manifest "$SCHEDULE_MANIFEST" --schedule-sha256 "$SCHED_SHA" --result-dir "$RESULT_DIR" \
  --run-id "$RUN_ID" --speed "$SPEED" --duration "$DURATION" --settle "$SETTLE" --approve "$APPROVE" \
  ${ENSEMBLE_MANIFEST:+--ensemble-manifest "$ENSEMBLE_MANIFEST"} ${GP_MANIFEST:+--gp-manifest "$GP_MANIFEST"} \
  ${TRAINING_MANIFEST:+--training-manifest "$TRAINING_MANIFEST"} ${ABANDON_ATTEMPT:+--abandon-attempt "$ABANDON_ATTEMPT"} \
  ${DISCARD_PENDING:+--discard-pending "$DISCARD_PENDING"}
