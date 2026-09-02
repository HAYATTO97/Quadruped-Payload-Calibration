#!/usr/bin/env bash
# 탐색적 C 물리시험 **전용 런처** (marker-only, 사전등록 v3 §8-1·§9, 단일 이벤트 권위).
#
#   bash scripts/s2_exploratory_c.sh --check <세션명>              # 로봇 안 움직임, 파일 안 씀
#   bash scripts/s2_exploratory_c.sh <세션명>                      # fresh 실행 (새 results_dir)
#   bash scripts/s2_exploratory_c.sh --check --resume <세션명>     # 재개 점검 (read-only)
#   bash scripts/s2_exploratory_c.sh --resume <세션명>             # 검증 후 재개
#   bash scripts/s2_exploratory_c.sh --provenance-only <세션명>    # provenance JSON 출력만
#
# 설계 승인: Codex `20260902_141627` (v2). 골격은 R120 런처와 같다 — `--check` 와 실제 실행이
# **같은 파서·같은 PARAMS 배열**을 쓰고, 추가 인자는 표시 키만 허용하며, 실행 모듈은 저장소
# 소스와 byte parity 여야 한다.
#
# ★ 런처의 fresh/--resume 은 **산출물 모드**다. ROS 노드의 `resume` 파라미터는 이 실험에서
#   "checkpoint 를 로드한다" 의 의미이므로 두 모드 **모두 `resume:=true`** 다.
#   `eval_mode=true && resume=false` 면 노드는 checkpoint 를 읽지 않은 초기 가중치로 A1 을
#   돌린다 (Codex `20260902_141059` F1). 그래서 노드에 `eval_ckpt_sha256` pin 도 함께 주고,
#   동결 C 세션 시작 게이트가 **실제 로드한 sha** 와 대조한다.
# ★ 학습 비활성의 증거는 manifest/preflight 의 exact params + 설치 parity + eval-mode skip
#   회귀 + 시작 시 sha 검증이다. "세션 전후 sha 동일" 은 자동으로 주장하지 않는다 — 세션 후
#   `tools/expc_manifest.py verify --manifest <file>` 를 사람이 실행한다.
# ★ LiDAR 노드·토픽·파라미터를 요구·기동·수정하지 않는다. 라이다 노드가 떠 있어도 이 세션은
#   그 값을 stats `lidar_*` 진단 열에만 기록하고 회계·채택·보상에 쓰지 않는다.
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WS="${PAYLOAD_RL_WS:-$HOME/chamdog_ws}"          # 테스트/대체 워크스페이스용 override (preflight 에 기록)
PY_BIN="${PAYLOAD_RL_PY:-$HOME/torch_env/bin/python3}"
# 프로토콜은 **하나만** 선택한다 (A0 v2 §6-1). 이 파일 직접 실행 = 탐색 C v3.
# A0 는 `scripts/s2_exploratory_a0.sh` 래퍼가 EXPC_PROTOCOL=expc_a0_v1 로 이 파일을 부른다.
PROTOCOL="${EXPC_PROTOCOL:-expc_c_v3}"
case "$PROTOCOL" in expc_c_v3|expc_a0_v1) ;; *) echo "[FAIL] 알 수 없는 프로토콜: $PROTOCOL" >&2; exit 1 ;; esac

# ── 동결값 (v3 §9) — 스크립트 상수. 아래에서 EXPC 모듈 상수와 **대조**한다 ────────
CKPT_REL="results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/seed11_20260828_174215.pt"
CKPT_SHA="3766bb7cd6f5196036f8b59f063031d1343a7f8fd1d6d11904c8fbfe5f30d823"
X_HALF=0.04; Y_HALF=0.06; MASS_HALF=2.0
UPDATES_PER_STEP=0; WARMUP_STEPS=0; WARMUP_TRIALS=0
CENSOR_LIMIT=2

# 이 키들은 탐색 C 계약을 정의한다 — CLI override 를 **절대** 허용하지 않는다.
PROTECTED_KEYS="mode lateral_source enable_marker ss_forward_distance_source ss_min_marker_dist_m \
ss_min_frames_forward eval_mode resume eval_ckpt_path eval_ckpt_sha256 updates_per_step \
warmup_steps ss_warmup_trials ss_n_trials ss_eval_schedule ss_eval_condition ss_eval_offsets_a \
ss_eval_offsets_b init_offset_x init_offset_y payload_mass ss_reset_offset_each_trial \
ss_delta_x_range ss_delta_y_range ss_delta_mass_range ss_delta_xy_range ss_cell_censor_limit ss_expc_protocol \
ss_checkpoint_every_trials ss_contract_manifest_sha256 results_dir auto_continue enable_rosbag \
ss_ref_refresh_sec ss_ref_refresh_min_frames ss_ref_discard_on_low ss_buffer_success_only \
learning_starts batch_size hidden_dim"
ALLOWED_EXTRA_KEYS="rich_display"

REWARD_CONTRACT="reward_alpha=14.0 reward_beta=0.5 soft_d_lateral_m=0.25 \
reward_boundary=100.0 max_d_lateral_m=0.5 d_lateral_terminal_reward=-10.0"
MEASURE_CONTRACT="ss_reset_offset_each_trial=true randomize_init_offset=false \
ss_min_frames_forward=14 ss_ref_refresh_sec=4.0 ss_ref_refresh_min_frames=5 \
ss_ref_discard_on_low=true ss_post_forward_settle_sec=0.5 marker_min_frames_per_step=5"
RUNTIME_CONTRACT_MODULES="sac_calibrator.py stationary_fsm.py exploratory_c.py exploratory_a0.py \
collection_integrity.py process_lifecycle.py session_contract.py marker_tracker.py mdp.py"
# A0 래퍼가 자기 경로를 넘긴다 — manifest 에 래퍼 bytes 도 pin (Codex F6)
WRAPPER_ARGS=(); [ -n "${EXPC_LAUNCHER_WRAPPER:-}" ] && WRAPPER_ARGS=(--launcher "$EXPC_LAUNCHER_WRAPPER")

fail() { echo "[FAIL] $*" >&2; exit 1; }

CHECK=0; PROV_ONLY=0; RESUME=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --provenance-only) PROV_ONLY=1; shift ;;
    --resume) RESUME=1; shift ;;
    *) break ;;
  esac
done
[ "$CHECK" -eq 0 ] || [ "$PROV_ONLY" -eq 0 ] || fail "--check 와 --provenance-only 를 함께 쓸 수 없다"
SESSION="${1:?세션명을 주세요 (예: expc_sitea_20260903_v1)}"; shift || true

# ── 세션명 slug (R120 과 같은 계약) ───────────────────────────────────────────
[ "${#SESSION}" -le 80 ] || fail "세션명이 80자를 넘는다 (${#SESSION}자)"
case "$SESSION" in [A-Za-z0-9]*) ;; *) fail "세션명은 영숫자로 시작해야 한다: '$SESSION'" ;; esac
case "$SESSION" in *[!A-Za-z0-9._-]*) fail "세션명에 허용되지 않은 문자가 있다: '$SESSION'" ;; esac
case "$SESSION" in *..*) fail "세션명에 '..' 를 쓸 수 없다: '$SESSION'" ;; esac

# ── 추가 인자 파서 (fail closed, --check 와 실행이 공유) ──────────────────────
EXTRA=()
while [ "$#" -gt 0 ]; do
  a="$1"; shift
  case "$a" in
    -p) [ "$#" -gt 0 ] || fail "'-p' 뒤에 파라미터가 없다"; kv="$1"; shift ;;
    -p*) kv="${a#-p}" ;;
    *) fail "허용되지 않은 추가 인자: '$a'
       이 launcher 는 '-p <허용키>:=<값>' 만 받는다 (--ros-args/--params-file 포함 금지)." ;;
  esac
  [ "${kv%%:=*}" != "$kv" ] || fail "파라미터 형식이 아니다: '$kv' (key:=value 여야 한다)"
  key="${kv%%:=*}"
  case "$key" in
    ss_lidar_*|lidar_*|enable_lidar*) fail "LiDAR 파라미터 override 금지: '$key' — 탐색 C 는 marker-only 다" ;;
  esac
  case " $PROTECTED_KEYS " in
    *" $key "*) fail "보호 파라미터 override 금지: '$key'
       탐색 C 계약(checkpoint·스케줄·행동 상자·학습 비활성·계측 source·경로)을 정의하는 키다." ;;
  esac
  case " $ALLOWED_EXTRA_KEYS " in
    *" $key "*) : ;;
    *) fail "화이트리스트에 없는 파라미터: '$key' (허용: $ALLOWED_EXTRA_KEYS)" ;;
  esac
  EXTRA+=(-p "$kv")
done

RESULTS_BASE="$WS/results/payload_rl_stationary"
RESULTS="$RESULTS_BASE/$SESSION"
INITIAL_PREFLIGHT="$RESULTS_BASE/${SESSION}_preflight.json"
MANIFEST_FILE="$RESULTS_BASE/${SESSION}_contract_manifest.json"
SRC_PKG="$PROJECT/payload_rl/payload_rl"
CKPT_ABS="$PROJECT/$CKPT_REL"
[ -x "$PY_BIN" ] || fail "python 이 없다: $PY_BIN (PAYLOAD_RL_PY 로 지정 가능)"

echo "════════════════════════════════════════════════════════"
echo " 동결 프로토콜 물리시험 $PROTOCOL (marker-only · 학습 없음)"
echo "   checkpoint   = $CKPT_REL"
echo "   ckpt sha256  = $CKPT_SHA"
echo "   Δx/Δy/Δmass  = ±$X_HALF / ±$Y_HALF / ±$MASS_HALF"
echo "   eval_mode=true · resume:=true(ckpt 로드) · updates_per_step=$UPDATES_PER_STEP · warmup=0"
echo "   계측 권위    = marker (LiDAR 미요구·미기동·미수정)"
if [ "$RESUME" -eq 1 ]; then echo "   launcher 모드 = resume / 기존 결과 경로 = $RESULTS"
else echo "   launcher 모드 = fresh  / 신규 결과 경로 = $RESULTS"; fi
echo "   워크스페이스  = $WS"
echo "════════════════════════════════════════════════════════"

# ── 동결 상수 대조 (프로토콜 모듈 ↔ 이 스크립트) + 스케줄 문자열·N_TRIALS 생성 ─────
PROTO_OUT="$("$PY_BIN" - "$PROJECT" "$PROTOCOL" "$CKPT_SHA" "$CENSOR_LIMIT" <<'PYEOF'
import sys; project, pid, ckpt_sha, lim = sys.argv[1:5]
sys.path.insert(0, project + "/payload_rl")
from payload_rl import exploratory_c as E
pr = E.get_protocol(pid)
errs = []
if pr.ckpt_sha256 != ckpt_sha: errs.append("CKPT_SHA 불일치")
if pr.censor_limit != int(lim): errs.append("CENSOR_LIMIT 불일치")
e = pr.verify_sequence(pr.sequence); e and errs.append(e)
e = pr.verify_prereg(project); e and errs.append(e)
if tuple(pr.fixed_delta["A2"]) != (0.022964, -0.054261, -0.400786): errs.append("A2 delta 불일치")
if tuple(pr.fixed_delta["A3"]) != (0.0, -0.028326, 0.0): errs.append("A3 delta 불일치")
if "A0" in pr.arms and tuple(pr.fixed_delta["A0"]) != (0.0, 0.0, 0.0): errs.append("A0 delta 불일치")
if "A1" not in pr.policy_arms or len(pr.policy_arms) != 1: errs.append("policy_arms 는 A1 하나여야 한다")
if E.protocol_for_schedule(pr.sequence).protocol_id != pid: errs.append("스케줄→프로토콜 역매핑 불일치")
if errs: sys.exit("; ".join(errs))
print(",".join(pr.sequence)); print(pr.n_cells); print(pr.sequence_sha256); print(pr.prereg_relpath)
PYEOF
)" || fail "동결 상수 대조 실패: $PROTO_OUT"
SCHEDULE_STR="$(echo "$PROTO_OUT" | sed -n 1p)"; N_TRIALS="$(echo "$PROTO_OUT" | sed -n 2p)"
SEQ_SHA="$(echo "$PROTO_OUT" | sed -n 3p)"; PREREG_REL="$(echo "$PROTO_OUT" | sed -n 4p)"
echo "[ok] 동결 상수 대조 [$PROTOCOL] (ckpt sha·censor limit·시퀀스 hash $SEQ_SHA·사전등록 bytes·팔 delta) — $N_TRIALS cell"

# ── checkpoint 파일 정체 ───────────────────────────────────────────────────────
[ -f "$CKPT_ABS" ] || fail "checkpoint 파일이 없다: $CKPT_ABS"
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
[ "$(sha "$CKPT_ABS")" = "$CKPT_SHA" ] || fail "checkpoint sha 불일치: $(sha "$CKPT_ABS") ≠ $CKPT_SHA"
echo "[ok] checkpoint 파일 sha 일치"

# ── 실행 모듈 parity (egg-link 추적) ─────────────────────────────────────────
resolve_runtime_pkg() {
  local sp lnk target
  for sp in "$WS"/install/payload_rl/lib/python3*/site-packages; do
    [ -d "$sp" ] || continue
    if [ -f "$sp/payload_rl/sac_calibrator.py" ]; then echo "$sp/payload_rl"; return 0; fi
    for lnk in "$sp"/*.egg-link "$sp"/*.pth; do
      [ -f "$lnk" ] || continue
      target="$(head -1 "$lnk" | tr -d '[:space:]')"
      case "$target" in /*) ;; *) continue ;; esac
      if [ -f "$target/payload_rl/sac_calibrator.py" ]; then echo "$target/payload_rl"; return 0; fi
    done
  done
  return 1
}
RUNTIME_PKG="$(resolve_runtime_pkg || true)"
[ -n "$RUNTIME_PKG" ] || fail "실행 시 import 되는 payload_rl 모듈을 못 찾았다 ($WS) — 사용자 승인 아래 sync/build 먼저"
for f in $RUNTIME_CONTRACT_MODULES; do
  [ -f "$SRC_PKG/$f" ] || fail "저장소 소스가 없다: $SRC_PKG/$f"
  [ -f "$RUNTIME_PKG/$f" ] || fail "실행 모듈이 없다: $RUNTIME_PKG/$f — sync/build 필요"
  cmp -s "$SRC_PKG/$f" "$RUNTIME_PKG/$f" || fail "실행 모듈이 저장소 소스와 byte 불일치: $f
       source:  $SRC_PKG/$f (sha256 $(sha "$SRC_PKG/$f"))
       runtime: $RUNTIME_PKG/$f (sha256 $(sha "$RUNTIME_PKG/$f"))
       사용자 승인 아래 sync/build 하기 전에는 --check/실행을 진행할 수 없다"
done
echo "[ok] 실행 모듈 source/runtime byte parity (${RUNTIME_CONTRACT_MODULES})"

# 실행 모듈이 이 계약을 **구현**하는지 — 문자열 게이트 (stale 빌드 차단)
gate_node() {
  local f="$1" lbl="$2"
  grep -q 'D("eval_ckpt_sha256", "")' "$f" || fail "$lbl: eval_ckpt_sha256 파라미터가 없다 — stale 빌드"
  grep -q '_eval_loaded_ckpt_sha256 = file_sha' "$f" || fail "$lbl: 로드 sha 를 보존하지 않는다 — stale 빌드"
  grep -q 'return self.agent.select_action(state, deterministic=True)' "$f" || fail "$lbl: eval 결정적 정책 호출이 없다"
  grep -q 'if self._p("eval_mode"):' "$f" || fail "$lbl: eval_mode 분기가 없다"
}
gate_fsm() {
  local f="$1" lbl="$2"
  grep -q 'ckpt:not_loaded' "$f" || fail "$lbl: 세션 시작 checkpoint 게이트가 없다 — stale 빌드"
  grep -q 'def _ensure_event_session' "$f" || fail "$lbl: 이벤트 권위 header 경로가 없다 — stale 빌드"
  grep -q '"eval_ckpt_sha256": loaded' "$f" || fail "$lbl: header 에 ckpt sha 를 쓰지 않는다 — stale 빌드"
}
gate_node "$RUNTIME_PKG/sac_calibrator.py" "실행 모듈"; gate_fsm "$RUNTIME_PKG/stationary_fsm.py" "실행 모듈"
echo "[ok] 실행 모듈 게이트 (ckpt pin·로드 sha 보존·eval 결정적 호출·시작 게이트·header)"

# ── installed config ───────────────────────────────────────────────────────
CFG="$WS/install/payload_rl/share/payload_rl/config/sac_stationary_config.yaml"
[ -f "$CFG" ] || fail "설치본 config 가 없다: $CFG (sync/build 필요)"
cfg_val() { grep -oP "^\s*$1:\s*\K[^ #]+" "$CFG" | head -1; }
check_contract() {
  local kv k want got
  for kv in $1; do
    k="${kv%%=*}"; want="${kv#*=}"; got="$(cfg_val "$k")"
    [ -n "$got" ] || fail "$2: installed config 에 '$k' 가 없다 ($CFG)"
    [ "$got" = "$want" ] || fail "$2 불일치: $k = $got (기대 $want) — installed config: $CFG"
  done
}
check_contract "$REWARD_CONTRACT" "보상 계약"; check_contract "$MEASURE_CONTRACT" "계측 계약"
echo "[ok] installed config 보상 6·계측 8 계약 일치"

# ── 계약 manifest (정규 sha) — --check 는 계산만, 실 fresh 만 파일 기록 ────────
MANIFEST_SHA="$("$PY_BIN" "$PROJECT/tools/expc_manifest.py" build --project "$PROJECT" \
    --runtime-pkg "$RUNTIME_PKG" --cfg "$CFG" --launcher "$0" ${WRAPPER_ARGS[@]+"${WRAPPER_ARGS[@]}"} --protocol "$PROTOCOL")" \
  || fail "계약 manifest 생성 실패 (위 ERROR 참조)"
[[ "$MANIFEST_SHA" =~ ^[0-9a-f]{64}$ ]] || fail "manifest sha 형식 오류: '$MANIFEST_SHA'"
echo "[ok] 계약 manifest sha = $MANIFEST_SHA"

# ── 결과 경로 게이트 (fresh ↔ resume 은 서로 다른 fail-closed) ─────────────────
if [ "$RESUME" -eq 1 ]; then
  [ -d "$RESULTS" ] || fail "resume 할 기존 결과 디렉터리가 없다: $RESULTS"
  [ -f "$INITIAL_PREFLIGHT" ] || fail "최초 preflight 가 없다: $INITIAL_PREFLIGHT"
  [ -f "$MANIFEST_FILE" ] || fail "최초 계약 manifest 가 없다: $MANIFEST_FILE"
  REC_SHA="$("$PY_BIN" "$PROJECT/tools/expc_manifest.py" sha --manifest "$MANIFEST_FILE")" || fail "기존 manifest 를 읽을 수 없다"
  [ "$REC_SHA" = "$MANIFEST_SHA" ] || fail "계약 manifest 가 최초 실행과 다르다: 기존 $REC_SHA ≠ 현재 $MANIFEST_SHA
       런타임/config/checkpoint/도구 중 무엇인가 바뀌었다 — 재개 불가, 새 SESSION 으로 시작할 것"
  echo "[ok] resume 대상 존재 + 계약 manifest 불변"
  GUARD_OUT="$("$PY_BIN" "$PROJECT/tools/check_expc_resume.py" --results "$RESULTS" \
      --manifest "$MANIFEST_FILE" --manifest-sha256 "$MANIFEST_SHA" \
      --initial-preflight "$INITIAL_PREFLIGHT" --runtime-pkg "$RUNTIME_PKG" --cfg "$CFG" \
      --project "$PROJECT")" || { echo "$GUARD_OUT" >&2; fail "탐색 C 재개 가드 거부 (위 JSON 의 reasons/disposition 참조)"; }
  echo "[ok] 탐색 C 재개 가드 통과 (read-only)"
else
  [ -e "$RESULTS" ] && fail "결과 경로가 이미 있다: $RESULTS (세션명을 바꿀 것 — 같은 산출물에 새 실행 금지)"
  [ -e "$INITIAL_PREFLIGHT" ] && fail "preflight 가 이미 있다: $INITIAL_PREFLIGHT (세션명을 바꿀 것)"
  [ -e "$MANIFEST_FILE" ] && fail "계약 manifest 가 이미 있다: $MANIFEST_FILE (세션명을 바꿀 것)"
  echo "[ok] 결과 경로 신규 (RESULTS·preflight·manifest 모두 부재)"
fi

# ── 기존 프로세스 부재 ─────────────────────────────────────────────────────
running() { pgrep -f "$1" 2>/dev/null | grep -vx -e "$$" -e "$PPID" -e "$(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ')" || true; }
for pat in "lib/payload_rl/sac_calibrator" "ros2 bag record"; do
  hits="$(running "$pat")"; [ -z "$hits" ] || fail "이미 실행 중인 프로세스가 있다: $pat (pid $(echo $hits | tr '\n' ' '))"
done
echo "[ok] calibrator/rosbag 미실행"

# ── PARAMS — fresh 와 resume 이 **byte 동일** (resume:=true 는 ckpt 로드 의미) ──
PARAMS=(
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true
  -p ss_forward_distance_source:=marker -p ss_min_marker_dist_m:=1.5 -p ss_min_frames_forward:=14
  -p eval_mode:=true -p resume:=true
  -p eval_ckpt_path:="$CKPT_ABS" -p eval_ckpt_sha256:="$CKPT_SHA"
  -p updates_per_step:=$UPDATES_PER_STEP -p warmup_steps:=$WARMUP_STEPS
  -p ss_warmup_trials:=$WARMUP_TRIALS -p ss_n_trials:=$N_TRIALS
  -p ss_eval_schedule:="$SCHEDULE_STR"
  -p ss_eval_offsets_a:="[0.0, 0.0, 8.0]"
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0
  -p ss_reset_offset_each_trial:=true
  -p ss_delta_x_range:=$X_HALF -p ss_delta_y_range:=$Y_HALF -p ss_delta_mass_range:=$MASS_HALF
  -p ss_cell_censor_limit:=$CENSOR_LIMIT -p ss_checkpoint_every_trials:=0
  -p ss_expc_protocol:="$PROTOCOL"
  -p ss_contract_manifest_sha256:="$MANIFEST_SHA"
  -p results_dir:="$RESULTS"
  -p auto_continue:=false -p rich_display:=false -p enable_rosbag:=true
  -p ss_ref_refresh_sec:=4.0 -p ss_ref_refresh_min_frames:=5 -p ss_ref_discard_on_low:=true
)

CFG_REAL="$(readlink -f "$CFG")"
prov_json() {
  printf '{\n  "session": "%s",\n  "utc": "%s",\n' "$SESSION" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '  "launch_mode": "%s",\n' "$([ "$RESUME" -eq 1 ] && echo resume || echo fresh)"
  printf '  "protocol_id": "%s",\n  "prereg": "%s",\n  "sequence_sha256": "%s",\n' "$PROTOCOL" "$PREREG_REL" "$SEQ_SHA"
  printf '  "ros_params_resume": true,\n  "measurement_authority": "marker",\n'
  printf '  "launcher_sha256": "%s",\n  "wrapper": {"path": "%s", "sha256": "%s"},\n  "workspace": "%s",\n' \
         "$(sha "$0")" "${EXPC_LAUNCHER_WRAPPER:-}" "$([ -n "${EXPC_LAUNCHER_WRAPPER:-}" ] && sha "$EXPC_LAUNCHER_WRAPPER" || echo "")" "$WS"
  printf '  "contract_manifest": {"path": "%s", "sha256": "%s"},\n' "$MANIFEST_FILE" "$MANIFEST_SHA"
  printf '  "checkpoint": {"path": "%s", "sha256": "%s"},\n' "$CKPT_ABS" "$CKPT_SHA"
  printf '  "installed_config": {"path": "%s", "realpath": "%s", "sha256": "%s"},\n' "$CFG" "$CFG_REAL" "$(sha "$CFG_REAL")"
  printf '  "runtime_pkg": "%s",\n  "runtime_module_sha256": {' "$RUNTIME_PKG"
  local first=1 f
  for f in $RUNTIME_CONTRACT_MODULES; do
    [ $first -eq 1 ] || printf ','; printf '\n    "%s": "%s"' "$f" "$(sha "$RUNTIME_PKG/$f")"; first=0
  done
  printf '\n  },\n  "params": ['
  first=1
  for p in "${PARAMS[@]}"; do
    [ "$p" = "-p" ] && continue
    [ $first -eq 1 ] || printf ','; printf '\n    "%s"' "$(printf '%s' "$p" | sed 's/\\/\\\\/g; s/"/\\"/g')"; first=0
  done
  printf '\n  ]\n}\n'
}

if [ "$PROV_ONLY" = "1" ]; then prov_json; exit 0; fi

if [ "$CHECK" = "1" ]; then
  echo; echo "[--check] 로봇을 움직이지 않았고 파일을 쓰지 않았다. 아래 인자로 기동한다:"
  printf '  %s\n' "${PARAMS[@]}"
  if [ "${#EXTRA[@]}" -gt 0 ]; then echo "[--check] 허용된 추가 인자 (계약 키 아님):"; printf '  %s\n' "${EXTRA[@]}"
  else echo "[--check] 추가 인자 없음 — 실행 명령은 위 목록과 정확히 같다"; fi
  echo; echo "[--check] provenance (실 실행 때 $INITIAL_PREFLIGHT 에 기록된다):"; prov_json | sed 's/^/  /'
  echo; echo "[--check] 전부 통과. 실기 전 별도로 확인할 것(런처 밖): marker/ZED rate·freshness,"
  echo "          바구니·배터리 체결, 출발선, E-stop 접근성. 세션 후:"
  echo "          $PY_BIN tools/expc_manifest.py verify --manifest $MANIFEST_FILE --expect-sha $MANIFEST_SHA"
  exit 0
fi

# ── 실 실행: provenance → manifest → exec (노드가 죽어도 무엇으로 돌렸는지 남는다) ──
mkdir -p "$RESULTS_BASE"
if [ "$RESUME" -eq 1 ]; then
  PREFLIGHT="$RESULTS_BASE/${SESSION}_resume_preflight_$(date -u +%Y%m%dT%H%M%SZ)_$$.json"
else
  PREFLIGHT="$INITIAL_PREFLIGHT"
  "$PY_BIN" "$PROJECT/tools/expc_manifest.py" build --project "$PROJECT" --runtime-pkg "$RUNTIME_PKG" \
      --cfg "$CFG" --launcher "$0" ${WRAPPER_ARGS[@]+"${WRAPPER_ARGS[@]}"} --protocol "$PROTOCOL" --out "$MANIFEST_FILE" >/dev/null || fail "manifest 기록 실패"
  [ "$("$PY_BIN" "$PROJECT/tools/expc_manifest.py" sha --manifest "$MANIFEST_FILE")" = "$MANIFEST_SHA" ] \
    || fail "기록한 manifest 의 sha 가 계산값과 다르다"
fi
[ -e "$PREFLIGHT" ] && fail "preflight 가 이미 있다: $PREFLIGHT"
prov_json > "$PREFLIGHT"
echo "[ok] provenance 기록: $PREFLIGHT"

set +u
source ~/torch_env/bin/activate
source "$WS/install/setup.bash"
set -u
export PYTHONFAULTHANDLER=1
exec ros2 run payload_rl sac_calibrator --ros-args --params-file "$CFG" \
     "${PARAMS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
