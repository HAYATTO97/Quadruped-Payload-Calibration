#!/bin/bash
# Site-A **R120** 전용 수집 launcher (2026-08-24 사용자 결정). s2_sac.sh 와 O100 스크립트를
# 건드리지 않는다.
#
# 사용자 원문: "그리고 warmup은 120개 무작위로 할게. 어차피 고정무게는 밴딧이라 오프라인
#              학습으로 진행하면 될 것 같아. SAC는 이후에 참외 추가 실험에서 연속적이니까
#              거기서 사용할게."
#
# 계약 (코드에 박아 fail-closed):
#   x half-range 0.04 m / **y half-range 0.06 m** / mass ±2.0 kg
#   ss_n_trials 120 / **warmup_steps 120 → 120개 행동 전부 무작위 (정책 행동 0회)**
#   **수집 중 online update 0회** — 아래 두 레버를 함께 건다
#       updates_per_step = 0            → `_do_sac_updates()` 의 루프가 안 돈다
#       learning_starts  > ss_n_trials  → 버퍼가 문턱에 못 닿아 조기 반환한다
#     둘은 독립이므로 하나가 잘못 override 돼도 다른 하나가 막고, --check 가 **양쪽을** 본다.
#   현행 RMS 제곱 보상·action cost·soft-boundary 유지 (2026-08-24 결정, 재튜닝 금지)
#   신규 수집은 resume=false + 새 결과 경로. 별도 `--resume` 경로는 기존 R120 산출물의
#   원장/buffer/state/checkpoint/log 정합성이 전부 맞을 때만 같은 결과 경로를 이어받는다.
#
# 왜 warmup 만으로는 부족한가: `_do_sac_updates()` 는 `updates_per_step` 회 돌고
#   `len(buffer) < max(batch_size, learning_starts)` 일 때만 건너뛴다 — **warmup_steps 와
#   완전히 독립이다.** warmup=120 은 *행동*만 무작위로 만들고 학습은 계속 돈다.
#
# 이 buffer 하나로 B(offline response model)와 C(offline SAC)를 각각 학습·동결한 뒤
# 독립 A/B/C RCB 로 검증한다. B 모델군과 C hidden/checkpoint 선택은 **별도 사전등록** 사항이며
# 이 스크립트가 정하지 않는다. IS/DM/DR 은 학습법이 아니라 OPE estimator 이고 현 정본 주 OPE 는
# cross-fitted DM 이다.
#
# ── 2026-08-25 Codex 반려(20260824_194602) 후속 수정 3건 ────────────────────────
# ① **추가 CLI 인자 기본 거부.** 이전 판은 고정 PARAMS 뒤에 `"$@"` 를 그대로 붙여서
#    `-p updates_per_step:=1` 같은 뒤 인자가 계약을 덮어쓸 수 있었고 `--check` 는 그것을
#    보지도 않았다. 이제 남는 인자를 **아래 파서 하나**로 검사하고, PROTECTED 키는 거부하며
#    ALLOWED_EXTRA(표시 전용) 밖의 키·`-p` 아닌 토큰은 전부 거부한다.
#    `--check` 와 실제 실행이 **같은 파서·같은 EXTRA 배열**을 쓴다.
# ② **실행 모듈 게이트.** 이전 판은 계약 게이트를 저장소 소스에서만 grep 하고 실행은 설치본을
#    했다. 게다가 `install/payload_rl/lib/payload_rl/sac_calibrator` 는 **easy-install stub
#    (≈1KB entry script)** 이라 `grep ss_delta_y_range` 가 **어떤 빌드에서도 통과할 수 없는**
#    영구 red gate 였다. 실제 import 되는 모듈(egg-link/.pth 대상)을 찾아 **같은 게이트 5건을
#    거기서도** 돌리고 `session_contract.py` 필드까지 확인한다.
# ③ 변형 테스트는 프로젝트 경로 안에서 돌리고 case 별 **정확한 실패 메시지**를 검사한다
#    (tools/tests/test_r120_launcher_contract.py).
#
# ── 2026-08-25 사전등록 §7 T7~T9 (Codex 20260825_142211 권고) ──────────────────
# ④ **보상·계측 계약을 installed config 에서 읽어 검증한다.** 소스 config 만 믿으면
#    실행되는 값과 다를 수 있다. 보상 6계수(alpha/beta/soft/boundary/max_d/terminal)와
#    계측 계약(ss_reset_offset_each_trial=true, randomize_init_offset=false,
#    ss_min_frames_forward, ss_ref_refresh_sec/min_frames/discard_on_low,
#    ss_post_forward_settle_sec)을 기대값과 대조한다.
#    ⚠ `d_lateral_terminal_reward` 는 보상 계약의 일부인데 이전 목록에서 빠져 있었다.
#    ⚠ **이 워크스페이스에서 installed config 는 symlink 체인이다** (2026-08-25 실측):
#      install/…/config/sac_stationary_config.yaml → build/… → `~/chamdog_ws/src/payload_rl/config/…`
#      그리고 그 src config 는 현재 저장소 config 와 동일하다. 즉 **config 는 빌드 없이 즉시
#      반영되고, 이 검증은 이 레이아웃에서 소스와 독립적인 확인이 아니다.** 반면 `.py` 는
#      build 로 **복사**되어 08-18 판으로 stale 하다 — config 와 코드가 갈라질 수 있다는 뜻이며
#      그래서 실행 모듈 게이트를 별도로 둔다. provenance 에 realpath 를 남겨 이 사실이 보이게 한다.
# ⑤ **provenance 를 남긴다.** installed config 실경로·sha256 과 실행 모듈 파일별 sha256,
#    launcher 자신의 sha256 을 `<results>_preflight.json` 에 기록한다(실 수집 때만 기록,
#    --check 는 출력만). 결과 디렉토리는 노드가 만들어야 하므로 그 **밖에** 쓴다.
#
# ⚠ y 만 넓힌다. x 까지 0.06 이 되면 회귀다 — 08-10 실측에서 d_lateral_limit 4건이 전부
#   y>=+0.0508 이고 x축·음수쪽 실패는 0건이라 축·방향별 위험이 다르다.
# ⚠ 단위: 0.6 m 는 0.06 m 의 10배다. 노드가 SS_DELTA_XY_MAX=0.15 로 거부하지만
#   이 스크립트도 아래에서 한 번 더 막는다.
#
# 사용:
#   SEED=20260826 bash scripts/s2_collect_sitea_r120.sh --check <세션명>   # 로봇 안 움직임
#   bash scripts/s2_collect_sitea_r120.sh <세션명>
#   SEED=20260826 bash scripts/s2_resume_sitea_r120.sh --check <세션명>    # 재개 점검
#   SEED=20260826 bash scripts/s2_resume_sitea_r120.sh <세션명>            # 검증 후 재개
#   bash scripts/s2_collect_sitea_r120.sh --provenance-only <세션명>  # provenance JSON 만
#   추가 인자는 기본 거부다. 표시 전용 키만 예외: -p rich_display:=true
set -euo pipefail

X_HALF=0.04
Y_HALF=0.06
MASS_HALF=2.0
WARMUP=120
N_TRIALS=120
UPDATES_PER_STEP=0
LEARNING_STARTS=1000000   # ss_n_trials 보다 훨씬 크게 → 버퍼가 학습 문턱에 못 닿는다
# 표집 provenance (2026-08-25 사용자 결정). SEED 는 **환경변수로 반드시 명시**한다 —
# 기본값을 두면 "seed 없음" 세션이 조용히 통과해 propensity provenance 가 거짓이 된다.
#   SEED=20260826 bash scripts/s2_collect_sitea_r120.sh --check <세션명>
SCHEDULE_LEN=180          # = 최대 시도 횟수. 120 valid + 폐기 여유 60 (사용자 결정)
# 사전등록에 못 박힌 **승인 seed**. 다른 값으로는 이 계약을 돌릴 수 없다 — 아무 정수나 받으면
# 사전등록의 "seed 20260826" 주장과 실제 실행이 어긋난다 (Codex `20260825_172600` 결함 5).
APPROVED_SEED=20260826
MAX_HALF=0.15          # 노드의 SS_DELTA_XY_MAX 와 같은 값. 어긋나면 아래에서 잡는다

# 이 키들은 R120 계약을 정의한다 — CLI override 를 **절대** 허용하지 않는다.
PROTECTED_KEYS="ss_n_trials warmup_steps updates_per_step learning_starts batch_size \
ss_delta_x_range ss_delta_y_range ss_delta_mass_range ss_buffer_success_only \
resume results_dir ss_checkpoint_every_trials mode lateral_source enable_marker \
ss_forward_distance_source ss_min_marker_dist_m enable_rosbag \
init_offset_x init_offset_y payload_mass auto_continue \
ss_action_seed ss_action_schedule_len ss_censor_ledger_path"
# 계약과 무관한 표시 전용 키만 허용한다.
ALLOWED_EXTRA_KEYS="rich_display"

# ── installed config 에서 검증할 계약값 (key=expected) ──────────────────────────
# 보상 계약 6건. d_lateral_terminal_reward 를 포함한다 (2026-08-25 추가).
REWARD_CONTRACT="reward_alpha=14.0 reward_beta=0.5 soft_d_lateral_m=0.25 \
reward_boundary=100.0 max_d_lateral_m=0.5 d_lateral_terminal_reward=-10.0"
# 유효 transition 의 정의에 관여하는 계측 계약.
MEASURE_CONTRACT="ss_reset_offset_each_trial=true randomize_init_offset=false \
ss_min_frames_forward=14 ss_ref_refresh_sec=4.0 ss_ref_refresh_min_frames=5 \
ss_ref_discard_on_low=true ss_post_forward_settle_sec=0.5 marker_min_frames_per_step=5"

fail() { echo "[FAIL] $*" >&2; exit 1; }

CHECK=0
PROV_ONLY=0
RESUME=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --check) CHECK=1; shift ;;
    --provenance-only) PROV_ONLY=1; shift ;;
    --resume) RESUME=1; shift ;;
    *) break ;;
  esac
done
[ "$CHECK" -eq 0 ] || [ "$PROV_ONLY" -eq 0 ] \
  || fail "--check 와 --provenance-only 를 함께 쓸 수 없다"
SESSION="${1:?세션명을 주세요 (예: sitea_4.0m_r120_20260825_v1)}"; shift || true

# ── 세션명 slug 검증 (T9 결함 1, Codex 20260825_150400) ────────────────────────
# 이전 판은 세션명을 그대로 경로와 JSON 에 넣었다. 그래서 `../escape` 가 결과·preflight 경로를
# 의도한 namespace 밖으로 빼내고, `bad"session` 이 provenance JSON 을 깨뜨렸다(둘 다 재현됨).
# 보수적 slug 계약: 첫 글자는 영숫자, 이후 [A-Za-z0-9._-] 만, 1~80자, `..` 금지.
# 따옴표·공백·제어문자·`/` 는 문자집합에서 이미 배제된다.
[ "${#SESSION}" -le 80 ] || fail "세션명이 80자를 넘는다 (${#SESSION}자)"
case "$SESSION" in
  [A-Za-z0-9]*) ;;
  *) fail "세션명은 영숫자로 시작해야 한다: '$SESSION'" ;;
esac
case "$SESSION" in
  *[!A-Za-z0-9._-]*) fail "세션명에 허용되지 않은 문자가 있다: '$SESSION'
       허용: 영숫자와 . _ - 만 (경로 구분자·따옴표·공백·제어문자 금지)" ;;
esac
case "$SESSION" in
  *..*) fail "세션명에 '..' 를 쓸 수 없다: '$SESSION' (경로 탈출 방지)" ;;
esac

# ── 추가 인자 파서 (fail closed, --check 와 실행이 공유한다) ───────────────────
EXTRA=()
while [ "$#" -gt 0 ]; do
  a="$1"; shift
  case "$a" in
    -p)
      [ "$#" -gt 0 ] || fail "'-p' 뒤에 파라미터가 없다"
      kv="$1"; shift ;;
    -p*)
      kv="${a#-p}" ;;
    *)
      fail "허용되지 않은 추가 인자: '$a'
       이 launcher 는 '-p <허용키>:=<값>' 만 받는다 (--ros-args/--params-file 포함 금지).
       계약을 바꾸려면 이 스크립트를 고치고 커밋할 것 — CLI 로는 못 바꾼다." ;;
  esac
  [ "${kv%%:=*}" != "$kv" ] || fail "파라미터 형식이 아니다: '$kv' (key:=value 여야 한다)"
  key="${kv%%:=*}"
  case " $PROTECTED_KEYS " in
    *" $key "*) fail "보호 파라미터 override 금지: '$key'
       R120 계약(전량 무작위·수집 중 학습 0회·상자·보상·경로)을 정의하는 키다.
       바꿔야 한다면 스크립트를 수정·커밋하고 Codex 재검증을 받을 것." ;;
  esac
  case " $ALLOWED_EXTRA_KEYS " in
    *" $key "*) : ;;
    *) fail "화이트리스트에 없는 파라미터: '$key' (허용: $ALLOWED_EXTRA_KEYS)" ;;
  esac
  EXTRA+=(-p "$kv")
done

# ── ss_action_seed 필수 (T12) ────────────────────────────────────────────────
SEED="${SEED:?SEED 를 명시하세요 — 예: SEED=20260826 bash scripts/s2_collect_sitea_r120.sh --check <세션명>
       기본값을 두지 않는 이유: seed 가 없으면 120개 행동 표집을 재현·검증할 수 없고
       사전등록의 \"명령된 균등\" 주장을 확인할 방법이 없다}"
case "$SEED" in
  ''|*[!0-9]*) fail "SEED 는 음이 아닌 정수여야 한다: '\$SEED'" ;;
esac
[ "$SEED" -lt 4294967296 ] || fail "SEED 는 2^32 미만이어야 한다: $SEED"
[ "$SEED" = "$APPROVED_SEED" ] || fail "SEED=$SEED 는 사전등록된 승인 seed 가 아니다 (승인값 $APPROVED_SEED)
       seed 를 바꾸려면 사전등록 문서를 먼저 고치고(버전 변경) Codex 재검증을 받을 것 —
       임의 seed 로 돌리면 사전등록의 표집 주장과 실제 실행이 어긋난다"

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WS=~/chamdog_ws
RESULTS="$WS/results/payload_rl_stationary/$SESSION"
INITIAL_PREFLIGHT="$WS/results/payload_rl_stationary/${SESSION}_preflight.json"
RESUME_REPORT="null"
SRC_NODE="$PROJECT/payload_rl/payload_rl/sac_calibrator.py"
# R120 결과의 의미를 결정하는 실행 모듈은 저장소 소스와 byte 단위로 같아야 한다.
# 문자열 몇 개만 검사하면 이번처럼 ledger 마감 로직이 stale 이어도 통과할 수 있다.
RUNTIME_CONTRACT_MODULES="sac_calibrator.py stationary_fsm.py collection_integrity.py \
process_lifecycle.py session_contract.py marker_tracker.py mdp.py"

echo "════════════════════════════════════════════════════════"
echo " Site-A R120 수집 계약 (전량 무작위 · 수집 중 학습 없음)"
echo "   Δx     = ±$X_HALF m"
echo "   Δy     = ±$Y_HALF m      ← y 만 넓힘 (x 유지)"
echo "   Δmass  = ±$MASS_HALF kg"
echo "   warmup_steps = $WARMUP  ← ss_n_trials($N_TRIALS) 이상 = **정책 행동 0회**"
echo "   online update = 0회  (updates_per_step=$UPDATES_PER_STEP, learning_starts=$LEARNING_STARTS > $N_TRIALS)"
echo "   학습 단계    = offline_after_collection (B/C 모두 이 buffer 로 사후 학습)"
echo "   ss_n_trials  = $N_TRIALS  (정확히 $N_TRIALS valid transition 에서 정지)"
echo "   ss_action_seed = $SEED  (표 길이 $SCHEDULE_LEN = 최대 시도 횟수)"
if [ "$RESUME" -eq 1 ]; then
  echo "   resume = true  / 기존 결과 경로 = $RESULTS"
  echo "   재개 조건 = 원 preflight·runtime/config·ledger/buffer/state/checkpoint/log 전부 일치"
else
  echo "   resume = false / 신규 결과 경로 = $RESULTS"
fi
if [ "${#EXTRA[@]}" -gt 0 ]; then
  echo "   추가 인자(표시 전용, 계약 무관) = ${EXTRA[*]}"
else
  echo "   추가 인자 = 없음 (보호 파라미터 override 는 거부된다)"
fi
echo "════════════════════════════════════════════════════════"

# ── 계약 자체 검증 (fail closed) ─────────────────────────────
awk -v x="$X_HALF" -v y="$Y_HALF" -v m="$MAX_HALF" 'BEGIN{
  if (x<=0 || x>m) exit 2; if (y<=0 || y>m) exit 3; if (x>y) exit 4; exit 0}' \
  || case $? in
    2) fail "Δx=$X_HALF 가 (0,$MAX_HALF] 밖이다 — 단위 확인" ;;
    3) fail "Δy=$Y_HALF 가 (0,$MAX_HALF] 밖이다 — 0.06 을 0.6 으로 적지 않았나" ;;
    4) fail "Δx($X_HALF) > Δy($Y_HALF) — 이 계약은 y 만 넓히는 것이다" ;;
  esac
echo "[ok] 계약 검증: Δx<Δy, 둘 다 (0,$MAX_HALF]"

# ── R120 고유 계약: 정책 행동 0회 · 학습 0회 (파일 접근 없는 수치 게이트) ──────
[ "$WARMUP" -ge "$N_TRIALS" ] || fail "warmup($WARMUP) < ss_n_trials($N_TRIALS) — 전량 무작위가 아니다"
[ "$UPDATES_PER_STEP" -eq 0 ] || fail "updates_per_step=$UPDATES_PER_STEP — R120 은 수집 중 학습 0회다"
[ "$LEARNING_STARTS" -gt "$N_TRIALS" ] || fail "learning_starts($LEARNING_STARTS) <= ss_n_trials($N_TRIALS) — 버퍼가 학습 문턱에 닿는다"
echo "[ok] R120 계약: 정책 행동 0회(warmup>=trials) · 학습 0회(updates_per_step=0 AND learning_starts>trials)"

# ── 계약이 코드와 어긋나면 거부한다. 소스와 **실행 모듈** 양쪽에서 같은 5건을 본다 ──
gate_node() {
  local f="$1" lbl="$2" nm
  [ -f "$f" ] || fail "$lbl 코드가 없다: $f"
  nm=$(grep -oP '^SS_DELTA_XY_MAX\s*=\s*\K[0-9.]+' "$f" || true)
  [ -n "$nm" ] || fail "$lbl: SS_DELTA_XY_MAX 를 못 읽었다 ($f)
       stale/부분 빌드이거나 파일이 노드 소스가 아니다 — sync/build 필요"
  [ "$nm" = "$MAX_HALF" ] || fail "$lbl 상한($nm) 과 스크립트 상한($MAX_HALF) 불일치"
  grep -q 'n_updates = int(self._p("updates_per_step"))' "$f" \
    || fail "$lbl: 노드가 updates_per_step 으로 갱신 횟수를 정하지 않는다 — 계약이 코드와 어긋난다"
  grep -q 'if n < self._learning_starts():' "$f" \
    || fail "$lbl: 노드가 learning_starts 문턱으로 조기 반환하지 않는다 — 계약이 코드와 어긋난다"
  grep -q 'return max(int(self._p("batch_size")), int(self._p("learning_starts")))' "$f" \
    || fail "$lbl: _learning_starts() 정의가 예상과 다르다 — 문턱 계산을 재확인할 것"
  grep -q '_total_steps < warmup_steps' "$f" \
    || fail "$lbl: 노드가 warmup_steps 로 무작위/정책을 가르지 않는다 — 계약이 코드와 어긋난다"
  grep -q 'ss_delta_y_range' "$f" \
    || fail "$lbl: ss_delta_y_range 가 없다 — 축 분리(x±0.04/y±0.06) 변경이 반영되지 않았다"
}
gate_node "$SRC_NODE" "저장소 소스"
echo "[ok] 저장소 소스 게이트 5건 통과 (updates_per_step·learning_starts·_learning_starts·warmup·y축)"

# ── 결과 경로 계약 ──────────────────────────────────────────
if [ "$RESUME" -eq 1 ]; then
  [ -d "$RESULTS" ] || fail "resume 할 기존 결과 디렉터리가 없다: $RESULTS"
  [ -f "$INITIAL_PREFLIGHT" ] || fail "최초 preflight 가 없다: $INITIAL_PREFLIGHT"
  echo "[ok] resume 대상 기존 결과 경로와 최초 preflight 존재"
else
  [ -e "$RESULTS" ] && fail "결과 경로가 이미 있다: $RESULTS (세션명을 바꿀 것)"
  [ -e "$INITIAL_PREFLIGHT" ] && fail "preflight provenance 가 이미 있다: $INITIAL_PREFLIGHT (세션명을 바꿀 것)"
  echo "[ok] 결과 경로 신규"
fi

# ── 기존 프로세스 부재 ───────────────────────────────────────
# pgrep -f 는 **자기 자신과 부모의 명령줄**도 훑는다. 이 스크립트를 heredoc/eval 로 감싸
# 호출하면 패턴이 그 명령줄에 들어 있어 무조건 걸린다(2026-08-21 실측). 그래서
# ① 설치본 실행 경로로 좁히고 ② 자기·부모 pid 를 뺀다.
running() {
  pgrep -f "$1" 2>/dev/null | grep -vx -e "$$" -e "$PPID" -e "$(ps -o ppid= -p $PPID 2>/dev/null | tr -d ' ')" || true
}
for pat in "lib/payload_rl/sac_calibrator" "ros2 bag record"; do
  hits="$(running "$pat")"
  [ -z "$hits" ] || fail "이미 실행 중인 프로세스가 있다: $pat (pid $(echo $hits | tr '\n' ' '))"
done
echo "[ok] calibrator/rosbag 미실행"

# ── 설치본 config·entry point 존재 ───────────────────────────
CFG="$WS/install/payload_rl/share/payload_rl/config/sac_stationary_config.yaml"
[ -f "$CFG" ] || fail "설치본 config 가 없다: $CFG (sync/build 필요)"
INSTALLED_NODE="$WS/install/payload_rl/lib/payload_rl/sac_calibrator"
[ -f "$INSTALLED_NODE" ] || fail "설치본 노드가 없다: $INSTALLED_NODE"

# ── installed config 계약 검증 (T7·T8) ───────────────────────────────────────
cfg_val() {  # $1 = key. installed config 에서 값을 읽는다 (주석·공백 제거)
  grep -oP "^\s*$1:\s*\K[^ #]+" "$CFG" | head -1
}
check_contract() {  # $1 = "k=v k=v ...", $2 = 라벨
  local kv k want got
  for kv in $1; do
    k="${kv%%=*}"; want="${kv#*=}"
    got="$(cfg_val "$k")"
    [ -n "$got" ] || fail "$2: installed config 에 '$k' 가 없다 ($CFG)
       stale/부분 빌드거나 계약 키가 사라졌다 — sync/build 필요"
    [ "$got" = "$want" ] || fail "$2 불일치: $k = $got (기대 $want)
       installed config: $CFG
       계약을 바꾸려면 사전등록을 먼저 고치고 Codex 재검증을 받을 것"
  done
}
check_contract "$REWARD_CONTRACT" "보상 계약"
echo "[ok] installed config 보상 계약 6건 일치 (alpha·beta·soft·boundary·max_d·terminal)"
check_contract "$MEASURE_CONTRACT" "계측 계약"
echo "[ok] installed config 계측 계약 8건 일치 (reset_offset·randomize_init·프레임/기준선/settle)"

# ── provenance (T9) ──────────────────────────────────────────────────────────
# installed config 는 symlink 일 수 있다 (build 트리를 가리킨다) → 실경로도 남긴다.
CFG_REAL="$(readlink -f "$CFG")"
if [ "$RESUME" -eq 1 ]; then
  RESUME_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  PREFLIGHT="$WS/results/payload_rl_stationary/${SESSION}_resume_preflight_${RESUME_STAMP}_$$.json"
else
  PREFLIGHT="$INITIAL_PREFLIGHT"
fi
sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1; }
contract_json() {  # $1 = "k=v ..." → 관측값으로 만든 JSON object (T9 결함 2)
  local kv k got first=1
  printf '{'
  for kv in $1; do
    k="${kv%%=*}"; got="$(cfg_val "$k")"
    [ $first -eq 1 ] || printf ', '
    case "$got" in
      true|false) printf '"%s": %s' "$k" "$got" ;;
      -[0-9]*|[0-9]*) printf '"%s": %s' "$k" "$got" ;;
      *) printf '"%s": "%s"' "$k" "$got" ;;
    esac
    first=0
  done
  printf '}'
}
prov_json() {
  printf '{\n'
  printf '  "session": "%s",\n' "$SESSION"
  printf '  "utc": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [ "$RESUME" -eq 1 ]; then
    printf '  "launch_mode": "resume",\n'
    printf '  "initial_preflight": {"path": "%s", "sha256": "%s"},\n' \
           "$INITIAL_PREFLIGHT" "$(sha "$INITIAL_PREFLIGHT")"
  else
    printf '  "launch_mode": "fresh",\n'
  fi
  printf '  "launcher_sha256": "%s",\n' "$(sha "$0")"
  printf '  "installed_config": {"path": "%s", "realpath": "%s", "sha256": "%s"},\n' \
         "$CFG" "$CFG_REAL" "$(sha "$CFG_REAL")"
  printf '  "runtime_pkg": "%s",\n' "$RUNTIME_PKG"
  printf '  "runtime_module_sha256": {'
  local first=1 f
  for f in $RUNTIME_CONTRACT_MODULES; do
    [ -f "$RUNTIME_PKG/$f" ] || continue
    [ $first -eq 1 ] || printf ','
    printf '\n    "%s": "%s"' "$f" "$(sha "$RUNTIME_PKG/$f")"
    first=0
  done
  printf '\n  },\n'
  printf '  "reward_contract": %s,\n' "$(contract_json "$REWARD_CONTRACT")"
  printf '  "measurement_contract": %s,\n' "$(contract_json "$MEASURE_CONTRACT")"
  printf '  "contract": {"n_trials": %s, "warmup_steps": %s, "updates_per_step": %s, "learning_starts": %s,\n' \
         "$N_TRIALS" "$WARMUP" "$UPDATES_PER_STEP" "$LEARNING_STARTS"
  printf '               "x_half": %s, "y_half": %s, "mass_half": %s,\n' \
         "$X_HALF" "$Y_HALF" "$MASS_HALF"
  printf '               "action_seed": %s, "action_schedule_len": %s,\n' "$SEED" "$SCHEDULE_LEN"
  printf '               "behavior": "commanded_uniform_random"},\n'
  printf '  "resume_guard": %s\n' "$RESUME_REPORT"
  printf '}\n'
}



# ── 실행 시 실제로 import 되는 모듈에서 같은 게이트를 다시 본다 ────────────────
# `$INSTALLED_NODE` 자체는 easy-install entry script(≈1KB) 라서 계약 문자열이 들어 있을
# 수 없다. 그것을 grep 하는 건 영구 red gate 였다. develop/egg-link 설치에서는 코드가
# `build/payload_rl/payload_rl/` 에 있으므로 egg-link/.pth 를 따라가 실물을 찾는다.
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
[ -n "$RUNTIME_PKG" ] || fail "실행 시 import 되는 payload_rl 모듈을 못 찾았다.
       site-packages 의 egg-link/.pth 대상을 확인하고, 사용자 승인 아래
       'bash scripts/sync_to_ws.sh --apply --build' 를 먼저 할 것"
echo "[ok] 실행 모듈 경로: $RUNTIME_PKG"
if [ "$PROV_ONLY" = "1" ] && [ "$RESUME" = "0" ]; then
  # 읽기 전용 진단: provenance JSON 만 내고 끝낸다. 파일을 쓰지 않고 노드를 띄우지 않으며
  # 계약 게이트를 우회하는 경로가 아니다 (수집으로 이어지지 않는다).
  prov_json
  exit 0
fi

# `--provenance-only` 는 불일치 자체를 관찰할 수 있게 예외로 두지만, `--check` 와 실 수집은
# 반드시 같은 parity gate 를 지난다. sync/build 승인 전 stale 실행본으로 재시도하지 않는다.
for f in $RUNTIME_CONTRACT_MODULES; do
  src="$PROJECT/payload_rl/payload_rl/$f"
  runtime="$RUNTIME_PKG/$f"
  [ -f "$src" ] || fail "R120 계약 저장소 소스가 없다: $src"
  [ -f "$runtime" ] || fail "R120 실행 모듈이 없다: $runtime — sync/build 필요"
  cmp -s "$src" "$runtime" || fail "실행 모듈이 저장소 소스와 byte 불일치: $f
       source:  $src (sha256 $(sha "$src"))
       runtime: $runtime (sha256 $(sha "$runtime"))
       사용자 승인 아래 sync/build 하기 전에는 --check/수집을 진행할 수 없다"
done
echo "[ok] R120 계약 모듈 source/runtime byte parity (${RUNTIME_CONTRACT_MODULES})"

gate_node "$RUNTIME_PKG/sac_calibrator.py" "실행 모듈"
echo "[ok] 실행 모듈 게이트 5건 통과 — 소스와 실행 대상이 같은 계약을 구현한다"

SC="$RUNTIME_PKG/session_contract.py"
[ -f "$SC" ] || fail "실행 모듈에 session_contract.py 가 없다: $SC
       세션 provenance(behavior/online_updates/stage)가 기록되지 않는다 — sync/build 필요"
for tok in 'def online_updates_enabled' 'uniform_random' 'offline_after_collection' 'planned_valid_trials'; do
  grep -q "$tok" "$SC" || fail "실행 모듈 session_contract.py 에 '$tok' 이 없다 — stale build 다"
done
echo "[ok] 실행 모듈 session_contract 필드 확인 (online_updates_enabled·uniform_random·offline_after_collection·planned_valid_trials)"

# ── R120 resume artifact gate ────────────────────────────────────────────────
# 실행 코드 안에도 복원 로직은 있지만 그것은 범용 crash recovery 다. 공식 R120 재개는 더 좁게,
# WAIT_RETURN/IDLE 에서 끝난 세션이며 원본을 포함한 모든 분석 산출물이 서로 맞을 때만 허용한다.
# checker 는 원장을 임시 복사본에서 열어 꼬리 수리 같은 쓰기가 실험 원본에 발생하지 않게 한다.
if [ "$RESUME" -eq 1 ]; then
  GUARD_PY="$HOME/torch_env/bin/python3"
  [ -x "$GUARD_PY" ] || fail "resume guard Python이 없다: $GUARD_PY"
  RESUME_REPORT="$(PYTHONPATH="$PROJECT/payload_rl${PYTHONPATH:+:$PYTHONPATH}" \
    "$GUARD_PY" "$PROJECT/tools/check_r120_resume.py" \
      --results "$RESULTS" --initial-preflight "$INITIAL_PREFLIGHT" \
      --current-config "$CFG_REAL" --current-runtime-pkg "$RUNTIME_PKG" \
      --seed "$SEED" --n-trials "$N_TRIALS" --schedule-len "$SCHEDULE_LEN" \
      --learning-starts "$LEARNING_STARTS" --x-half "$X_HALF" \
      --y-half "$Y_HALF" --mass-half "$MASS_HALF" --json)"
  echo "[ok] R120 resume artifact 정합성: $RESUME_REPORT"
fi

if [ "$PROV_ONLY" = "1" ]; then
  prov_json
  exit 0
fi

PARAMS=(
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true
  -p auto_continue:=false -p rich_display:=false
  -p ss_checkpoint_every_trials:=1
  -p results_dir:="$RESULTS"
  -p resume:=$([ "$RESUME" -eq 1 ] && echo true || echo false)
  -p ss_n_trials:="$N_TRIALS"
  -p warmup_steps:="$WARMUP"
  -p updates_per_step:="$UPDATES_PER_STEP"
  -p learning_starts:="$LEARNING_STARTS"
  -p ss_buffer_success_only:=false
  -p ss_delta_x_range:="$X_HALF"
  -p ss_delta_y_range:="$Y_HALF"
  -p ss_delta_mass_range:="$MASS_HALF"
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0
  -p ss_forward_distance_source:=marker -p ss_min_marker_dist_m:=1.5
  -p enable_rosbag:=true
  -p ss_action_seed:="$SEED"
  -p ss_action_schedule_len:="$SCHEDULE_LEN"
  -p ss_censor_ledger_path:="$RESULTS/censor_ledger.jsonl"
)

if [ "$CHECK" = "1" ]; then
  echo
  echo "[--check] 로봇을 움직이지 않았다. 아래 인자로 기동한다:"
  printf '  %s\n' "${PARAMS[@]}"
  if [ "${#EXTRA[@]}" -gt 0 ]; then
    echo "[--check] 허용된 추가 인자 (계약 키 아님):"
    printf '  %s\n' "${EXTRA[@]}"
  else
    echo "[--check] 추가 인자 없음 — 실행 명령은 위 목록과 정확히 같다"
  fi
  echo
  echo "[--check] provenance (실 수집 때 $PREFLIGHT 에 기록된다):"
  prov_json | sed 's/^/  /'
  echo
  echo "[--check] 전부 통과. 실기 전 별도로 확인할 것: marker/ZED rate·freshness,"
  echo "          바구니·배터리 체결, 출발선, E-stop 접근성."
  echo "          (라이다는 2026-08-21 사용자 결정으로 연구 범위에서 제외됐다)"
  exit 0
fi

# provenance 를 먼저 남긴다 — 노드가 죽어도 무엇으로 돌렸는지 남아야 한다.
[ -e "$PREFLIGHT" ] && fail "preflight provenance 가 이미 있다: $PREFLIGHT"
mkdir -p "$(dirname "$PREFLIGHT")"
prov_json > "$PREFLIGHT"
echo "[ok] provenance 기록: $PREFLIGHT"

set +u
source ~/torch_env/bin/activate
source "$WS/install/setup.bash"
set -u
export PYTHONFAULTHANDLER=1
exec ros2 run payload_rl sac_calibrator --ros-args --params-file "$CFG" \
     "${PARAMS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
