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
#   resume=false, 새 결과 경로 (기존 buffer/checkpoint 와 merge 금지)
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
# ⚠ y 만 넓힌다. x 까지 0.06 이 되면 회귀다 — 08-10 실측에서 d_lateral_limit 4건이 전부
#   y>=+0.0508 이고 x축·음수쪽 실패는 0건이라 축·방향별 위험이 다르다.
# ⚠ 단위: 0.6 m 는 0.06 m 의 10배다. 노드가 SS_DELTA_XY_MAX=0.15 로 거부하지만
#   이 스크립트도 아래에서 한 번 더 막는다.
#
# 사용:
#   bash scripts/s2_collect_sitea_r120.sh --check <세션명>   # 로봇 안 움직임
#   bash scripts/s2_collect_sitea_r120.sh <세션명> [추가 -p ...]
set -euo pipefail

X_HALF=0.04
Y_HALF=0.06
MASS_HALF=2.0
WARMUP=120
N_TRIALS=120
UPDATES_PER_STEP=0
LEARNING_STARTS=1000000   # ss_n_trials 보다 훨씬 크게 → 버퍼가 학습 문턱에 못 닿는다
MAX_HALF=0.15          # 노드의 SS_DELTA_XY_MAX 와 같은 값. 어긋나면 아래에서 잡는다

CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi
SESSION="${1:?세션명을 주세요 (예: sitea_4.0m_r120_20260825_v1)}"; shift || true

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WS=~/chamdog_ws
RESULTS="$WS/results/payload_rl_stationary/$SESSION"
fail() { echo "[FAIL] $*" >&2; exit 1; }

echo "════════════════════════════════════════════════════════"
echo " Site-A R120 수집 계약 (전량 무작위 · 수집 중 학습 없음)"
echo "   Δx     = ±$X_HALF m"
echo "   Δy     = ±$Y_HALF m      ← y 만 넓힘 (x 유지)"
echo "   Δmass  = ±$MASS_HALF kg"
echo "   warmup_steps = $WARMUP  ← ss_n_trials($N_TRIALS) 이상 = **정책 행동 0회**"
echo "   online update = 0회  (updates_per_step=$UPDATES_PER_STEP, learning_starts=$LEARNING_STARTS > $N_TRIALS)"
echo "   학습 단계    = offline_after_collection (B/C 모두 이 buffer 로 사후 학습)"
echo "   ss_n_trials  = $N_TRIALS  (정확히 $N_TRIALS valid transition 에서 정지)"
echo "   resume = false / 결과 경로 = $RESULTS"
echo "════════════════════════════════════════════════════════"

# ── 계약 자체 검증 (fail closed) ─────────────────────────────
awk -v x="$X_HALF" -v y="$Y_HALF" -v m="$MAX_HALF" 'BEGIN{
  if (x<=0 || x>m) exit 2; if (y<=0 || y>m) exit 3; if (x>y) exit 4; exit 0}' \
  || case $? in
    2) fail "Δx=$X_HALF 가 (0,$MAX_HALF] 밖이다 — 단위 확인" ;;
    3) fail "Δy=$Y_HALF 가 (0,$MAX_HALF] 밖이다 — 0.06 을 0.6 으로 적지 않았나" ;;
    4) fail "Δx($X_HALF) > Δy($Y_HALF) — 이 계약은 y 만 넓히는 것이다" ;;
  esac
NODE_MAX=$(grep -oP '^SS_DELTA_XY_MAX\s*=\s*\K[0-9.]+' \
           "$PROJECT/payload_rl/payload_rl/sac_calibrator.py" || true)
[ -n "$NODE_MAX" ] || fail "노드에서 SS_DELTA_XY_MAX 를 못 읽었다"
[ "$NODE_MAX" = "$MAX_HALF" ] || fail "노드 상한($NODE_MAX) 과 스크립트 상한($MAX_HALF) 불일치"
echo "[ok] 계약 검증: Δx<Δy, 둘 다 (0,$MAX_HALF], 노드 상한과 일치"

# ── R120 고유 계약: 정책 행동 0회 · 학습 0회 (fail closed) ──────
[ "$WARMUP" -ge "$N_TRIALS" ] || fail "warmup($WARMUP) < ss_n_trials($N_TRIALS) — 전량 무작위가 아니다"
[ "$UPDATES_PER_STEP" -eq 0 ] || fail "updates_per_step=$UPDATES_PER_STEP — R120 은 수집 중 학습 0회다"
[ "$LEARNING_STARTS" -gt "$N_TRIALS" ] || fail "learning_starts($LEARNING_STARTS) <= ss_n_trials($N_TRIALS) — 버퍼가 학습 문턱에 닿는다"
# 노드가 정말 이 두 레버로 게이팅하는지 소스에서 확인한다 (계약이 코드와 어긋나면 거부)
grep -q 'n_updates = int(self._p("updates_per_step"))' "$PROJECT/payload_rl/payload_rl/sac_calibrator.py" \
  || fail "노드가 updates_per_step 으로 갱신 횟수를 정하지 않는다 — 계약이 코드와 어긋난다"
grep -q 'if n < self._learning_starts():' "$PROJECT/payload_rl/payload_rl/sac_calibrator.py" \
  || fail "노드가 learning_starts 문턱으로 조기 반환하지 않는다 — 계약이 코드와 어긋난다"
grep -q 'return max(int(self._p("batch_size")), int(self._p("learning_starts")))' \
  "$PROJECT/payload_rl/payload_rl/sac_calibrator.py" \
  || fail "_learning_starts() 정의가 예상과 다르다 — 문턱 계산을 재확인할 것"
grep -q "_total_steps < warmup_steps" "$PROJECT/payload_rl/payload_rl/sac_calibrator.py" \
  || fail "노드가 warmup_steps 로 무작위/정책을 가르지 않는다 — 계약이 코드와 어긋난다"
echo "[ok] R120 계약: 정책 행동 0회(warmup>=trials) · 학습 0회(updates_per_step=0 AND learning_starts>trials)"
echo "[ok] 노드가 그 네 게이트로 실제 분기함을 소스에서 확인"

# ── 출력 충돌 ────────────────────────────────────────────────
[ -e "$RESULTS" ] && fail "결과 경로가 이미 있다: $RESULTS (세션명을 바꿀 것)"
echo "[ok] 결과 경로 신규"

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

# ── 설치본 config 존재 ───────────────────────────────────────
CFG="$WS/install/payload_rl/share/payload_rl/config/sac_stationary_config.yaml"
[ -f "$CFG" ] || fail "설치본 config 가 없다: $CFG (sync/build 필요)"
INSTALLED_NODE="$WS/install/payload_rl/lib/payload_rl/sac_calibrator"
[ -f "$INSTALLED_NODE" ] || fail "설치본 노드가 없다: $INSTALLED_NODE"
if ! grep -q "ss_delta_y_range" "$INSTALLED_NODE"; then
  fail "설치본에 ss_delta_y_range 가 없다 — 축 분리 변경이 아직 반영되지 않았다.
       사용자 승인 아래 'bash scripts/sync_to_ws.sh --apply --build' 를 먼저 할 것"
fi
echo "[ok] 설치본에 축 분리 파라미터 반영됨"

PARAMS=(
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true
  -p auto_continue:=false -p rich_display:=false
  -p ss_checkpoint_every_trials:=1
  -p results_dir:="$RESULTS"
  -p resume:=false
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
)

if [ "$CHECK" = "1" ]; then
  echo
  echo "[--check] 로봇을 움직이지 않았다. 아래 인자로 기동한다:"
  printf '  %s\n' "${PARAMS[@]}"
  echo
  echo "[--check] 전부 통과. 실기 전 별도로 확인할 것: marker/ZED rate·freshness,"
  echo "          바구니·배터리 체결, 출발선, E-stop 접근성."
  echo "          (라이다는 2026-08-21 사용자 결정으로 연구 범위에서 제외됐다)"
  exit 0
fi

set +u
source ~/torch_env/bin/activate
source "$WS/install/setup.bash"
set -u
export PYTHONFAULTHANDLER=1
exec ros2 run payload_rl sac_calibrator --ros-args --params-file "$CFG" "${PARAMS[@]}" "$@"
