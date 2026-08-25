#!/bin/bash
# ⛔ **폐기된 계약 (2026-08-24)** — 이 스크립트는 warmup 32 / 100 trial / 33~100 online SAC 를
#    구현한다. 사용자가 2026-08-24 에 **R120**(120 trial 전량 무작위 · 수집 중 학습 0회 ·
#    오프라인 학습)으로 전환했다. **내일 수집 명령은 `scripts/s2_collect_sitea_r120.sh` 다.**
#    이 파일은 08-21 O100 세션 재현·이력 목적으로만 남긴다.
#
# Site-A O100 전용 수집 launcher (opt-in). 기존 s2_sac.sh 를 건드리지 않는다.
#
# 계약 (2026-08-21 확정, 코드에 박아 fail-closed):
#   x half-range 0.04 m / **y half-range 0.06 m** / mass ±2.0 kg
#   warmup_steps 32 (1~32 random, 33~100 online SAC)
#   ss_n_trials 100  ← 정확히 100 valid transition 에서 멈춘다 (08-21 세션은 120 으로 돌아
#                      수동 정지에 의존했다. 그 이탈을 여기서 막는다)
#   resume=false, 새 결과 경로
#
# ⚠ y 만 넓힌다. x 까지 0.06 이 되면 회귀다 — 08-10 실측에서 d_lateral_limit 4건이 전부
#   y>=+0.0508 이고 x축·음수쪽 실패는 0건이라 축·방향별 위험이 다르다.
# ⚠ 단위: 0.6 m 는 0.06 m 의 10배다. 노드가 SS_DELTA_XY_MAX=0.15 로 거부하지만
#   이 스크립트도 아래에서 한 번 더 막는다.
#
# 사용:
#   ⛔ 기본 실행 차단. 이력 재현 목적일 때만 --allow-deprecated-o100 을 명시한다:
#   bash scripts/s2_collect_sitea_online100.sh --allow-deprecated-o100 --check <세션명>
#   bash scripts/s2_collect_sitea_online100.sh --allow-deprecated-o100 <세션명> [추가 -p ...]
set -euo pipefail

X_HALF=0.04
Y_HALF=0.06
MASS_HALF=2.0
WARMUP=32
N_TRIALS=100
MAX_HALF=0.15          # 노드의 SS_DELTA_XY_MAX 와 같은 값. 어긋나면 아래에서 잡는다

# ── 폐기 계약 실행 차단 (2026-08-25, Codex 반려 20260824_194602 결함 4) ──────────
# 이전 판은 폐기 배너만 출력하고 정상 실행 경로로 계속 갔다. build 후 이 스크립트를 잘못
# 부르면 폐기된 100/32/online 계약이 **실제로 돌았다**. 이제 기본은 중단이고, 08-21 세션
# 재현 같은 이력 목적일 때만 `--allow-deprecated-o100` 로 명시 승인해야 열린다.
# `--check` 에도 같은 규칙이 적용된다 — 확인만 해도 폐기 계약을 정본처럼 보이게 하지 않는다.
ALLOW_DEPRECATED=0
ARGS=()
for a in "$@"; do
  if [ "$a" = "--allow-deprecated-o100" ]; then ALLOW_DEPRECATED=1; else ARGS+=("$a"); fi
done
set -- ${ARGS[@]+"${ARGS[@]}"}

if [ "$ALLOW_DEPRECATED" != "1" ]; then
  echo "════════════════════════════════════════════════════════" >&2
  echo " ⛔ 폐기된 계약: O100 (warmup 32 / 100 trial / online SAC)" >&2
  echo "    2026-08-24 사용자 결정으로 R120 으로 전환됐다." >&2
  echo "    수집 명령은 → scripts/s2_collect_sitea_r120.sh" >&2
  echo "════════════════════════════════════════════════════════" >&2
  echo "[FAIL] 폐기된 O100 계약은 기본 실행이 차단된다." >&2
  echo "       R120 수집:  bash scripts/s2_collect_sitea_r120.sh --check <세션명>" >&2
  echo "       08-21 이력 재현이 목적이라면 --allow-deprecated-o100 를 명시할 것." >&2
  exit 1
fi

CHECK=0
if [ "${1:-}" = "--check" ]; then CHECK=1; shift; fi
SESSION="${1:?세션명을 주세요 (예: sitea_4.0m_o100_20260822_v1)}"; shift || true

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WS=~/chamdog_ws
RESULTS="$WS/results/payload_rl_stationary/$SESSION"
fail() { echo "[FAIL] $*" >&2; exit 1; }

echo "════════════════════════════════════════════════════════"
echo " ⛔ 폐기된 계약: O100 (warmup 32 / 100 trial / online SAC)"
echo "    2026-08-24 사용자 결정으로 R120 으로 전환됐다."
echo "    내일 수집은 → scripts/s2_collect_sitea_r120.sh"
echo " Site-A O100 수집 계약 (이력·재현 전용)"
echo "   Δx     = ±$X_HALF m"
echo "   Δy     = ±$Y_HALF m      ← y 만 넓힘 (x 유지)"
echo "   Δmass  = ±$MASS_HALF kg"
echo "   warmup_steps = $WARMUP  (1~$WARMUP random / $((WARMUP+1))~$N_TRIALS policy)"
echo "   ss_n_trials  = $N_TRIALS  (정확히 $N_TRIALS 에서 정지)"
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
