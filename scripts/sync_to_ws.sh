#!/usr/bin/env bash
# payload_rl_project(git 원본) → chamdog_ws/src/payload_rl(ROS 워크스페이스) 동기화.
#
# 왜 필요한가 — 두 곳이 심링크가 아니라 **별개 사본**이다. 2026-07-31 에 이것 때문에
# 워크스페이스가 6/12 코드에 머물러 있었고(RCB 재검증분·라이다 연동이 전부 누락),
# 증상은 "왜 새 기능이 안 보이지" 뿐이라 알아채기 어려웠다.
#
# 왜 심링크로 안 묶는가 — 워크스페이스에는 project 에 없는 것들이 있다
# (launch/sac*.launch.py 여러 개, config/sac_config.yaml, gps_*·analyze·trajectory_map·
# replay_marker_csv·marker_accuracy_eval·plot_offline). project 저장소는 정지 밴딧
# 실험용으로 의도적으로 정리된 상태라 그걸 다시 끌고 오면 정리가 무의미해진다.
# 그래서 **코드(payload_rl/*.py)와 정지 실험 config 만** 단방향으로 덮어쓴다.
#
# 사용:
#   bash scripts/sync_to_ws.sh          # 차이만 보여준다 (dry-run)
#   bash scripts/sync_to_ws.sh --apply  # 실제 복사
#   bash scripts/sync_to_ws.sh --apply --build   # 복사 + colcon build
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/payload_rl"
WS_SRC="$HOME/chamdog_ws/src/payload_rl"
APPLY=0; BUILD=0
for a in "$@"; do
  case "$a" in
    --apply) APPLY=1 ;;
    --build) BUILD=1 ;;
    *) echo "알 수 없는 인자: $a" >&2; exit 2 ;;
  esac
done

[ -d "$WS_SRC" ] || { echo "워크스페이스 없음: $WS_SRC" >&2; exit 1; }

# 단방향 동기화 대상. 워크스페이스 전용 파일은 여기 없으므로 건드리지 않는다.
FILES=()
while IFS= read -r f; do FILES+=("$f"); done < <(
  cd "$PROJ" && find payload_rl -maxdepth 1 -name "*.py" | sort)
FILES+=("config/sac_stationary_config.yaml")
# console_scripts(set_melon_load 등)와 package metadata도 함께 반영한다.
FILES+=("setup.py" "package.xml")

echo "── project → chamdog_ws/src/payload_rl ─────────────────────"
n_diff=0
for f in "${FILES[@]}"; do
  if [ ! -f "$WS_SRC/$f" ]; then
    echo "  [신규] $f"; n_diff=$((n_diff+1))
  elif ! cmp -s "$PROJ/$f" "$WS_SRC/$f"; then
    echo "  [변경] $f  ($(diff "$WS_SRC/$f" "$PROJ/$f" | grep -c '^[<>]')줄)"
    n_diff=$((n_diff+1))
  fi
done
[ "$n_diff" -eq 0 ] && echo "  차이 없음 — 이미 동기화됨"

# 역방향 확인: 워크스페이스에만 있는 코드가 생기면 알려 준다 (놓치면 오늘의 반복이다)
echo "── 워크스페이스에만 있는 모듈 (project 로 역이식이 필요할 수 있다) ──"
only=$(comm -23 \
  <(cd "$WS_SRC/payload_rl" && find . -maxdepth 1 -name "*.py" -printf "%f\n" | sort) \
  <(cd "$PROJ/payload_rl" && find . -maxdepth 1 -name "*.py" -printf "%f\n" | sort))
echo "${only:-  (없음)}" | sed 's/^/  /'

if [ "$APPLY" -eq 0 ]; then
  echo; echo "dry-run 입니다. 적용하려면 --apply"; exit 0
fi

for f in "${FILES[@]}"; do
  mkdir -p "$WS_SRC/$(dirname "$f")"
  cp -p "$PROJ/$f" "$WS_SRC/$f"
done
echo; echo "복사 완료 ($((${#FILES[@]}))개 파일)"

if [ "$BUILD" -eq 1 ]; then
  set +u; source /opt/ros/humble/setup.bash; set -u
  cd "$HOME/chamdog_ws"
  colcon build --packages-select payload_rl --symlink-install

  # shebang 을 env 기반으로 되돌린다. **이 단계를 빼면 노드가 안 뜬다.**
  # torch 는 ~/torch_env 에만 있는데, colcon 은 시스템 python(/usr/bin/python3)으로
  # 돌기 때문에 setuptools 가 `#!/usr/bin/python3` 를 박아 버린다. 그러면 venv 를
  # activate 한 셸에서 실행해도 시스템 python 이 잡혀 `PyTorch not found` 로 죽는다.
  # `env python3` 면 PATH 를 보므로 venv 가 활성된 셸에서 venv python 이 쓰인다.
  # (워크스페이스의 다른 패키지들은 torch 가 필요 없어 절대경로여도 무관하다.)
  n=0
  for f in "$HOME/chamdog_ws/install/payload_rl/lib/payload_rl/"*; do
    [ -f "$f" ] || continue
    if head -1 "$f" | grep -q '^#!/usr/bin/python3$'; then
      sed -i '1s|^#!/usr/bin/python3$|#!/usr/bin/env python3|' "$f"
      n=$((n+1))
    fi
  done
  echo "shebang env 기반으로 복원: ${n}개"
  echo "빌드 완료 — calibrator 를 재시작해야 새 코드가 적용된다"
  echo "실행 전 반드시: source ~/torch_env/bin/activate"
fi
