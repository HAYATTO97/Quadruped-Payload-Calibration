# 세션 아티팩트(버퍼·체크포인트) 경로 유틸 — 수집(s2_sac)·평가(s2_eval_rcb)가 공유한다.
#
# 왜 필요한가 — sac_calibrator 는 로그를 세션마다 새 파일로 쓰지만
#   {results_dir}/YYYYMMDD/log/sac_{ts}.csv, .../stats/training_stats_{ts}.csv
# 버퍼와 체크포인트는 날짜 없는 고정 경로에 쓴다:
#   {results_dir}/buffer/replay_buffer.npz
#   {results_dir}/checkpoints/{latest,best,ep_NNNN}.pt, meta.json
# s2_sac.sh 는 resume:=false(fresh) 로 띄우므로 빈 버퍼에서 시작하고, 첫 체크포인트
# 저장(매 trial)에서 이전 세션 버퍼가 새 작은 버퍼로 교체된다. 06-12 에 실제로 났던
# 일이다 — 지금 buffer/replay_buffer.npz 는 1,154 B 고, 그날 수집한 14,193 B 는
# 손으로 buffer_session1_20260612/ 로 옮겨둔 덕에 남았다. 그 수동 절차를 여기로 옮겼다.
#
# 사용: source "$(dirname "$0")/_artifacts.sh"

# ── results_dir 결정 ────────────────────────────────────────────
# 노드와 같은 근거로 정한다: -p results_dir:= 인자가 있으면 그 값, 없으면 노드가 읽는
# params-file 의 값. 스크립트에 상수로 박으면 config 를 옮겼을 때 조용히 갈라지고,
# 그러면 "보관했다" 는 메시지만 뜬 채 엉뚱한 폴더를 뒤지게 된다.
#
# 사용: artifacts_results_dir <params-file> [노드에 넘길 나머지 인자...]
artifacts_results_dir() {
  local cfg="$1"; shift
  local base="" a
  for a in "$@"; do
    case "$a" in
      results_dir:=*) base="${a#results_dir:=}" ;;
    esac
  done
  if [ -z "$base" ]; then
    if [ ! -f "$cfg" ]; then
      echo "params-file 을 못 찾았다: $cfg" >&2
      return 1
    fi
    base=$(sed -n 's/^[[:space:]]*results_dir:[[:space:]]*//p' "$cfg" | head -1)
    base="${base%%[[:space:]]}"
    base="${base%\"}"; base="${base#\"}"
    base="${base%\'}"; base="${base#\'}"
  fi
  if [ -z "$base" ]; then
    echo "params-file 에서 results_dir 을 못 읽었다: $cfg" >&2
    return 1
  fi
  echo "${base/#\~/$HOME}"
}

# ── 보관 ────────────────────────────────────────────────────────
# buffer/ 와 checkpoints/ 를 날짜 붙여 옮긴다. 노드가 기동하면서 빈 폴더를 다시 만든다.
# 옮기는 것(mv)이지 지우는 게 아니다. 목적지가 이미 있으면 덮지 않고 멈춘다.
#
# 사용: artifacts_archive <results_dir> [YYYYMMDD_HHMMSS]
artifacts_archive() {
  local base="$1"
  local stamp="${2:-$(date +%Y%m%d_%H%M%S)}"
  local d src dst n
  for d in buffer checkpoints; do
    src="$base/$d"
    [ -d "$src" ] || continue
    # 빈 폴더는 옮길 게 없다 (직전 세션이 아무것도 안 남긴 경우)
    [ -n "$(ls -A "$src" 2>/dev/null)" ] || continue
    dst="${src}_${stamp}"
    if [ -e "$dst" ]; then
      echo "보관 경로가 이미 있다: $dst — 덮어쓰지 않고 멈춘다." >&2
      return 1
    fi
    mv "$src" "$dst"
    n=$(ls -A "$dst" | wc -l)
    echo "[보관] $d/ → $(basename "$dst")/  ($n 개)"
  done
}

# ── 가장 최근 보관본 찾기 ───────────────────────────────────────
# 이름의 stamp 로 정렬한다 (mtime 아님). 복원은 cp 로 하고 보관은 mv 로 하는데, cp 를 거치면
# 폴더 mtime 이 '복사한 시각' 이 돼서 보관 순서와 어긋난다. 이름의 YYYYMMDD_HHMMSS 는
# 접두사가 같아 사전순 = 시간순이라 그런 문제가 없다.
# stamp 형식이 아닌 이름(buffer_session1_20260612 처럼 손으로 만든 것)만 있으면 mtime 으로
# 넘어간다 — 그런 이름은 사전순이 시간순과 무관하기 때문이다.
#
# 사용: _artifacts_newest_archive <results_dir> <buffer|checkpoints>
_artifacts_newest_archive() {
  local base="$1" kind="$2" d
  # `ls` 는 매치가 없으면 non-zero 로 끝난다. set -e + pipefail 아래서는 명령 치환
  # 자체가 스크립트를 죽이므로 || true 로 막는다.
  d=$(ls -d "$base"/${kind}_[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9] \
        2>/dev/null | sort | tail -1 || true)
  [ -n "$d" ] || d=$(ls -dt "$base"/${kind}_* 2>/dev/null | head -1 || true)
  [ -n "$d" ] || return 1
  echo "$d"
}

# ── 복원 (이어서 학습) ──────────────────────────────────────────
# 보관해 둔 폴더를 buffer/·checkpoints/ 로 되돌린다 (mv 가 아니라 cp — 보관본은 남긴다).
# resume:=true 로 이어서 돌릴 때 쓴다.
#
# 왜 옮기지 않고 복사하나 — 노드는 매 체크포인트마다 replay_buffer.npz 를 통째로 다시 쓴다.
# 보관본 없이 제자리에서 이어 쓰면 그 파일이 유일한 사본이라, 세션 도중 죽으면 이어받으려던
# 데이터까지 같이 잃는다. 보관본을 남겨두면 세션 시작 시점으로 언제든 되돌아갈 수 있다.
#
# 사용: artifacts_restore <results_dir> [stamp]
#   stamp 를 주면 그 보관본에서, 없으면 가장 최근 보관본에서 복원한다.
artifacts_restore() {
  local base="$1" stamp="${2:-}"
  local d src n found=0
  for d in buffer checkpoints; do
    src=""
    if [ -n "$stamp" ] && [ -d "$base/${d}_${stamp}" ]; then
      src="$base/${d}_${stamp}"
    else
      # 방금 보관한 게 없으면(직전 세션이 비었던 경우) 마지막 날짜 보관본으로 간다.
      src=$(_artifacts_newest_archive "$base" "$d" || true)
    fi
    [ -n "$src" ] && [ -d "$src" ] || continue
    [ -n "$(ls -A "$src" 2>/dev/null)" ] || continue
    mkdir -p "$base/$d"
    cp -a "$src"/. "$base/$d"/
    n=$(ls -A "$base/$d" | wc -l)
    echo "[복원] $(basename "$src")/ → $d/  ($n 개)"
    found=1
  done
  if [ "$found" = "0" ]; then
    echo "이어받을 보관본이 없다: $base/{buffer,checkpoints}_*" >&2
    echo "  그냥 새로 시작하려면 -p resume:=true 를 빼고 실행할 것." >&2
    return 1
  fi
}

# ── 최신 평가 체크포인트 ────────────────────────────────────────
# offline 학습(payload_rl.train)이 내놓은 최신 ckpt. val 기준 최적인 *_best.pt 를 먼저
# 보고, 없으면 마지막 스텝 ckpt 를 쓴다.
# mtime 기준이다 — 파일명이 {tag}_{ts}.pt 라 이름순은 tag 순(clean82 < dirty99)이지
# 시간순이 아니다.
#
# 사용: artifacts_latest_ckpt <results_dir>
artifacts_latest_ckpt() {
  local base="$1" f
  # || true — 매치가 없으면 ls 가 non-zero 로 끝나고, set -e + pipefail 아래서는
  # 명령 치환 자체가 스크립트를 죽인다 (빈 값으로 넘어가지 않는다).
  f=$(ls -t "$base"/offline_ckpts/*_best.pt 2>/dev/null | head -1 || true)
  [ -n "$f" ] || f=$(ls -t "$base"/offline_ckpts/*.pt 2>/dev/null | head -1 || true)
  [ -n "$f" ] || return 1
  echo "$f"
}
