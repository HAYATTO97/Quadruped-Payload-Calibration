#!/usr/bin/env bash
# 4m/8m 단발 파일럿의 LiDAR·ZED 출발선 대비 종점 오차를 같은 trial로 비교한다.
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "사용: bash scripts/analyze_lidar_pilot.sh SESSION_DIR LIDAR_ROOM_CSV" >&2
  exit 2
fi
SESSION_DIR="$(realpath "$1")"
LIDAR_CSV="$(realpath "$2")"
[ -d "$SESSION_DIR" ] || { echo "세션 디렉터리 없음: $SESSION_DIR" >&2; exit 1; }
[ -f "$LIDAR_CSV" ] || { echo "LiDAR CSV 없음: $LIDAR_CSV" >&2; exit 1; }

latest_file() {
  find "$SESSION_DIR" -type f -name "$1" -printf '%T@ %p\n' \
    | sort -nr | head -1 | cut -d' ' -f2-
}

MARKER="$(latest_file 'marker_frames_*.csv')"
STATS="$(latest_file 'training_stats_*.csv')"
[ -n "$MARKER" ] || { echo "marker_frames CSV 없음: $SESSION_DIR" >&2; exit 1; }
[ -n "$STATS" ] || { echo "training_stats CSV 없음: $SESSION_DIR" >&2; exit 1; }

OUT_DIR="$SESSION_DIR/analysis"
mkdir -p "$OUT_DIR"
OUT_TRIALS="$OUT_DIR/pilot_marker_lidar_endpoint.csv"
OUT_ROWS="$OUT_DIR/pilot_lidar_rows.csv"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

python3 "$ROOT/tools/join_marker_lidar.py" \
  --marker "$MARKER" --lidar "$LIDAR_CSV" --stats "$STATS" \
  --window 0.3 --require-endpoint-comparison \
  --out "$OUT_TRIALS" --out-rows "$OUT_ROWS"

echo
echo "저장 완료: $OUT_TRIALS"
echo "확인 컬럼: m_dlat_end, m_heading_error_deg, l_dlat_end,"
echo "           l_heading_error_deg, l_x_end, endpoint_abs_*_diff"
echo "주의: m_departure_line_valid=0이면 최종 구간 마커 검출이 부족하므로"
echo "      LiDAR 정지 안전성은 별개로 보되 센서 비교 파일럿은 다시 확인할 것."
