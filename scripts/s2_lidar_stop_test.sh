#!/usr/bin/env bash
# LiDAR 정면벽 자동정지 단발 시험: START_M 지점 → STOP_M(기본 1.5m).
# 실제 로봇이 움직인다. 기동 뒤에도 [f]/Enter를 눌러야 한 번만 출발한다.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "사용: EVAL_CKPT=<ckpt> bash scripts/s2_lidar_stop_test.sh START_M [STOP_M=1.5]" >&2
  exit 2
fi
START_M="$1"; STOP_M="${2:-1.5}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_lidar_calibration.sh"
MOUNT_YAW="$(lidar_mount_yaw_for_start "$ROOT" "$START_M")"
python3 -c 'import sys; a,b=map(float,sys.argv[1:]); assert a>b and a-b>=1.0 and b>=1.0' \
  "$START_M" "$STOP_M" 2>/dev/null || {
    echo "거리 오류: START_M은 STOP_M보다 최소 1m 커야 하고 STOP_M>=1.0 이어야 한다." >&2
    exit 2
  }

source "$(dirname "$0")/_artifacts.sh"
set +u
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"

CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"
BASE="$(artifacts_results_dir "$CFG")"
CKPT="${EVAL_CKPT:-$(artifacts_latest_ckpt "$BASE" || true)}"
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "eval_mode 초기화용 체크포인트가 없다. EVAL_CKPT=<경로>를 지정할 것." >&2
  exit 1
fi
TRAVEL=$(python3 -c 'import sys; print(float(sys.argv[1])-float(sys.argv[2]))' "$START_M" "$STOP_M")
TIMEOUT=$(python3 -c 'import sys; print(round(float(sys.argv[1])/0.3+10,1))' "$TRAVEL")
STAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="${LIDAR_SESSION_DIR:-$ROOT/results/payload_rl/lidar_stop_${START_M}m_${STAMP}}"
mkdir -p "$SESSION_DIR"

echo "=================================================================="
echo "[실제 이동] LiDAR 정면벽 정지 단발시험"
echo "  출발 ${START_M}m → 제어 목표 ${STOP_M}m, 예상 이동 ${TRAVEL}m"
echo "  제어: walk 정착 1s + 기준선 5프레임 → 0.30m/s 정속"
echo "  정지 확인: 센서 거리 <${STOP_M}m 단일 임계 → zero Twist → 0.5s endpoint"
echo "  mount yaw=${MOUNT_YAW}°"
echo "  calibration=${LIDAR_CALIBRATION_MANIFEST:-provisional_4m_only}"
echo "  PASS 안전대역: 최종 벽거리 1.0~2.0m (1.5m는 제어 목표)"
echo "  결과: 출발 LiDAR heading 선 대비 최종 d_lat·heading 오차 기록"
echo "  ZED 마커: LiDAR 정확도 비교 로그 전용 — 정지 판단에는 사용하지 않음"
echo "  조건 A=(0,0,8kg), 신경망 행동/학습/학습버퍼 기록 없음"
echo "  LiDAR invalid·벽전환·|d_lat|>0.5m·전도 시 즉시 정지"
echo "  노드가 뜬 뒤 거리와 epoch를 확인하고 [f]/Enter를 눌러야 출발"
echo "  SESSION_DIR=$SESSION_DIR"
echo "=================================================================="

exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p results_dir:="$SESSION_DIR" -p enable_rosbag:=true \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p eval_mode:=true -p resume:=true -p auto_continue:=false -p rich_display:=false \
  -p eval_ckpt_path:="$CKPT" \
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
  -p ss_eval_condition:=A -p ss_n_trials:=1 -p ss_warmup_trials:=0 \
  -p ss_forward_distance_source:=lidar_wall \
  -p ss_lidar_expected_start_m:="$START_M" \
  -p ss_lidar_stop_distance_m:="$STOP_M" \
  -p ss_lidar_control_profile:=marker_matched_v1 \
  -p ss_lidar_mount_yaw_deg:="$MOUNT_YAW" \
  -p ss_forward_lin_x:=0.3 \
  -p ss_walk_settle_sec:=1.0 -p ss_ref_refresh_min_frames:=5 \
  -p ss_lidar_stop_lead_m:=0.0 -p ss_lidar_stop_confirm_frames:=1 \
  -p ss_post_forward_settle_sec:=0.5 \
  -p ss_lidar_wall_rms_confirm_frames:=3 \
  -p ss_lidar_final_min_distance_m:=1.0 \
  -p ss_lidar_final_max_distance_m:=2.0 \
  -p ss_forward_distance_m:="$TRAVEL" -p ss_max_forward_sec:="$TIMEOUT"
