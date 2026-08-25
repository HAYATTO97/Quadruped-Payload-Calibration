#!/usr/bin/env bash
# PILOT ONLY: 8m급 LiDAR 정면벽 종료 A/B/C 9회 운영 점검.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "사용: EVAL_CKPT=<새_best.pt> bash scripts/s2_eval_lidar_longrange.sh START_M [STOP_M=1.5]" >&2
  exit 2
fi
START_M="$1"; STOP_M="${2:-1.5}"
source "$ROOT/scripts/_lidar_calibration.sh"
MOUNT_YAW="$(lidar_mount_yaw_for_start "$ROOT" "$START_M")"
python3 -c 'import sys; a,b=map(float,sys.argv[1:]); assert a>b and a-b>=1.0 and b>=1.0' \
  "$START_M" "$STOP_M" 2>/dev/null || exit 2
if [ -z "${EVAL_CKPT:-}" ] || [ ! -f "$EVAL_CKPT" ]; then
  echo "EVAL_CKPT에 2x2 선택 폭으로 새로 학습한 체크포인트를 지정할 것." >&2
  exit 1
fi
case "$(basename "$EVAL_CKPT")" in
  *full99_20260806*) echo "구 OOD 정책은 사용할 수 없다: $EVAL_CKPT" >&2; exit 1 ;;
esac

set +u
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"
TRAVEL=$(python3 -c 'import sys; print(float(sys.argv[1])-float(sys.argv[2]))' "$START_M" "$STOP_M")
TIMEOUT=$(python3 -c 'import sys; print(round(float(sys.argv[1])/0.3+10,1))' "$TRAVEL")
STAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="${LIDAR_SESSION_DIR:-$ROOT/results/payload_rl/lidar_bridge_${START_M}m_${STAMP}}"
mkdir -p "$SESSION_DIR"
# 각 조건이 각 위치에 한 번씩 오는 3블록 파일럿.
SCHED="A,B,C,B,C,A,C,A,B"

echo "=================================================================="
echo "[실제 이동][PILOT ONLY — 공식 결과 아님] LiDAR 장거리 A/B/C 9회"
echo "  ${START_M}m → ${STOP_M}m, schedule=$SCHED"
echo "  marker_matched_v1: 기준선 5프레임, 0.30m/s 정속, <${STOP_M}m, 0.5s endpoint"
echo "  mount yaw=${MOUNT_YAW}°"
echo "  calibration=${LIDAR_CALIBRATION_MANIFEST:-provisional_4m_only}"
echo "  ckpt=$EVAL_CKPT"
echo "  SESSION_DIR=$SESSION_DIR"
echo "  4m·8m A 단발 정지시험 PASS 후에만 진행할 것"
echo "=================================================================="

exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p results_dir:="$SESSION_DIR" -p enable_rosbag:=true \
  -p eval_mode:=true -p resume:=true -p auto_continue:=false -p rich_display:=false \
  -p eval_ckpt_path:="$EVAL_CKPT" \
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
  -p ss_eval_schedule:="$SCHED" -p ss_n_trials:=9 -p ss_warmup_trials:=0 \
  -p ss_eval_offsets_a:="[0.0, 0.0, 8.0]" \
  -p ss_eval_offsets_b:="[0.0, -0.02, 8.0]" \
  -p ss_forward_distance_source:=lidar_wall \
  -p ss_lidar_expected_start_m:="$START_M" \
  -p ss_lidar_stop_distance_m:="$STOP_M" \
  -p ss_lidar_control_profile:=marker_matched_v1 \
  -p ss_lidar_mount_yaw_deg:="$MOUNT_YAW" \
  -p ss_forward_lin_x:=0.3 \
  -p ss_walk_settle_sec:=1.0 -p ss_ref_refresh_min_frames:=5 \
  -p ss_lidar_stop_lead_m:=0.0 -p ss_lidar_stop_confirm_frames:=1 \
  -p ss_post_forward_settle_sec:=0.5 \
  -p ss_forward_distance_m:="$TRAVEL" -p ss_max_forward_sec:="$TIMEOUT"
