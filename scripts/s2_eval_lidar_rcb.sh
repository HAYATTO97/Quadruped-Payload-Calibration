#!/usr/bin/env bash
# 공식 고정 페이로드 LiDAR RCB: 4m/8m 모두 동일한 18블록×A/B/C.
set -euo pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "사용: EVAL_CKPT=<seed42_best.pt> bash scripts/s2_eval_lidar_rcb.sh START_M [STOP_M=1.5]" >&2
  exit 2
fi
START_M="$1"; STOP_M="${2:-1.5}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/_lidar_calibration.sh"
CALIBRATION_MANIFEST="${LIDAR_CALIBRATION_MANIFEST:-}"
python3 -c 'import sys; a,b=map(float,sys.argv[1:]); assert a>b and a-b>=1 and b>=1' \
  "$START_M" "$STOP_M" 2>/dev/null || { echo "안전하지 않은 거리" >&2; exit 2; }
MOUNT_YAW="$(lidar_mount_yaw_for_start "$ROOT" "$START_M")"
: "${EVAL_CKPT:?EVAL_CKPT를 명시할 것}"
[ -f "$EVAL_CKPT" ] || { echo "체크포인트 없음: $EVAL_CKPT" >&2; exit 1; }
CKPT_MANIFEST="$EVAL_CKPT.manifest.json"
[ -f "$CKPT_MANIFEST" ] || { echo "체크포인트 manifest 없음: $CKPT_MANIFEST" >&2; exit 1; }

SELECTED_FILE="$ROOT/results/payload_rl/model_select/selected_hidden_20260813.txt"
[ -s "$SELECTED_FILE" ] || { echo "선택 폭 파일 없음: $SELECTED_FILE" >&2; exit 1; }
SELECTED_HIDDEN="$(tr -d '[:space:]' < "$SELECTED_FILE")"
python3 "$ROOT/tools/verify_checkpoint_manifest.py" --checkpoint "$EVAL_CKPT" \
  --manifest "$CKPT_MANIFEST" --hidden "$SELECTED_HIDDEN"
STAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="${LIDAR_SESSION_DIR:-$ROOT/results/payload_rl/eval_lidar_${START_M}m_${STAMP}}"
mkdir -p "$SESSION_DIR"
SESSION_MANIFEST="$SESSION_DIR/session_manifest.json"
if [ ! -f "$SESSION_MANIFEST" ]; then
  MANIFEST_ARGS=(--start "$START_M" --stop "$STOP_M" --mount-yaw "$MOUNT_YAW"
    --checkpoint-manifest "$CKPT_MANIFEST" --output "$SESSION_MANIFEST")
  if [ -n "$CALIBRATION_MANIFEST" ]; then
    MANIFEST_ARGS+=(--calibration-manifest "$CALIBRATION_MANIFEST")
  fi
  python3 "$ROOT/tools/make_lidar_session_manifest.py" "${MANIFEST_ARGS[@]}"
else
  PYTHONPATH="$ROOT/tools" python3 - "$SESSION_MANIFEST" "$START_M" "$STOP_M" "$EVAL_CKPT" "$MOUNT_YAW" "$CALIBRATION_MANIFEST" <<'PY'
import hashlib,json,os,sys
from make_lidar_session_manifest import CANONICAL
p,start,stop,ckpt,mount_yaw,calibration_path=sys.argv[1:]
m=json.load(open(p,encoding='utf-8'))
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
assert m['start_m']==float(start) and m['stop_m']==float(stop), 'session distance mismatch'
assert m.get('schema')=='payload_rl.lidar_rcb_session.v2', 'legacy LiDAR session cannot resume as official data'
assert m.get('protocol')=='marker_matched_v1', 'session protocol mismatch'
assert m.get('lateral_coordinate')=='reference_normal_cartesian_v1', 'session lateral-coordinate mismatch'
assert m.get('thresholds',{}).get('wall_normal_condition_max')==5.0, 'session wall-normal condition threshold mismatch'
assert m.get('calibration',{}).get('mount_yaw_deg')==float(mount_yaw), 'session mount-yaw mismatch'
if float(start)>=8.0:
 assert calibration_path and os.path.isfile(calibration_path), '8m calibration manifest missing'
 cal=m.get('calibration',{})
 assert cal.get('source')=='site_b_4m_bridge', '8m calibration source mismatch'
 assert cal.get('must_revalidate_at_site_b_4m_bridge') is False, '8m calibration incomplete'
 assert os.path.realpath(cal.get('manifest_path',''))==os.path.realpath(calibration_path), 'calibration path mismatch'
 assert cal.get('manifest_sha256')==sha(calibration_path), 'calibration hash mismatch'
bound=m['checkpoint']['checkpoint']
assert os.path.realpath(bound['path'])==os.path.realpath(ckpt), 'session checkpoint path mismatch'
assert bound['sha256']==sha(ckpt), 'session checkpoint hash mismatch'
assert m['schedule']==CANONICAL, 'session canonical schedule mismatch'
print('PASS existing session manifest matches requested resume')
PY
fi

set +u
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"
SCHED="B,A,C,B,A,C,B,C,A,B,A,C,C,A,B,A,C,B,B,C,A,A,C,B,C,A,B,C,B,A,C,B,A,B,C,A,C,B,A,A,B,C,C,A,B,A,B,C,A,B,C,A,C,B"
TRAVEL="$(python3 -c 'import sys; print(float(sys.argv[1])-float(sys.argv[2]))' "$START_M" "$STOP_M")"
TIMEOUT="$(python3 -c 'import sys; print(round(float(sys.argv[1])/0.3+10,1))' "$TRAVEL")"

echo "[실제 이동] 공식 LiDAR RCB ${START_M}m→${STOP_M}m"
echo "  분석 trial 54 (A/B/C 각 18), warm-up 5 (A/B/C/A/B)"
echo "  A=[0,0,8], B=[0,-0.02,8], C=seed42 frozen SAC"
echo "  LiDAR: walk 정착 1s + 기준선 5프레임, 0.30m/s 정속"
echo "  정지: 센서 거리 <${STOP_M}m 단일 임계 → zero Twist → 0.5s endpoint"
echo "  mount yaw=${MOUNT_YAW}°"
echo "  calibration=${CALIBRATION_MANIFEST:-provisional_4m_only}"
echo "  최종 PASS: 거리 1.0~2.0m + 출발선 대비 d_lat/heading 기록"
echo "  ZED 마커: 정지 권위가 아닌 동시 비교 계측"
echo "  manifest=$SESSION_MANIFEST"

exec ros2 run payload_rl sac_calibrator --ros-args \
  --params-file "$CFG" \
  -p mode:=stationary -p lateral_source:=marker -p enable_marker:=true \
  -p results_dir:="$SESSION_DIR" \
  -p enable_rosbag:=true \
  -p eval_mode:=true -p resume:=true -p auto_continue:=false -p rich_display:=false \
  -p eval_ckpt_path:="$EVAL_CKPT" \
  -p init_offset_x:=0.0 -p init_offset_y:=0.0 -p payload_mass:=8.0 \
  -p ss_eval_schedule:="$SCHED" -p ss_n_trials:=90 -p ss_warmup_trials:=5 \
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
  -p ss_lidar_wall_rms_confirm_frames:=3 \
  -p ss_lidar_final_min_distance_m:=1.0 \
  -p ss_lidar_final_max_distance_m:=2.0 \
  -p ss_forward_distance_m:="$TRAVEL" -p ss_max_forward_sec:="$TIMEOUT"
