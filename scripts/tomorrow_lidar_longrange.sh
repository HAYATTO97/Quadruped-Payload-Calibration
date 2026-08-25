#!/usr/bin/env bash
# B장소 실행 도우미. 검사/명령 출력만 하며 로봇을 자동으로 움직이지 않는다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
MODE="${1:---check}"
SELECTED="results/payload_rl/model_select/selected_hidden_20260813.txt"
CKPT_GLOB="/home/cv_test/chamdog_ws/results/payload_rl_stationary/offline_ckpts/*selected*_best.pt"

latest_ckpt() { compgen -G "$CKPT_GLOB" | xargs -r ls -1t | head -1; }

check_ready() {
  fail=0; H=""; hidden_ok=0
  echo "[이동 없음] B장소 readiness 검사"
  if [ -s "$SELECTED" ]; then
    H="$(tr -d '[:space:]' < "$SELECTED")"
    case "$H" in
      16|32|64|128|256) hidden_ok=1; echo "  PASS 선택 폭: $H";;
      *) echo "  FAIL 잘못된 선택 폭: $H"; fail=1;; esac
  else echo "  WAIT 선택 폭 파일 없음: $SELECTED"; fail=1; fi
  CKPT="$(latest_ckpt || true)"
  if [ "$hidden_ok" -eq 1 ] && [ -n "$CKPT" ] && [ -f "$CKPT.manifest.json" ]; then
    if python tools/verify_checkpoint_manifest.py --checkpoint "$CKPT" \
        --manifest "$CKPT.manifest.json" --hidden "$H"; then
      echo "  PASS checkpoint: $CKPT"
    else echo "  FAIL checkpoint manifest binding"; fail=1; fi
  else echo "  WAIT seed42 selected checkpoint/manifest 미완료"; fail=1; fi
  for f in scripts/s2_zed.sh scripts/s2_lidar_stop_test.sh \
           scripts/s2_eval_lidar_longrange.sh scripts/s2_eval_lidar_rcb.sh \
           scripts/_lidar_calibration.sh scripts/analyze_lidar_pilot.sh \
           scripts/replay_validation_foxglove.sh \
           tools/longrange_preflight.py tools/analyze_lidar_official.py \
           tools/join_marker_lidar.py scripts/run_lidar_notebook.sh; do
    [ -f "$f" ] && echo "  PASS $f" || { echo "  FAIL $f 없음"; fail=1; }
  done
  bash -n scripts/s2_zed.sh scripts/s2_lidar_stop_test.sh \
    scripts/s2_eval_lidar_longrange.sh scripts/s2_eval_lidar_rcb.sh \
    scripts/_lidar_calibration.sh scripts/analyze_lidar_pilot.sh \
    scripts/replay_validation_foxglove.sh
  if [ "$fail" -ne 0 ]; then
    echo "READY=NO — 학습 완료 전 공식 검증을 시작하지 않는다."
    return 1
  fi
  echo "READY=YES"
  echo "export EVAL_CKPT='$CKPT'"
}

print_commands() {
  cat <<'EOF'
내일 B장소 — 아래 블록을 순서대로 실행

[0] 이동 없음: 신경망/checkpoint 확인
  bash scripts/tomorrow_lidar_longrange.sh --check
  # 출력 마지막의 export EVAL_CKPT='실제경로' 한 줄을 그대로 복사해서 실행
  # 주의: <검사에서 ...> 같은 꺾쇠 placeholder를 셸에 입력하면 문법 오류가 난다.

[1] 이동 없음: ROS workspace 반영·빌드
  bash scripts/sync_to_ws.sh --apply --build
  source /home/cv_test/torch_env/bin/activate
  source /home/cv_test/chamdog_ws/install/setup.bash

[2] 터미널 A: ZED 카메라 (마커 검출에 필수)
  bash scripts/s2_zed.sh
  # 다른 터미널에서 5초간 수신률 확인(명령이 자동 종료됨)
  timeout 5 ros2 topic hz /zed/zed_node/rgb/image_rect_color

[3] 터미널 B: bash scripts/lidar_up.sh
  # 드라이버가 조용히 멎는다 (2026-08-14: 기동 5분 뒤 발행 중단, 프로세스는 생존).
  # 매 주행 직전 다른 터미널에서 클라우드가 실제로 오는지 확인할 것 — 0이면 재기동.
  timeout 8 ros2 topic hz /unilidar/cloud

[4] 터미널 C: bash scripts/lidar_room_up.sh --fit 337.6,67.6 --pick far --exclude auto --window 0.3 --max-shift-cond 5.0 --tag marker_matched_v1_bridge_4m
  # room node 는 클라우드가 --max-cloud-age(기본 0.5s) 넘게 끊기면 valid=0 을 낸다.
  # 로봇을 출발선에 **놓은 뒤** 기동해야 벽 기준이 그 자리에서 잡힌다.

[5] 이동 없음: 로봇을 4m 선에 둔 뒤
  source /home/cv_test/torch_env/bin/activate
  python tools/longrange_preflight.py 4.0

[6] 실제 이동: LiDAR 정지 확인 A 조건 4.0→1.5m 단발
  EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_lidar_stop_test.sh 4.0 1.5
  # 정지 권위=LiDAR, ZED 마커=정확도 비교 계측 전용
  # 기준선 5프레임→0.30m/s 정속→<1.5m zero→0.5초 endpoint
  # 출발 LiDAR heading 선 대비 최종 d_lat/heading과 마커 값을 모두 확인

[6a] 이동 없음: 위 출력의 SESSION_DIR와 marker_matched_v1 4m LiDAR CSV로 센서 비교
  bash scripts/analyze_lidar_pilot.sh /경로/lidar_stop_4.0m_세션 \
    /경로/lidar_room_*_marker_matched_v1_bridge_4m.csv

[7] Site-B 4m 브리지: A/B/C 균형 9회(공식 장거리 전 교정 블록)
  EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_eval_lidar_longrange.sh 4.0 1.5
  # 장착 yaw를 다시 추정하고 값을 고정한다.
  python tools/estimate_lidar_mount_yaw.py --session /브리지/세션 \
    --room /경로/lidar_room_*_marker_matched_v1_bridge_4m.csv \
    --output /브리지/세션/mount_yaw_calibration.json
  export LIDAR_CALIBRATION_MANIFEST=/브리지/세션/mount_yaw_calibration.json
  # 8m 런처는 위 JSON에서 yaw를 읽고 경로·SHA256·유효 trial 수를 manifest에 고정한다.

[8] room node 터미널 재기동
  bash scripts/lidar_room_up.sh --fit 337.6,67.6 --pick far --exclude auto --window 0.3 --max-shift-cond 5.0 --tag marker_matched_v1_8m
[8a] 이동 없음: 로봇을 8m 선에 둔 뒤
  python tools/longrange_preflight.py 8.0
[9] 실제 이동: LiDAR 정지 확인 A 조건 8.0→1.5m 단발
  EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_lidar_stop_test.sh 8.0 1.5
[9a] 이동 없음: 8m LiDAR 무결성 확인
  bash scripts/analyze_lidar_pilot.sh /경로/lidar_stop_8.0m_세션 \
    /경로/lidar_room_*_marker_matched_v1_8m.csv

[10] 공식 8m 검증: 같은 checkpoint/schedule, A/B/C 각 18회
  EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_eval_lidar_rcb.sh 8.0 1.5
  # 8m 재개도 LIDAR_SESSION_DIR=/기존/8m/session_dir 를 같은 방식으로 지정

[12] 이동 없음: 아래 세 명령을 4m 파일에 한 번, 8m 파일에 한 번 실행
  # 중단·재개했다면 각 옵션 뒤에 segment 파일을 시간순으로 모두 나열한다.
  python tools/join_marker_lidar.py \
    --marker /segment1/marker_frames.csv /segment2/marker_frames.csv \
    --lidar /segment1/lidar_room.csv /segment2/lidar_room.csv \
    --stats /segment1/training_stats.csv /segment2/training_stats.csv \
    --window 0.3 --require-endpoint-comparison \
    --out /경로/joined_trials.csv \
    --out-rows /경로/joined_lidar_rows.csv
  python tools/analyze_lidar_official.py \
    --manifest /세션/session_manifest.json \
    --stats /segment1/training_stats.csv /segment2/training_stats.csv \
    --events /segment1/sac_event.csv /segment2/sac_event.csv \
    --lidar /경로/joined_lidar_rows.csv \
    --target 1.5 --expected 54 \
    --output /경로/official_report.json
  bash scripts/run_lidar_notebook.sh

[13] 나중에 Foxglove 재생(실기 노드 종료 후)
  find results/payload_rl -type f -name metadata.yaml -printf '%h\n' | sort
  bash scripts/replay_validation_foxglove.sh /위에서/고른/rosbag_directory
  # 중단·재개로 bag이 나뉘었으면 시간순으로 여러 경로를 한 번에 지정
  bash scripts/replay_validation_foxglove.sh /경로/segment_1 /경로/segment_2
EOF
}

case "$MODE" in
  --check) check_ready ;;
  --commands) print_commands ;;
  *) echo "사용: $0 [--check|--commands]" >&2; exit 2 ;;
esac
