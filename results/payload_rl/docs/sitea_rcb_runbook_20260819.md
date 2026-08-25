# Site-A 4m Marker 공식 RCB 실행 명령

## 고정 계약

- 권위 센서: ZED2i AprilTag Marker. LiDAR는 공식 지표가 아니다.
- 물리 구성: 학습 데이터와 같이 L2 LiDAR를 장착하고 driver 모터를 켠다.
- B: Site-A GP 근거의 `[0.0, -0.04, 8.0]`.
- C: Site-A 100표본, seed 42, hidden 256 checkpoint.
- 공식 집계: warm-up 5회 제외, A/B/C 각 18개 성공 슬롯. 실패는 기록하지만 슬롯을 쓰지 않는다.
- 결과 경로: `~/chamdog_ws/results/payload_rl_stationary/eval_sitea_4.0m_20260819_official`.

## 0. 로봇 이동 전 산출물 검사

```bash
cd /home/cv_test/payload_rl_project
bash scripts/s2_eval_sitea_rcb.sh --check
```

`READY=YES`는 checkpoint/buffer/GP 해시 계약만 뜻한다. 아래 live ROS 점검을 대신하지 않는다.

## 1. 터미널별 기동

터미널 1 — LiDAR driver watchdog. `lidar_up.sh`를 따로 중복 실행하지 않는다.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/lidar_watchdog.sh
```

터미널 2 — ZED2i.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/s2_zed.sh
```

터미널 3 — Site-A LiDAR 참고 CSV. 공식 판정에는 쓰지 않는다. 마커 처리율이 떨어지면
이 room node만 종료하고 driver는 유지한다.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/lidar_room_up.sh --tag sitea_rcb_20260819
```

터미널 4 — Marker monitor. 메인 노드 전부터 띄워도 된다.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/s2_monitor.sh
```

## 2. ZED·Marker go/no-go

공통 ROS 환경을 명시한 별도 터미널에서 실행한다.

```bash
cd /home/cv_test/payload_rl_project
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/cv_test/.cyclonedds.xml

lsusb -t
ros2 topic info -v /zed/zed_node/rgb/image_rect_color
timeout 6 ros2 topic hz /zed/zed_node/rgb/image_rect_color
ros2 topic info -v /unilidar/cloud
timeout 6 ros2 topic hz /unilidar/cloud
python tools/marker_probe.py --seconds 10 --save
```

ZED는 USB 5000M, image와 cloud publisher는 각각 정확히 1개여야 한다. probe는 실제 4m
배치에서 AprilTag 검출과 최소 quiet zone 1셀 이상을 통과해야 한다.

## 3. 공식 RCB 메인

수집과 같은 config 정착값을 쓰기 위해 숫자 위치 인자는 생략한다.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/s2_eval_sitea_rcb.sh
```

메인 기동 직후, 아직 전진을 허용하기 전에 별도 터미널에서 확인한다.

```bash
source /home/cv_test/chamdog_ws/install/setup.bash
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/cv_test/.cyclonedds.xml

ros2 node list | sort | uniq -c
ros2 topic info -v /payload_rl/marker_state
ros2 service list | rg '^/set_param$'
pgrep -af 'ros2 bag record'
```

calibrator, Marker state publisher, ZED publisher, LiDAR driver, rosbag recorder는 의도한 것이
각각 정확히 1개여야 한다. rosbag이 없거나 중복이면 이동하지 않는다.

## 4. warm-up 5회 게이트

- 조건 순서: A, B, C, A, B. 공식 54슬롯에는 포함하지 않는다.
- B 화면값: `(0.000, -0.040, 8.0kg)`.
- C 예상 action: 대략 `dx=+0.028m, dy=-0.046m, dm=+0.47kg`.
- Marker 기준선은 walk 진입 후 유효 5프레임으로 확정돼야 한다.
- 각 trial 전 monitor의 검출 age, d≈4m, `|y|<0.3m`, `|yaw|<3°`를 확인한다.
- checkpoint 경로, action, set_param, rosbag 중 하나라도 다르면 `q`로 안전 종료한다.
- 실패 뒤 `WAIT_RETURN`에서는 원인 확인 전 `[f]`를 누르지 않는다.

warm-up 5회가 모두 정상일 때만 이어서 공식 성공 슬롯 54개를 수집한다.

## 5. 중단·재개

같은 결과 경로가 state를 소유하므로 동일 명령으로만 재개한다.

```bash
cd /home/cv_test/payload_rl_project
bash scripts/s2_eval_sitea_rcb.sh
```

기존 기본 경로의 `stationary_session_state.json`을 복사하거나 섞지 않는다. 재개 전에는
중복 calibrator와 orphan rosbag이 없는지 3절의 live 검사를 다시 수행한다.
