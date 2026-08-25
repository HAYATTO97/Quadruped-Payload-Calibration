# 2026-08-14 B장소 LiDAR 4 m·8 m 검증 일정

readiness는 `bash scripts/tomorrow_lidar_longrange.sh --check`, 전체 명령은
`bash scripts/tomorrow_lidar_longrange.sh --commands`로 확인한다. 이 안내
스크립트 자체는 로봇을 움직이지 않는다.

## 순서와 게이트

1. 밤사이 `bandit_2x2` 완료 여부를 확인하고 SAC-35D hidden 폭을 확정한다.
2. 기존 B장소 정상 버퍼 101개로 선택 폭의 정책을 재학습한다. 새 수집은 하지 않는다.
3. 새 체크포인트가 구조와 action scale을 정상 로드하는지 확인한다.
4. 새 코드를 ROS workspace에 동기화·빌드한다.
5. ZED를 켜고 `/zed/zed_node/rgb/image_rect_color` 수신률을 확인한다. 마커 기준선과
   LiDAR–마커 대조에 필수이므로 ZED가 없으면 검증을 시작하지 않는다.
6. LiDAR 드라이버와 room node를 켠다.
7. 4 m 출발선 preflight PASS 후 A 조건 4→1.5 m 정지시험 1회.
8. 0.30 m/s로 출발해 2.5 m에서 0.10 m/s로 감속하고, 서로 다른 LiDAR 표본
   3개가 1.7 m 이하이면 zero Twist를 요청한다. 이후 최소 3초간 정착을 관찰한다.
9. 최종 거리 1.0~2.0 m, 마지막 1초 거리 span 0.06 m 이하, 유효율 90% 이상,
   벽 RMS 중앙값 5 cm 이하일 때만 진행한다. 1.5 m는 제어 목표이며 정확한 도착
   성공 허용오차가 아니다.
10. 8 m 출발선에서 같은 preflight와 A 조건 8→1.5 m 정지시험을 반복한다.
   4 m와 동일한 안전거리·안정성·유효율·벽 RMS 기준을 적용하며 FAIL이면
   공식 4 m/8 m 세션을 모두 시작하지 않는다.
11. 두 정지시험이 모두 PASS면 새 정책으로 기존 4 m 공식 A/B/C RCB 재검증을 한다.
12. 같은 checkpoint와 schedule로 8 m 공식 A/B/C RCB 54회를 수행한다.
13. LiDAR CSV와 마커 로그를 stats에 저장된 실제 정착 판정 시각 직전의 동일한
   1초 창으로 조인해 다음을
   함께 분석한다.
   - 출발 시 LiDAR heading 기준선 대비 최종 `d_lat`와 heading 변화
   - 마커 기준선 대비 최종 `d_lateral`와 heading 변화
   - 두 센서의 종점 오차 크기 차이와 전체 이동 중 일치도
   `--require-endpoint-comparison`을 사용하므로 어느 센서든 출발·종점 raw pose가
   2개 미만이면 분석 명령이 실패하며 공식 결과로 진행하지 않는다.

출발선 시각은 trial 준비 시작이 아니라 실제 첫 forward Twist 직전의 wall-clock으로,
종점은 LiDAR 정착 PASS를 확정한 시각으로 stats에 기록한다. 두 시각이 없는 구형 로그나
ZED가 종점 전에 끊긴 trial은 공식 센서 비교에서 FAIL한다. LiDAR heading은 장착 절대각이
아니라 기준 epoch 대비 `yaw_delta`를 사용한다. `longrange_preflight.py`가 v3 state를
받지 못하면 이동하지 않는다.

## 제외 파일럿 기록

- 2026-08-14 11:36의 4 m 주행은 단일 RMS 표본으로 조기 중단된 구형 braking
  파일럿이므로 공식 결과에서 제외한다.
- 2026-08-14 11:39의 8 m 주행은 중복 poll이 stop-confirm 표본으로 집계되고 정착 후
  최종 pose를 기록하지 않은 구형 braking 파일럿이므로 공식 결과에서 제외한다.
- 2026-08-14 14:07의 4 m `brake_v3` 파일럿(`lidar_stop_4.0m_20260814_140751`)은
  LiDAR 드라이버 동결 중에 주행했으므로 제외한다. 아래 "센서 동결" 참조.
- 수정 후 `brake_v3_4m`, `brake_v3_8m` 파일럿이 모두 PASS하기 전에는 공식 RCB를
  시작하지 않는다.

## 센서 동결 — 2026-08-14 실기 결함과 대응

`/unilidar/cloud`가 14:07:21에 멈췄지만 드라이버 프로세스는 살아 있었고, `lidar_room_node`는
버려지지 않은 `_buf`의 옛 점군을 계속 재피팅해 `valid=1`, `dist0=4.33 m`를 5 Hz로 발행했다.
하류 신선도 검사는 **state 수신 시각** 기준이라 전부 통과했고, 얼어붙은 거리는 1.7 m 정지
문턱에 닿지 못해 로봇이 `ss_max_forward_sec=18.3`까지 벽으로 전진했다. 감속(`SS_LIDAR_SLOW`)도
정지(`SS_LIDAR_STOP`)도 기록되지 않았다.

동결이 위험한 이유는 값이 없어서가 아니라 **품질 지표를 모두 만점으로 만들기 때문**이다.
그 창의 preflight는 `valid=100%`, `x_sd=0.000000`, `max_gap` 정상이었다. 정착 판정도 같은
함정을 갖는다 — 동결이면 span 0.00 m로 가장 완벽한 PASS가 된다.

대응 (2026-08-14 적용, 실측 CSV 재생으로 검증):

- `lidar_room_node --max-cloud-age`(기본 0.5 s): 마지막 클라우드 **도착 시각**이 늙으면
  `valid=0`을 발행하고 CSV에도 남긴다. 헤더 stamp가 아니라 도착 시각을 쓴다.
- `LidarWallGuard` / `LidarSettleMonitor`: 측정값(x, d_lat, yaw, rms 앞·옆)이 비트 단위로
  같은 프레임이 `ss_lidar_frozen_confirm_frames`(기본 5, ≈1 s) 연속되면 `lidar_frozen` /
  `settle_lidar_frozen`으로 중단·실패 처리한다.
- `qualify()`: 같은 조건에서 `sensor_frozen`으로 FAIL하고 `max_frozen_run`을 보고한다.
  `longrange_preflight.py` 출력에 최장 동일값 연속 길이가 함께 찍힌다.

판정 근거 — 살아 있는 fit은 정지 상태에서도 매 프레임 흔들린다. 08-14 실측에서 드라이버가
살아 있던 구간은 1345 프레임 중 1340 프레임이 직전과 다른 값이었고(최장 동일 연속 0),
동결 구간은 17 프레임 연속 동일이었다. 5 프레임 문턱은 이 둘 사이에 넉넉히 놓인다.

재생 검증: 14:08 주행 로그를 수정된 guard에 그대로 넣으면 전진 1.00 s 시점에
`lidar_frozen`으로 중단된다 (실제 로봇은 18.35 s까지 갔다).

**남은 문제** — 드라이버가 왜 멎는지는 아직 모른다. 14:02 기동 → 14:07 정지(약 5분),
네트워크는 정상(ping 0.65 ms)이었고 재기동으로 즉시 복구(7.6 Hz)했다. 주행 직전마다
`timeout 8 ros2 topic hz /unilidar/cloud`로 실제 수신을 확인한다.

## 분석 기준 (2026-08-14 확정 — 데이터가 나오기 전에 고정한다)

사후에 기준을 고르면 선택 편향이 된다. 4 m 세션 진행 중에 아래를 확정했다.

1. **주 지표 = 0.3 m/s 등속 구간의 드리프트 기울기(cm/m).** 감속·정착 구간은 "정지
   성능"으로 분리 보고한다. 감속 구간은 절대 길이(0.8 m)가 두 거리에서 같지만 경로에서
   차지하는 비율이 다르다(4 m 29% vs 8 m 13%). 같은 trial 안에서 짝지어 재보니 0.1 m/s
   구간이 0.3 m/s 구간보다 평균 4.2 cm/m 덜 휜다(n=12). 그대로 평균하면 거리와 무관한
   이유로 4 m↔8 m 가 달라진다. 등속 구간만 쓰면 두 거리가 같은 속도·같은 보행 상태에서
   비교되고 차이는 경로 길이만 남는다 — 원래 재려던 것이 그것이다.

2. **폐기는 성질로 가른다.** 버리는 것은 **측정 무효**뿐이다: 센서 동결, 벽 오적합(RMS),
   기준 epoch 변경, 거리 점프, 마커 프레임 부족. `lidar_dlat_limit`,
   `lidar_final_distance_unsafe`, `lidar_settle_timeout` 은 **로봇 성능 결과**이며 등속
   구간이 유효하면 분석에 포함한다. 안전상 주행을 멈추는 것과 데이터를 지우는 것은 별개다
   — 현행 게이트는 조건 C 의 최악 trial 만 골라 지운다(폐기된 C 의 라이다 종점은
   −69 ~ −91 cm, 성공분은 −36 cm).

3. **조건별 안전 중단율을 1차 결과로 보고한다.** "정책이 절반 가까이 안전 한계를 넘거나
   정지에 실패한다"는 종점 평균보다 강한 결과다.

4. **4 m·8 m 최종 보고는 같은 장착각으로 사후 재계산한다** (아래 절 참조).

5. 마커 값은 stats 가 아니라 `join_marker_lidar.py` 로 뽑는다. stats 의 `d_lat_*` 는
   LiDAR 경로에서 **라이다 값**이 들어간다(`ref_n_frames=0` 하드코딩). 또한 **두 센서의
   횡방향 부호가 반대**이므로 비교 전에 정합해야 한다.

## 정지 방식 — 왜 2단 감속인가 (2026-08-14 실측 근거)

코스트(zero Twist 이후 미끄러짐)는 속도가 아니라 **보행 주기**가 지배한다. 0.3 m/s
등속 정지는 0.459 m, 0.1 m/s 감속 정지는 평균 0.372 m 로 속도를 3배 줄여도 9 cm 밖에
줄지 않으며 둘 다 정지까지 2.7~3 초다.

그럼에도 감속을 유지하는 이유는 **꼬리** 때문이다. 조건별 코스트(n=36):

    A 0.375 (최대 0.417) / B 0.339 (최대 0.441) / C 0.409 (최대 0.952)

0.6 m 를 넘은 3건은 전부 조건 C 이고 전부 `offset_x` 가 음수(−0.034 ~ −0.061)다.
정책이 지시한 페이로드 전후 이동이 정지 거리를 바꾼다. C 는 **감속을 하고도 0.95 m**
미끄러져 벽 0.66 m 까지 갔다. 감속을 빼면 그 꼬리에서 벽에 닿는다.

벽거리 트리거 자체는 정밀하다 — 정지 명령 지점 산포 ±0.06 m(1.52~1.65 m). 폐기가 나오는
것은 트리거 결함이 아니라 C 의 코스트가 물리적으로 튀기 때문이다.

## 시도 상한 — 세션이 54칸을 못 채우고 닫힐 수 있다

`_begin_next_trial` 은 `trial_idx >= ss_n_trials`(기본 90)를 **스케줄 검사보다 먼저**
확인하고 세션을 닫는다. 실패 trial 은 스케줄 칸을 소비하지 않으므로, 특정 조건의 실패율이
높으면 90회를 먼저 소진한다. 그러면 `done=True` 로 닫히고 `load_session_state` 가 done
세션을 복원하지 않아 **재개도 불가능**하다.

상한을 올릴 때는 `ss_n_trials` 파라미터만 바꾸면 안 된다 — 재개 시 상태 JSON 의
`session_trials` 가 복원되어 덮어쓴다. 상태 파일도 함께 고쳐야 한다.

## 출발선 정의와 장착각 — 8 m 의 선행 조건

LiDAR 종점 지표의 기준선은 "출발점을 지나 **출발 heading**을 따르는 직선"이다.
2026-08-14 14:37 주행에서 이 기준선이 실제로는 **벽과 평행한 선**이었음이 드러났다.
회전에 쓰던 `yaw_delta`는 기준 epoch 이후의 회전량이라 출발 시 구조적으로 0 근처이기
때문이다(기준을 출발 자세에서 잡으므로 실측 0.34°).

로봇을 벽에 5.3° 틀어 놓고 출발하면 똑바로 걸어도 9.3 cm/m의 가짜 드리프트가 생긴다.
같은 trial에 마커와 동일 규칙(마지막 0.25 m 평균)을 적용한 결과:

| 기준선 | 마커와의 차이 |
|---|---|
| 벽 축 (수정 전) | RMS 14.07 cm, 최대 24.2 cm |
| 출발 heading (수정 후) | RMS 2.02 cm, 최대 3.9 cm |

전진 축은 두 센서가 3.03 m로 1.4 cm 이내 일치했다. **센서는 정상이고 기준선 정의가
틀린 것이었다.**

런타임 해법은 `/lidar_room/state`의 인덱스 4(`yaw_room`)다. `yaw_room = -180 - ang0`가
08-14 다섯 세션에서 ±0.2°로 성립하고, 센서 프레임이 로봇에 고정돼 있으므로 이 값이
로봇과 벽 사이의 각을 담는다. 배열 layout 변경 없이

    theta = -(180 - ss_lidar_mount_yaw_deg) - yaw_room

로 출발선 각을 얻는다. 이 각은 **출발 순간 한 번만** 정한다 — 주행 중 다시 잡으면
기준선이 로봇을 따라 휘어 편차가 항상 0으로 보인다.

`ss_lidar_mount_yaw_deg`의 정밀도가 그대로 측정 정밀도다(1° = 8 m에서 14 cm).
현재 값 22.4°는 벽 fit을 성공시키려 잡은 값이고 섹터 반폭이 ±15°라 3° 오차가 있어도
fit은 똑같이 된다 — **1° 이하로 검증된 적이 없다.** 08-14 4 m 주행 1건은 25.5°를
시사한다.

### 그래서 순서가 고정된다

1. 4 m 54회를 먼저 수행한다. 계측은 마커(검증된 지표, reward도 이 값)로 하고
   LiDAR를 동시 기록한다.
2. `python tools/estimate_lidar_mount_yaw.py --session <4m 세션> --room <room CSV>`로
   trial별 (마커 최적 회전각 − 라이다 기하각)을 모은다. **평균이 장착각 보정값,
   표준편차가 게걸음(crab walk) 성분**이며 trial 1개로는 분리되지 않는다.
3. `ss_lidar_mount_yaw_deg`를 갱신한 뒤 8 m를 시작한다.

**보정 전에는 8 m를 시작하지 않는다.** 수정 후에도 22.4°인 채로는 잔여 3.5°가 남아
8 m 환산 가짜 편차가 약 49 cm로 안전 한계 50 cm에 붙는다. 정상 주행이
`lidar_dlat_limit`으로 중단될 수 있다.

안전 판정(`|d_lat| > 0.5 m`)도 벽 축 raw 값이 아니라 출발선 대비 편차를 쓴다.
raw를 쓰면 08-14 배치각으로 8 m에서 0.74 m가 찍혀 멀쩡한 주행이 오중단된다.

## 모델 선택 고정 규칙

- 수집 당시 actor/critic의 폭과 최종 오프라인 정책의 폭은 같을 필요가 없다. buffer는
  네트워크가 아니라 transition을 저장하며 SAC는 off-policy 방식이다.
- 과거 `hidden=256`은 코드 기본값이지 B장소 데이터에서 검증된 최적값으로 간주하지
  않는다.
- 최종 폭은 기존 고정 buffer에서 사전 지정한 `16,32,64,128,256` 후보를
  `5-fold x 3-seed` OPE로 비교한 결과만으로 한 번 선택한다.
- 폭 선택 후 새 checkpoint를 학습하고, 4 m/8 m 실제 주행 전에 구조와 action scale을
  고정한다. 주행 결과를 보고 폭을 다시 선택하지 않는다.
- 보고 시에는 표본 100개와 후보군 안에서 선택된 폭이라고 한정한다. 4 m/8 m 결과는
  폭 선택에 사용하지 않은 외부 실제 주행 검증으로 분리한다.
- checkpoint 구조 불일치 또는 load 실패가 있으면 검증을 시작하지 않는다. 무작위
  policy fallback 결과는 무효다.

## 즉시 중단 조건

- LiDAR preflight FAIL 또는 v3 state에 epoch/yaw_delta가 없음
- 정면/옆벽 하나라도 지속 invalid
- 기준 epoch 변경, 정면거리 순간 점프, `|d_lat|>0.5 m`
- 전도, 장애물, 사람이 주행선에 진입
- 최종 정착 거리가 1.0 m 미만 또는 2.0 m 초과
- 최종 `|LiDAR d_lat|>0.5 m`, heading/d_lat 비유효 또는 기준 epoch 변경

중단 후 자동 재시작하지 않는다. 원인을 기록하고 A 조건·4 m 단계부터 다시 확인한다.
중단·재개로 `marker_frames`, `training_stats`, event CSV가 여러 개 생기면 분석 명령의
각 옵션 뒤에 파일을 시간순으로 모두 나열한다. 도구가 헤더와 `trial_uid` 중복을 검사한
뒤 합치며, 실패 재시도와 warm-up은 진단에는 남지만 공식 54회 센서 비교 게이트에서는
제외한다.

## 세션별 Foxglove 사후 재생

4m·8m 단발 및 공식 RCB 런처는 각 session `results_dir` 아래 `YYYYMMDD/rosbag/`에
rosbag을 자동 기록한다. 카메라 원본은 제외하고 odom, IMU, joint, twist, LiDAR room,
trajectory Path, 기준선/편차 Marker와 TF를 저장한다. 실험 후 bag 목록은 다음으로 찾는다.

```bash
find results/payload_rl -type f -name metadata.yaml -printf '%h\n' | sort
```

실시간 로봇 노드를 종료한 뒤 원하는 세션을 재생한다. 재생은 ROS domain 124를 사용해
실기 기본 domain 123과 분리한다.

```bash
bash scripts/replay_validation_foxglove.sh /path/to/rosbag_directory
```

중단 후 같은 세션을 재개해 bag이 여러 개 생겼다면 생성 시간순으로 경로를 모두 준다.
각 segment는 앞 segment가 끝난 뒤 순서대로 재생된다.

```bash
bash scripts/replay_validation_foxglove.sh /path/to/segment_1 /path/to/segment_2
```

Foxglove에서 스크립트가 출력한 `ws://<IP>:8765`에 연결하고 3D 패널에
`/payload_rl/episode_trajectory`, `/payload_rl/trajectory`,
`/payload_rl/episode_reference_line`, `/payload_rl/d_lateral_vector`를 추가한다.
