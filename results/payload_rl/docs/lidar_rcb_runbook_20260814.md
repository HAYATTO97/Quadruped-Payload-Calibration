# LiDAR RCB 실행 런북 (4 m → 장착각 보정 → 8 m)

> **폐기된 구 프로토콜 문서.** 이 문서의 감속/1.7m 선행정지/3초 안정창과
> 4m 54회 운영 절차는 2026-08-18에 공식 프로토콜에서 제외됐다. 실제 운용은
> `docs/lidar_marker_matched_protocol_20260818.md`와 현재 런처 출력을 따른다.

경로에 `<...>` 자리표시자가 없다. 세션 폴더는 실행 시각으로 이름이 정해지므로 셸이
직접 찾게 해 두었다. **복사해서 그대로 붙여넣으면 된다.**

기준 문서는 [lidar_longrange_test_schedule_20260814.md](lidar_longrange_test_schedule_20260814.md).
왜 이 순서인지(장착각 보정이 8 m의 선행 조건인 이유)는 그쪽에 있다.

---

## 0. 공통 환경 — 모든 터미널에서 먼저

```bash
cd /home/cv_test/payload_rl_project
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
export EVAL_CKPT=/home/cv_test/chamdog_ws/results/payload_rl_stationary/offline_ckpts/b0811_h256_selected_20260814_032028_best.pt
```

코드가 워크스페이스와 같은지 먼저 확인한다. 출력에 `[변경]` 줄이 없어야 한다.

```bash
bash scripts/sync_to_ws.sh
```

`[변경]`이 있으면 `bash scripts/sync_to_ws.sh --apply --build`.

---

## 1. 터미널 A — ZED

```bash
bash scripts/s2_zed.sh
```

다른 터미널에서 수신 확인 (자동 종료됨). 마커 기준선과 라이다–마커 대조에 필수라
안 뜨면 시작하지 않는다.

```bash
timeout 5 ros2 topic hz /zed/zed_node/rgb/image_rect_color
```

## 2. 터미널 B — LiDAR 워치독 (드라이버를 소유한다)

```bash
bash scripts/lidar_watchdog.sh
```

`lidar_up.sh`를 따로 띄우지 않는다 — 워치독이 시작할 때 기존 드라이버를 정리하고
직접 띄운다. Ctrl-C 하면 드라이버도 같이 내려간다.

드라이버가 조용히 멎으면(2026-08-14 실측: 기동 5분 뒤) 3초 안에 감지해 재기동하고
`results/payload_rl/lidar_room/lidar_watchdog_<ts>.csv`에 시각을 남긴다. **분석할 때
이 CSV의 restart 시각과 trial 시각을 대조해야 한다** — 재기동 구간에 걸친 trial은
따로 표시한다.

## 3. 로봇을 4 m 선에 놓은 뒤 — 터미널 C: room node

순서를 지킨다. 로봇을 놓고 나서 켜야 벽 기준이 그 자리에서 잡힌다.

```bash
bash scripts/lidar_room_up.sh --fit 337.6,67.6 --pick far --exclude auto \
  --window 0.3 --tag rcb_4m
```

- `--fit 337.6,67.6` : 337.6°가 로봇 정면(장착 yaw 22.4°), 67.6°가 좌측벽
- `--window 0.3` : 장거리 시험 고정값
- `--tag rcb_4m` : **8 m와 CSV를 구분하는 유일한 표식.** 반드시 다르게 준다
- `--ref-each-trial`은 기본 켜짐 — trial마다 SS_STANDSTILL에서 벽 기준을 다시 잡는다

## 4. 이동 없음 — preflight

```bash
python tools/longrange_preflight.py 4.0
```

`PREFLIGHT PASS`가 아니면 이동하지 않는다. 출력의 **`최장 동일값 연속`이 0~1**이어야
한다. 5 이상이면 센서 동결이고 `sensor_frozen`으로 FAIL한다.

## 5. 4 m 파일럿 1회 — 터미널 D

```bash
EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_lidar_stop_test.sh 4.0 1.5
```

끝나면 파일럿 분석 (경로 자동 탐색):

```bash
PILOT4=$(ls -dt results/payload_rl/lidar_stop_4.0m_* | head -1)
ROOM4=$(ls -t results/payload_rl/lidar_room/lidar_room_*_rcb_4m.csv | head -1)
echo "세션=$PILOT4"; echo "room=$ROOM4"
bash scripts/analyze_lidar_pilot.sh "$PILOT4" "$ROOM4"
```

`m_departure_line_valid=1`, `l_departure_line_valid=1`이고 최종거리가 1.0~2.0 m면
다음으로 간다.

## 6. 4 m 공식 54회

```bash
EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_eval_lidar_rcb.sh 4.0 1.5
```

런처가 고정하는 값 (직접 줄 필요 없음): warm-up 5 + 분석 54칸(A/B/C 각 18),
`ss_n_trials=90`(실패 재시도 여유), A=[0,0,8] B=[0,−0.02,8] C=seed42 frozen SAC,
0.30 m/s → 2.5 m부터 0.10 m/s → 1.7 m zero Twist, 정착 1.0~2.0 m,
`ss_max_forward_sec=18.3`, rosbag 자동 기록.

중단 후 재개는 **같은 세션 폴더**를 준다:

```bash
S4=$(ls -dt results/payload_rl/eval_lidar_4.0m_* | head -1)
LIDAR_SESSION_DIR="$S4" EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_eval_lidar_rcb.sh 4.0 1.5
```

## 7. 4 m 분석 — 마커 vs 라이다

```bash
S4=$(ls -dt results/payload_rl/eval_lidar_4.0m_* | head -1)
ROOM4=$(ls -t results/payload_rl/lidar_room/lidar_room_*_rcb_4m.csv | head -1)
mkdir -p "$S4/analysis"

python tools/join_marker_lidar.py \
  --marker $(ls -tr "$S4"/*/log/marker_frames_*.csv) \
  --lidar  $(ls -tr results/payload_rl/lidar_room/lidar_room_*_rcb_4m.csv) \
  --stats  $(ls -tr "$S4"/*/stats/training_stats_*.csv) \
  --window 0.3 --require-endpoint-comparison \
  --out      "$S4/analysis/endpoint_compare.csv" \
  --out-rows "$S4/analysis/lidar_rows.csv"

python tools/analyze_lidar_official.py \
  --manifest "$S4/session_manifest.json" \
  --stats  $(ls -tr "$S4"/*/stats/training_stats_*.csv) \
  --events $(ls -tr "$S4"/*/log/sac_*.csv) \
  --lidar      "$S4/analysis/lidar_rows.csv" \
  --comparison "$S4/analysis/endpoint_compare.csv" \
  --output     "$S4/analysis/official_4m.json" \
  --target 1.5 --expected 54
```

`--lidar`는 원본 room CSV가 아니라 join이 만든 **`trial_uid`가 붙은 행 CSV**다.
`ls -tr`은 시간순 정렬이라 중단·재개로 파일이 여러 개여도 그대로 쓸 수 있다.

## 8. 장착각 추정 — 8 m의 선행 조건

```bash
python tools/estimate_lidar_mount_yaw.py --session "$S4" --room "$ROOM4"
```

출력의 **평균이 장착각 보정값, 표준편차가 게걸음(crab walk) 성분**이다. trial이
2개 미만이면 도구가 결론을 거부한다. 평균값으로 config를 고치고 빌드한다.

```bash
# 예: 평균이 25.5 로 나왔다면
sed -i 's/^    ss_lidar_mount_yaw_deg: .*/    ss_lidar_mount_yaw_deg: 25.5/' \
  payload_rl/config/sac_stationary_config.yaml
grep -n "ss_lidar_mount_yaw_deg" payload_rl/config/sac_stationary_config.yaml
bash scripts/sync_to_ws.sh --apply --build
```

**이 단계를 건너뛰고 8 m를 시작하지 않는다.** 22.4° 그대로면 잔여 3.5°가 8 m에서
약 49 cm의 가짜 편차를 만들어 안전 한계 50 cm에 붙고, 정상 주행이
`lidar_dlat_limit`으로 중단된다.

## 9. 8 m — 3~6과 같되 태그와 거리만 바꾼다

로봇을 8 m 선에 놓은 뒤 room node를 **다시** 띄운다 (터미널 C에서 Ctrl-C 후):

```bash
bash scripts/lidar_room_up.sh --fit 337.6,67.6 --pick far --exclude auto \
  --window 0.3 --tag rcb_8m
```

```bash
python tools/longrange_preflight.py 8.0
EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_lidar_stop_test.sh 8.0 1.5     # 파일럿 1회
PILOT8=$(ls -dt results/payload_rl/lidar_stop_8.0m_* | head -1)
ROOM8=$(ls -t results/payload_rl/lidar_room/lidar_room_*_rcb_8m.csv | head -1)
bash scripts/analyze_lidar_pilot.sh "$PILOT8" "$ROOM8"

EVAL_CKPT="$EVAL_CKPT" bash scripts/s2_eval_lidar_rcb.sh 8.0 1.5      # 공식 54회
```

8 m는 `ss_max_forward_sec=31.7`로 자동 계산된다(전진 소요 약 26.3 s).

## 10. 8 m 분석 + 4 m 재계산

```bash
S8=$(ls -dt results/payload_rl/eval_lidar_8.0m_* | head -1)
mkdir -p "$S8/analysis"
python tools/join_marker_lidar.py \
  --marker $(ls -tr "$S8"/*/log/marker_frames_*.csv) \
  --lidar  $(ls -tr results/payload_rl/lidar_room/lidar_room_*_rcb_8m.csv) \
  --stats  $(ls -tr "$S8"/*/stats/training_stats_*.csv) \
  --window 0.3 \
  --out      "$S8/analysis/endpoint_compare.csv" \
  --out-rows "$S8/analysis/lidar_rows.csv"

python tools/analyze_lidar_official.py \
  --manifest "$S8/session_manifest.json" \
  --stats  $(ls -tr "$S8"/*/stats/training_stats_*.csv) \
  --events $(ls -tr "$S8"/*/log/sac_*.csv) \
  --lidar      "$S8/analysis/lidar_rows.csv" \
  --output     "$S8/analysis/official_8m.json" \
  --target 1.5 --expected 54
```

8 m는 마커가 안 되므로 `--require-endpoint-comparison`을 빼고, 라이다 종점만 본다.

> **최종 보고 지표는 4 m도 8 m와 같은 장착각으로 다시 계산한다.** 4 m 세션은 22.4°로,
> 8 m 세션은 보정값으로 돌기 때문에, 그대로 비교하면 두 거리가 서로 다른 기준선으로
> 측정된 것이 된다. 원시 CSV에 필요한 값이 다 남으므로 사후 재계산이 가능하다.

## 11. 시각화

**수치·그림** — 위 `analysis/*.csv`, `*.json`과 room CSV를 쓴다.

**3D 재생** — rosbag은 세션마다 자동 기록된다. 실시간 노드를 모두 내린 뒤 재생한다
(domain 124를 써서 실기 123과 분리된다).

```bash
find results/payload_rl -type f -name metadata.yaml -printf '%h\n' | sort
bash scripts/replay_validation_foxglove.sh <위에서 고른 rosbag 디렉터리>
```

중단·재개로 bag이 여러 개면 생성 시간순으로 모두 준다. Foxglove에서 3D 패널에
`/payload_rl/episode_trajectory`, `/payload_rl/trajectory`,
`/payload_rl/episode_reference_line`, `/payload_rl/d_lateral_vector`를 추가한다.

---

## 세션 중 확인할 것

| 증상 | 뜻 | 대응 |
|---|---|---|
| `lidar_frozen` abort | 드라이버 동결 | 워치독이 자동 재기동. 그 trial은 폐기 |
| `settling_window_gap` | 정착 창에 센서 구멍 | 자동 재시도. 반복되면 워치독 CSV 확인 |
| `lidar_dlat_limit` abort | 실제 이탈 **또는** 장착각 미보정 | 8 m에서 반복되면 8단계를 먼저 |
| `sensor_frozen` (preflight) | 출발 전 동결 | 워치독 재기동 대기 후 preflight 재실행 |
| `start_distance` reject | 출발선 위치 오차 0.5 m 초과 | 로봇 위치 조정 |

워치독 CSV에 `giveup`이 찍히면 재기동으로 해결되지 않는 상태다 — 사람이 봐야 한다.
