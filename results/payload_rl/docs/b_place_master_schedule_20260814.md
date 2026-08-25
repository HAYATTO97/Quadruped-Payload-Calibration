# 2026-08-14 B장소 전체 실험 일정

## 오늘 밤 완료 확인

1. `bandit_2x2` 최종 JSON과 35D 선택 폭을 확인한다.
2. 자동 재학습이 `seed=42`로 끝났는지 확인한다.
3. 새 `*_best.pt.manifest.json`에서 buffer/checkpoint SHA-256, hidden,
   action scale을 확인한다.
4. `bash scripts/sync_to_ws.sh --apply --build`로 ROS workspace를 갱신한다.

체크포인트와 manifest가 모두 없으면 A 단발 LiDAR 정지시험까지만 가능하며, C가
포함된 공식 검증은 시작하지 않는다.

## B장소 도착 후 — 이동 전

1. 앞벽 기준 4.0m, 8.0m, 1.5m 선을 줄자/레이저로 확인하고 기록한다.
2. 경로 전체에서 앞벽·옆벽이 연속 평면인지, 기둥·사람·장애물이 없는지 확인한다.
3. LiDAR와 room node를 별도 터미널에서 실행한다.
4. `python tools/longrange_preflight.py 4.0`을 실행한다. 3초 연속 PASS가 아니면 이동하지 않는다.
5. A 조건 4.0→1.5m 단발시험을 실행하고 실제 정지거리도 측정한다.
6. 4m PASS 후 8m 선에서 preflight와 A 조건 8.0→1.5m 단발시험을 반복한다.
7. 마커 중첩 구간을 조인해 signed LiDAR/marker slope, intercept, correlation,
   MAE, RMSE를 확인한다.

## 고정 페이로드 공식 검증

센서 게이트가 모두 통과했을 때만 실행한다.

```bash
EVAL_CKPT=<seed42_best.pt> bash scripts/s2_eval_lidar_rcb.sh 4.0 1.5
EVAL_CKPT=<같은_seed42_best.pt> bash scripts/s2_eval_lidar_rcb.sh 8.0 1.5
```

각 거리는 warm-up 5회 후 54회이며 A/B/C 각 18회다. 4m와 8m에서 같은
checkpoint, B=`[0,-0.02,8]`, schedule, 센서 임계값을 사용한다. 한 거리의
세션을 끝낸 뒤 다른 거리로 이동하므로 거리 간 차이는 보조적·기술적으로만 해석한다.

## 참외 메인 실험 — 고정 검증과 별도 세션

### G2 게이트

빈 바구니와 L7(#1~#7) 상태를 20초씩 8 paired cycle로 교대 기록한다. 두 상태를
한 번씩 길게 기록하지 않는다. G2 분석은 물리 proprioception 29D만 사용하며
`true_mass_kg`, 선언 mass, offset, trial 순서를 제외한다. FAIL이면 120회 수집을
시작하지 않는다.

```bash
bash scripts/melon_g2.sh
```

### 학습 수집

```bash
python tools/make_melon_schedule.py
# L0 예시(빈 적재): level마다 실제 ID/질량을 training_levels.csv와 대조한다.
ACK_MELON_IDS=empty ACK_TRUE_MASS_KG=9.0000 \
  bash scripts/s2_melon_collect.sh 0 <PASS_g2_report.json>
# L1 예시:
ACK_MELON_IDS=1 ACK_TRUE_MASS_KG=9.2734 \
  bash scripts/s2_melon_collect.sh 1 <PASS_g2_report.json>
```

생성된 `experiments/melon_202608/generated/training_levels.csv`를 따른다. L0~L7
각각 **유효 transition 15개**, 총 120개다. 참외는 WAIT_RETURN에서만 추가하고
다음 trial 전에 `set_true_mass` 입력을 확인한다. #8은 학습 바구니에 넣지 않는다.
각 level 종료 후 런처가 출력한 `melon_session_monitor.py ... --stats` 명령으로 15개
성공을 감사한 뒤에만 다음 level로 간다. 참외 모드의 success-only 옵션 때문에 실패는
stats에는 보존되지만 replay에는 기록되지 않아 최종 원시 buffer도 정확히 120행이다.

### 오프라인 학습 및 검증

수집 후 buffer를 동결·감사하고 P(GP-pooled), O(GP-contextual oracle), C(seed42
SAC)를 새로 적합한다. 검증은 held-out 네 하중에서 A/P/O/C 각 10회, 총 160회다.
`validation_schedule.csv`의 두 pass 순서를 그대로 사용한다. 검증 중에는 어떤 모델도
업데이트하지 않고 replay buffer도 쓰지 않는다.

수집 CSV를 감사해 `melon_ids,added_mass_kg,offset_y,d_lat` 열을 확정한 뒤 GP JSON을
만들고, 그 JSON·registry·buffer의 SHA-256이 서로 맞는지 확인한다.

```bash
source /home/cv_test/yolo_env/bin/activate
PYTHONPATH=payload_rl python tools/fit_melon_models.py \
  --rows <audited_fit_rows.csv> --buffer <frozen_buffer.npz> \
  --registry experiments/melon_202608/melons.json \
  --output results/payload_rl/melon_models_seed42.json --seed 42

G2_REPORT=<PASS_report.json> \
MELON_MODELS=results/payload_rl/melon_models_seed42.json \
EVAL_CKPT=<melon_seed42_best.pt> \
bash scripts/s2_eval_melon_rcb.sh
```

검증 시작 전 별도 터미널에서 하중 입력기와 기존 모니터를 실행한다.

```bash
ros2 run payload_rl set_melon_load --schedule \
  experiments/melon_202608/generated/validation_schedule.csv
ros2 run payload_rl marker_monitor --ros-args \
  -p state_topic:=/payload_rl/marker_state
```

입력기는 `4+6+7+8` 같은 번호 또는 `10.312` 같은 전체 kg를 받는다. 한 번 입력한
값은 2 Hz로 계속 발행하므로 같은 pass-load 구간의 20 trial 동안 재입력하지 않는다.
다음 하중 경계에서 marker monitor의 예정값을 보고 새 값을 입력한다. 번호와 무게가
schedule과 다르면 FSM은 `WAIT_RETURN`에서 차단되어 로봇을 출발시키지 않는다.
입력기 터미널을 종료하거나 다른 `set_true_mass`/`set_melon_load` 입력기를 동시에
실행하지 않는다. heartbeat가 2초 이상 끊기거나 trial 도중 값이 바뀌면 그 trial은
즉시 폐기되고 같은 schedule 칸에서 다시 시작한다. stats에는 sequence, pass,
load segment, load ID, melon IDs와 trial 시작 ACK 질량이 직접 기록된다.

평가 런처는 160행과 A/P/O/C 각 40회, 하중별 각 조건 10회를 검사하며 G2 PASS,
모델-registry hash, checkpoint manifest가 하나라도 없으면 시작하지 않는다. P는 실측
하중을 읽지 않고, O만 `true_mass_kg - 9.000`을 privileged context로 사용한다.
참외 조합 변경과 `set_true_mass` 재입력은 반드시 WAIT_RETURN에서만 한다.

평가 후 분석과 노트북 실행:

```bash
source /home/cv_test/torch_env/bin/activate
python tools/stats_melon_rcb.py --help
bash scripts/run_melon_notebook.sh
```

동일질량·다른 조합 진단은 #1+#5와 #3+#6에서 A/C 각 5회, 총 20회다. 신규 참외를
추가한 외삽 2는 별도 40회이며 신규 참외를 먼저 개별 계량한 뒤 진행한다.

## 예상 현장 시간

- 고정 페이로드 LiDAR 단발 게이트: 약 30~45분
- 4m 공식 54회: 약 45~70분
- 8m 공식 54회: 약 70~100분
- G2: 약 15~20분
- 참외 학습 120개: 약 1시간 40분
- 참외 1차 검증 160회: 약 2시간~2시간 40분
- 동일질량 진단 20회: 약 15~20분

모든 항목을 하루에 수행하면 충전·오류 복구를 제외해도 6시간 이상이다. 고정 페이로드
공식 검증과 참외 메인 실험을 분리 운영하는 것이 안전하다.
