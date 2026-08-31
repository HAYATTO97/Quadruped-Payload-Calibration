# Payload RL LiDAR 공식 프로토콜 — marker_matched_v1

확정일: 2026-08-18

## 1. 정상 주행 계약

Marker와 LiDAR는 센서가 제공하는 거리·횡편차·heading 값만 다르고 다음 동작 순서는 같다.

1. 보정값 적용 후 walk mode로 전환한다.
2. 1.0초 기다린 뒤 서로 다른 유효 표본 5개를 평균해 출발점과 출발 heading을 고정한다.
3. 0.30m/s로 감속 없이 전진한다.
4. 권위 센서의 벽/마커 거리가 `< 1.5m`가 된 첫 유효 표본에서 zero Twist를 보낸다.
5. 0.5초 뒤 endpoint와 전진 구간 직진성 지표를 확정한다.

LiDAR의 과거 정상 경로였던 2.5m 감속, 1.7m 선행 정지, 3개 표본 확인, 최소 3초
안정창은 사용하지 않는다. 센서별 freshness/validity, 점군 동결, reference epoch 변경,
벽 fit RMS, 비물리적 거리 jump, 출발선 대비 횡편차, 이동거리 backup, timeout은 고장이나
위험시에만 개입하는 fail-closed 규칙으로 유지한다.

## 2. 직진성 좌표계와 장착 yaw

LiDAR의 두 벽 거리를 직교 x/y 좌표로 간주하지 않는다. 기준 시점에 피팅한 실제 벽 법선을
고정하고, 각 벽 수직거리 변화식 `Δdᵢ = -nᵢ·Δp`를 2×2 최소제곱으로 풀어 기준 LiDAR
프레임의 이동 벡터를 얻는다. 이를 첫 벽 법선에서 만든 직교 방 X/Y축으로 투영한 Y 변위를
raw `d_lat`으로 사용한다. 따라서 벽 사이 각이 90°가 아니어도 전진 성분이 횡변위에 섞이지
않는다. 법선 행렬 조건수가 5를 넘으면 좌표가 불안정한 것으로 보고 기준 설정과 측정을
fail-closed 처리한다.

walk 후에는 이 Cartesian `d_lat`과 첫 벽 거리로 얻은 전진 변위를 출발점·출발 heading
좌표계로 변환한다. 그 뒤 Marker와 같은 정의의 mean absolute, RMS, bias, 추세 제거 잔차,
cm/m drift, 마지막 0.25m 편차, 최대 편차와 측정 span을 기록한다. CSV/state의 `x`, `y`는
기존 소비자 호환을 위해 벽별 수직거리 의미를 유지하며, 직진성에는 `d_lat`을 사용한다.

장착 yaw 추정은 Marker와 LiDAR의 반대 횡축 부호를 먼저 맞춘다. 제외된 2026-08-14 세션의
공식 성공 41회만 진단용으로 다시 계산한 초기값은 `23.43 ± 0.57°`이며 config 기본값은
23.4°다. 이것은 A/B/C 효과 결과가 아니며, Site-B 4m 브리지에서 새 프로토콜 자료로 반드시
재확인하고 실제 사용값을 v2 session manifest에 기록한다.
교정 도구는 유효 bridge trial이 최소 6회일 때만 입력 CSV의 경로·SHA256, 사용 UID,
평균·SD·SE를 담은 `payload_rl.lidar_mount_yaw_calibration.v1` JSON을 생성한다. 8m 공식
런처와 분석기는 이 JSON이 없거나 해시·좌표 계약·교정 완료 상태가 맞지 않으면 거부한다.

## 3. 장소별 역할

- Site-A, 4m: Marker 권위의 데이터 수집 및 주 A/B/C 검증.
- Site-B, 4m: LiDAR 채택을 위한 A/B/C 균형 브리지 9회(최소 6회). 센서 일치, 장소 이동,
  정지 지연과 장착 yaw를 확인한다.
- Site-B, 8m: LiDAR 권위의 장거리 A/B/C 공식 54회. 마커 비교는 시야 범위 밖이므로 공식
  PASS 요건이 아니다.
- 9m: 별도 pilot/stress test이며 8m 공식 결과와 합치지 않는다.

Site-A 4m와 Site-B 8m의 차이는 거리 효과만이 아니라 장소 효과도 포함하므로, 두 결과를
순수 거리 효과로 직접 해석하지 않는다.

## 4. 기존 자료와 Site-A 진행 상태

`results/payload_rl/eval_lidar_4.0m_20260814_152626`은 v1/brake_v3이며 상태 파일 기준
`sched_pos=41/54`, `done=false`다. 원본은 보존하지만 공식 결과에서 제외하고, 새 54회 슬롯을
채우거나 새 세션으로 resume하는 데 사용하지 않는다. v2/`marker_matched_v1` manifest가 없으면
공식 분석기도 거부한다. 상세 제외 목록은
`payload_rl/config/official_data_exclusions.yaml`이 정본이다.

Site-A에서는 2026-08-10에 Marker 기반 `(0,0,8.0)` 학습 데이터 100표본을 수집하고 품질을
확인했다. 당시 예정한 A 전용 offline 학습과 Site-A A/B/C RCB 검증은 실행되지 않았다.
2026-08-11에 완료된 54회 RCB는 Site-B이며, 당시 C는 checkpoint hidden 불일치 문제로 공식
효과 검증에 재사용할 수 없다. 따라서 Site-A의 남은 공식 작업은 새 고정 checkpoint로 Marker
A/B/C 54회를 수행하는 것이다.

## 5. 공식 데이터 계약

- 새 LiDAR 세션 schema: `payload_rl.lidar_rcb_session.v2`
- protocol: `marker_matched_v1`
- lateral coordinate: `reference_normal_cartesian_v1` (기준 법선 역산, 조건수 ≤ 5)
- warm-up: A/B/C/A/B 5회, 공식 집계 제외
- 공식 schedule: A/B/C 각 18회, 총 54 성공 슬롯
- 실패 trial: 원인은 기록하지만 schedule 슬롯을 소비하지 않음
- 4m 분석: Marker–LiDAR endpoint comparison 필수
- 8–9m 분석: v2 프로토콜과 LiDAR 무결성 필수, Marker comparison은 비적용

실기 전에는 코드 동기화·빌드, rosbag 생존, LiDAR cloud freshness, room fit, 출발 거리와
장착 yaw 값을 확인한다. 이 문서는 동작 승인이 아니며 실제 로봇 이동은 운영자가 현장에서
명시적으로 실행한다.
