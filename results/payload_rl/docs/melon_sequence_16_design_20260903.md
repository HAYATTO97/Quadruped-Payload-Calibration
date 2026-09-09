# 참외 16개 순차 적재 실험 설계안 — 대체됨

> **2026-09-03 03:11 대체:** 사용자의 후속 결정으로 이 16개 전량 개발 설계는 사용하지 않는다.
> 정본 후보는 `melon_sequence_10dev_6test_design_20260903.md`의 개발 10개 + 완전 외부시험
> 6개 설계다. 이 파일은 설계 변경 이력으로만 보존한다.

상태: **Codex 권장안 — 사용자 최종 확인 및 Claude 독립 검토 전**  
작성일: 2026-09-03  
범위: 코드·설정 설계만. ROS 실행, 로봇 이동, sync/build, 실험 데이터 생성은 포함하지 않는다.

## 1. 실험 질문

빈 바구니에서 참외를 하나씩 최대 16개까지 추가할 때, 고정 보정 `Fixed-B`보다
동결된 상태의존 정책 `Adaptive-C`가 전체 순차 적재 구간의 Marker 횡오차를 줄이는가?

- `Fixed-B`: 고정무게 실험에서 사전 동결한 하나의 절대 `offset_y`. 좋다는 결과를 요구하지 않는다.
- `Adaptive-C`: 매 적재 단계의 proprioception과 현재 `carried_y`를 읽고 1D residual
  `delta_y`를 내는 동결 정책. 평가 중 gradient update는 0회다.
- B나 C가 나쁘면 그것이 결과다. S/H/OPE·학습 loss·G2 점수로 물리 성능의 승자를 정하지 않는다.
- 단, 하드웨어 안전 한계·artifact/provenance 불일치·센서 무효는 성능과 별개의 실행 차단 사유다.

## 2. 새 참외 등록

이번 실험용 참외 16개를 `M01`~`M16`으로 새로 등록하고 과거 8개 registry와 합치지 않는다.

1. 저울 영점·단위·분해능을 기록한다.
2. 각 참외를 분리해 3회 측정하고 원 측정값과 중앙값을 모두 저장한다.
3. 측정 범위가 `2 × 저울 분해능`을 넘으면 다시 측정하고 사유를 남긴다.
4. registry에는 ID, 3회 측정값, 채택 중앙값, 측정 시각, 저울 메타데이터, 사진/라벨 확인값을 둔다.
5. registry와 실험 config의 SHA256을 schedule, buffer, checkpoint, 평가 manifest에 고정한다.

실측 질량·참외 ID·추가 순서는 정책 입력에 넣지 않고 감사 metadata로만 보존한다. 정책은
`proprioception + current carried_y`만 본다. 따라서 이 실험은 상태 관측 기반 적응을 묻는다.

## 3. 수집 episode와 균형 순서

한 episode는 17 step이다.

```text
step 0  : 빈 바구니 상태 관측 -> target 적용 -> 직진 -> reward
step 1  : 첫 참외 추가 후 관측 -> residual delta_y -> 직진 -> reward
...
step 16 : 16번째 참외 추가 후 관측 -> residual delta_y -> 직진 -> reward, done=true
```

step 0~15는 `done=false`, step 16만 `done=true`다. 복귀 중 안전용 neutral은 허용하지만
다음 관측 전에 이전 `carried_y`를 재적용하고 정착해야 한다. sequence 시작에서만 B로 reset하며
중간 step에서는 B나 0으로 reset하지 않는다.

16개 순서는 단순 고정 순서나 무작위 중복이 아니라 **16-sequence Williams balanced panel**을
쓴다. 16이 짝수이므로 한 panel에서 각 참외가 각 추가 위치에 정확히 한 번 나타나고 1차 순서
효과도 균형화할 수 있다. 실제 실행 순서는 별도 seed로 무작위화한다.

- 코드/운용 pilot: 2~4 sequence. 공식 학습 데이터와 합치지 않는다.
- 첫 완전 block: 16 sequence × 17 step = 272 valid transitions.
- confirmatory training 후보: 서로 다른 ID 매핑/seed의 두 번째 완전 block을 더해
  **32 sequence / 544 valid transitions**.
- 시간 제약으로 16 sequence에서 멈추면 `pilot/exploratory`로만 보고하고 32-sequence
  confirmatory 결과라고 부르지 않는다.

실패/중단은 attempts가 아니라 valid transition 계약으로 다룬다. Marker/기록 실패, 사용자 discard,
적용 전 set-param 실패는 step 미소비다. 행동 뒤 안전 terminal은 penalty와 `done=true`로 원문 보존하고
자동 재진행하지 않는다. crash-safe pending/ledger로 같은 step의 이중 계상을 막는다.

## 4. behavior 수집과 행동 범위

수집 중 online policy action과 gradient update는 모두 금지한다. 사전 승인된 절대
`behavior_target_y` grid를 step별로 균형 배정하고 실제 학습 action은
`delta_y = target_y - current_y`로 기록한다.

현재 config의 `delta_y_limit=0.08`, `cumulative_y_limit=0.16`, `sequence_start_y=0.0`은 과거
7개 설계의 미확정 값이므로 재사용하지 않는다. 아래 값은 코드에서 빈 필수 필드로 두고,
고정무게 물리시험과 16개 실측 총질량의 안전 확인 뒤 승인 artifact로 채운다.

- `fixed_b_anchor_y`
- `behavior_target_y_grid`
- `delta_y_limit`
- `absolute_y_limit`
- `max_added_mass_kg` 및 `max_total_logged_mass_kg`

범위는 C가 좋아 보이는지 판단하는 기준이 아니라 하드웨어 안전과 데이터 coverage 계약이다.
정책 출력은 승인된 절대 y와 residual 이동 한계 안에서 구조적으로 제한한다. clip으로 다른 행동을
적용하지 않고, 위반은 기록 후 실행을 거부한다.

## 5. 상태·G2-v2와 학습

기존 empty/full-L7 이진 G2는 16개 연속 하중을 대표하지 못한다. 새 G2-v2는 로봇을 걷게 하지 않고
0/4/8/12/16개 정적 하중 창을 여러 cycle로 교차 수집해, proprioception이 누적 하중 변화를
읽는지와 안정된 feature를 진단한다.

- G2는 feature 선택/관측 가능성 진단이지 C 물리 성능의 합격시험이 아니다.
- G2가 약하면 사전 고정 fallback인 `roll, pitch, carried_y` 정책도 함께 학습해 결과를 숨기지 않는다.
- true mass, ID, step index, 순서는 어느 정책 state에도 넣지 않는다.
- Marker만 reward와 공식 성능 지표의 권위 센서로 쓰며 LiDAR는 제외한다.

이전 결정을 유지해 같은 frozen buffer로 다음을 학습한다.

1. 주 분석: 1D behavior-regularized **sequence SAC**, 실제 next-state/done 사용.
2. 기준선: horizon-1 residual bandit, 모든 step terminal·gamma=0.
3. state-blind와 load-blind ablation은 진단으로만 사용한다.

17-step horizon에 과거 8-step용 `gamma=0.9`를 조용히 상속하지 않는다. `gamma=0.95`를 주 후보로
사전 고정하고 0.9를 민감도로 남기는 안을 구현 전 확정한다. 5개 seed를 모두 동결하고, 현장 결과로
seed 하나를 고르지 않는다. `Adaptive-C`는 deterministic seed-policy들의 step별 **median action
ensemble**로 정의하는 것을 권장한다. 학습/OPE가 나쁘다는 이유로 C 물리 평가를 취소하지 않으며,
안전·provenance가 유효하면 실제 로봇 결과를 그대로 보고한다.

## 6. Fixed-B 대 Adaptive-C 독립 물리 평가

학습 schedule에 없던 별도 held-out 순서와 seed를 사전에 생성·hash한다. 같은 참외 순서 한 개를
하나의 paired block으로 두고 B와 C의 실행 순서(`BC`/`CB`)를 균형화한다.

- 탐색 평가: 8 held-out order pairs = B/C 16 sequences = 272 valid stage results.
- confirmatory 평가: 16 held-out order pairs = B/C 32 sequences = 544 valid stage results.
- B는 전 step에서 같은 절대 anchor를 유지한다.
- C는 같은 anchor에서 시작해 매 step frozen ensemble의 residual을 누적한다.
- 두 조건 모두 같은 16개 참외와 같은 order를 사용한다.

주 분석 단위는 transition 544개가 아니라 **held-out order pair**다. 주 지표는 각 sequence의
17-step mean absolute signed Marker bias에 대한 paired `C-B` 차이다. 보조 지표는 stage별 차이,
sequence 누적 RMS, worst-stage, final-stage, 안전 terminal/실패율, C action trajectory다.
paired randomization/sign-flip CI를 사용하고 결과를 본 뒤 metric·seed·checkpoint를 바꾸지 않는다.

같은 16개를 학습과 평가에서 재사용하므로 이 설계가 검증하는 것은 **새로운 추가 순서와 누적 상태에
대한 일반화**다. 보지 못한 새 참외 개체로의 일반화는 주장하지 않으며, 그 주장은 별도 fresh batch가
필요하다.

## 7. 구현 범위와 완료 게이트

기존 7+1 v2 파일과 산출물은 보존하고 opt-in v3 경로를 만든다.

1. 가변 N registry와 16개 질량 입력/검증 CLI 및 manifest.
2. 짝수 N Williams schedule, 17-step done, 균형·결정성·hash 검증.
3. G2-v2 다중 하중 정적 수집/분석과 fallback feature manifest.
4. ROS `RobotAdapter` 실제 구현, 전용 collection launcher와 비이동 `--check`.
5. production offline trainer CLI, 5-seed checkpoint/normalizer/support/ensemble manifest.
6. Fixed-B/Adaptive-C paired sequence 평가기와 1D ensemble loader.
7. pair-authoritative analyzer, censor/failure/terminal 분석, provenance join.
8. clean archive 테스트, source/workspace/installed parity, 설치본 `--check`.

코드 완료는 물리 READY나 과학적 검증 완료를 뜻하지 않는다. sync/build, ROS launch, 로봇 이동,
질량값 확정은 각각 사용자 승인 뒤 별도 게이트로 진행한다.
