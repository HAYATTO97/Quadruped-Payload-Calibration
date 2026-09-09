# 참외 sequence-v3: 개발 10개 + 완전 외부시험 6개 설계

상태: **배경 설계 — 2026-09-04 구현 계약이 우선**  
작성일: 2026-09-03  
범위: 실험 방법과 구현 계약. 이 문서는 ROS 실행, 로봇 이동, sync/build 또는 질량값 입력을
승인하지 않는다.

> 2026-09-04: Claude/Codex 검토와 사용자 결정 6건을 반영한 구현 정본은
> `melon_sequence_v3_implementation_contract_20260904.md`다. 충돌 시 새 계약을 따른다.

## 1. 질문과 비교 대상

참외 적재로 하중이 계단식으로 변할 때, 각 적재 직후 한 번 상태 기반 보정을 적용하는
`Adaptive-C`가 전체 다음 직진 구간에서 고정 보정 `Fixed-B`보다 Marker 횡오차를 줄이는가?

- `Fixed-B`: 고정무게 실험에서 사전 동결한 하나의 보정. 좋다는 결과를 요구하지 않는다.
- `Adaptive-C-1D`: 적재 직후 배포 가능 proprioception과 현재 `carried_y`만 보고 `delta_y`를
  한 번 출력한다. 같은 직진 구간을 걷는 중에는 action을 바꾸지 않는다.
- 보행 중 자세 안정화는 기존 저수준 gait controller의 역할이다. mid-walk 경로추종은 본 실험과
  분리한다.
- B나 C가 나쁘면 그것이 결과다. S/H/OPE, training loss 또는 G2 점수로 물리 승자를 정하거나
  결과를 보지 않고 C를 제외하지 않는다. 안전·센서 유효성·artifact provenance만 실행 gate다.
- Marker가 공식 reward/평가 권위이며 LiDAR는 사용하지 않는다.

## 2. 새 참외 16개 등록과 10/6 분할

과거 8개 registry를 재사용하거나 합치지 않는다. 새 참외를 `M01`~`M16`으로 라벨링하고 각 개체를
3회 측정해 원값과 중앙값을 보존한다. 측정 범위가 `2 × 저울 분해능`을 넘으면 다시 측정하고,
저울 영점·단위·분해능·시각을 기록한다.

질량을 본 뒤 사람 판단으로 10/6을 고르지 않는다. 사전 고정 seed를 사용한 **질량 층화 분할**로
각 질량 구간에서 개발용 10개와 외부시험용 6개를 뽑고 split artifact를 hash한다.

- `D10`: 학습, grouped validation, feature/algorithm/seed 결정에만 사용.
- `T6`: 그 모든 결정이 동결될 때까지 질량 metadata 외 주행 결과를 열지 않는 완전 외부시험 개체.
- 실제 질량·ID·추가 순서·step index는 정책 입력에 넣지 않고 registry/buffer 감사 metadata로만 둔다.

`T6`라는 사실만으로 mass extrapolation이라 부르지 않는다. 개체 일반화와 총하중 외삽은 별도다.

## 3. 개발 수집 D10

한 episode는 빈 바구니부터 D10 전부까지의 11 step이다.

```text
L0       : 빈 바구니 관측 -> target 적용 -> 직진 -> reward
L1~L10   : 참외 하나 추가 -> 정착 -> 관측 -> residual delta_y -> 직진 -> reward
done     : L0~L9 false, L10 true
```

sequence 시작에서만 `Fixed-B` anchor로 reset한다. 중간에는 B나 0으로 reset하지 않고
`carried_y + delta_y`를 유지한다. 복귀 중 안전용 neutral은 허용하되 다음 관측 전에 carried 값을
재적용하고 정착해야 한다.

D10이 짝수이므로 10-sequence Williams balanced panel을 생성한다. 한 완전 block에서 각 개체가 각
추가 위치에 한 번 나타나며, 실행 순서는 별도 seed로 무작위화한다. Claude는 구현 전 Williams
first-order carryover 주장과 생성 알고리즘을 수학적/열거 테스트로 독립 확인해야 한다.

- 코드·운용 pilot 2~4 sequence: 공식 데이터와 합치지 않는다.
- 첫 공식 block: `10 sequence × 11 step = 110 valid transitions`.
- 두 번째 block은 첫 block의 C 성능이 나빠서가 아니라, 사전 고정된 데이터 무결성·action coverage·
  seed 불안정 기준을 만족하지 못할 때만 추가한다.
- 개발 수집 상한 후보: `20 sequence / 220 valid transitions`.
- physical trial/sequence가 독립 표본 단위이며 frame이나 transition 행 수로 독립 표본을 부풀리지 않는다.

Marker/기록 실패, operator discard, 적용 전 set-param 실패는 step 미소비다. 행동 후 안전 terminal은
penalty와 `done=true`로 원문 보존하고 자동 재진행하지 않는다. crash-safe pending/ledger로 이중 계상과
schedule 건너뛰기를 막는다.

## 4. 행동과 배포 state

수집 중 online policy action과 gradient update는 0회다. 사전 승인된 절대
`behavior_target_y_grid`를 step/sequence에 균형 배정하고 학습 action은
`delta_y = target_y - current_y`로 기록한다.

Adaptive-C-1D의 actor 입력은 다음으로 제한한다.

```text
policy_obs = [G2-selected deployable proprioception, carried_y]
policy_action = delta_y
physical command = [fixed_x, carried_y + delta_y, fixed_declared_mass]
```

Marker error, Marker distance, 공간 bin, 실제 질량, 참외 ID, 추가 순서와 step index는 actor 입력 금지다.
checkpoint/manifest와 loader가 이 금지 목록을 fail-closed 검증해야 한다.

다음 값은 현재 과거 v2의 `0.08/0.16/0.0`을 재사용하지 않고 빈 필수 필드로 둔다. 고정무게 물리
시험, D10/T6 실측 질량과 하드웨어 확인 뒤 별도 승인 artifact로 채운다.

- `fixed_b_anchor`
- `behavior_target_y_grid`
- `delta_y_limit`, `absolute_y_limit`
- `max_melon_count`(현장 확인상 12 또는 13)
- `max_added_mass_kg`, `max_total_logged_mass_kg`

범위는 C의 예상 성능 gate가 아니라 안전과 behavior coverage 계약이다. 범위 밖 action을 조용히
clip하지 않고 실행을 거부하고 원 action과 reason을 기록한다.

## 5. Marker dense frame의 제한적 재활용

현재 실측에서 내부 Marker 검출은 약 3.5 Hz이고 성공 forward당 공식 RMS에 사용되는 frame은
26~31개다. 이 frame은 학습 신호로 재활용하되 독립적인 action sample로 세지 않는다.

- Marker `d_lateral`, distance와 공간 bin은 reward, timestamp 정렬, trajectory segmentation,
  선택적 asymmetric critic/response model용 **privileged training information**이다.
- actor는 이를 받지 않는다. 실제 배포에서 얻을 수 있는 proprioception과 carried_y만 사용한다.
- raw Marker frame에 fresh timestamp의 proprioception을 동기화한다. 10 Hz poll이 같은 검출 frame을
  반복한 값은 제거한다.
- frame random split을 금지하고 physical trial/sequence 단위 grouped split을 사용한다.
- frame 수가 많은 trial이 지배하지 않도록 physical trial당 총가중치를 같게 한다.
- dense frame을 주 sequence replay의 추가 step으로 그대로 넣어 gamma/horizon을 바꾸지 않는다.
  우선은 3~5개 공간 bin의 auxiliary response/dynamics loss로 쓰고, 공식 reward/성과는 full-run
  Marker RMS·signed bias를 유지한다.

보행 중 action을 바꾸는 것은 하중 적응이 아니라 실시간 경로제어라는 별도 질문이고, 현재
`/set_param`의 mid-gait 적용 안전성도 검증되지 않았다. 이번 실험에서는 적재 직후 한 번만 action을
적용한다.

## 6. 같은 frozen D10 buffer로 학습할 모델

물리 데이터를 알고리즘마다 다시 모으지 않는다. 동일한 110개, 필요 시 220개 D10 transition으로
다음을 학습·진단한다.

1. 주 정책 후보: 1D behavior-regularized sequence SAC, 실제 load-step next-state/done 사용.
2. offline 보수성 민감도: IQL/CQL 또는 동등한 support-constrained 방법.
3. 저비용 구조 기준선: GP/ensemble response model 및 horizon-1 residual bandit(gamma=0).
4. state-blind/load-blind ablation.

과거 8-step용 gamma를 암묵 상속하지 않는다. 11-step `gamma=0.9` primary와 `0.95` sensitivity 중
어느 쪽을 정본으로 할지는 D10 reward를 보기 전에 Claude 검토와 사용자 확인으로 고정한다.

5개 seed를 모두 보존하고 외부 T6 결과로 seed/checkpoint를 고르지 않는다. Adaptive-C-1D를
deterministic seed policies의 median-action ensemble로 정의할지, D10 grouped-validation에서
사전 고정 rule로 하나를 고를지는 구현 전에 확정한다. D10 진단은 더 수집할지 판단할 수 있지만
C가 물리적으로 좋다는 결론을 대신하지 않는다.

## 7. T6 완전 외부시험과 mass extrapolation

모든 feature, normalizer, algorithm, seed/ensemble, checkpoint, B anchor와 행동 범위를 동결한 뒤
T6를 처음으로 평가한다.

### T-U: unseen-object 시험

T6 여섯 개만 사용해 L0~L6을 구성한다. 6-sequence balanced order를 생성하고 각 order에서
`Fixed-B`와 `Adaptive-C-1D`를 같은 적재 상태에 짝지어 비교한다. 이는 새 참외 개체와 새 조합에
대한 시험이다. 총질량이 D10 support 안이면 interpolation이라고 명시한다.

### T-X: larger-load 외삽 시험

같은 T6에 동결된 D10 개체 5~7개를 사전 schedule대로 더해 총 11~12개, 물리 확인 시 최대 13개까지
확장한다. 해당 조합의 **실측 총 added mass가 D10 열 개 전체의 최대 학습 질량보다 클 때만** mass
extrapolation이라고 부른다. 개수만 많고 질량이 범위 안이면 count/composition 일반화로 보고한다.

각 held-out order에서 B/C 실행 순서(`BC`/`CB`)를 균형화한다. 같은 적재 상태에서 두 조건을 모두
시험할 때 C의 carried_y를 별도 보존·재적용하고 condition 간 데이터가 섞이지 않게 한다.

주 분석 단위는 held-out order pair다. 주 지표는 sequence의 mean absolute signed Marker bias에 대한
paired `C-B`; 보조 지표는 stage별 차이, full-run RMS, worst/final stage, 안전 terminal/실패율과 C action
trajectory다. 외부 결과를 본 뒤 모델·seed·metric을 바꾸지 않는다.

## 8. 1D 이후 2D/3D 비교

T6를 깨끗하게 유지하려면 다차원 확장 여부는 D10 개발 결과까지만 보고 결정한다.

1. 1D를 110~220 D10 transition으로 학습한다.
2. D10에서 x 관련 잔차가 남는다면 2D `delta_x, delta_y`의 별도 space-filling augmentation을 수행한다.
3. declared mass 동작의 추가 가치와 안전 근거가 있을 때만 3D까지 확장한다.
4. 1D/2D/3D 후보를 모두 동결한 뒤 T6에서 한 번에 비교한다.

1D buffer는 3D 공간의 `delta_x=0, delta_mass=0` 단면으로 재사용할 수 있지만 이것만으로 x/mass
효과를 식별할 수 없다. 2D/3D에는 별도 행동 coverage가 필요하며 데이터 예산도 별도 보고한다.
현재 계획용 범위는 2D 110~220개 추가, full 3D 220~440개 추가 가능성이나, 이는 충분성을 보장하는
숫자가 아니라 schedule/support 모의검증 전 상한 후보다.

T6에서 1D 결과를 먼저 본 뒤 3D를 새로 만들면 3D 비교는 사후 exploratory다. confirmatory 3D를
주장하려면 새로운 외부 참외 batch 또는 T6를 열기 전 다차원 정책 동결이 필요하다.

## 9. 구현 및 검토 범위

기존 7+1 sequence-v2와 실험 원본은 보존하고 opt-in sequence-v3를 만든다.

1. 16개 반복 질량 입력·검증, deterministic stratified 10/6 split, hash manifest.
2. 가변 N Williams schedule: D10 11-step, T6 7-step, T-X 11~13개 extension.
3. G2 다중 하중 정적 수집과 actor feature/fallback manifest.
4. 실제 ROS `RobotAdapter`, 전용 collection launcher와 비이동 `--check`.
5. Marker/proprio timestamp join, fresh-frame dedup, spatial-bin auxiliary dataset.
6. production offline trainer, seed/checkpoint/normalizer/support/ensemble manifest.
7. Fixed-B/Adaptive-C paired evaluator와 pair-authoritative analyzer.
8. 2D/3D augmentation은 1D 경로와 dataset/provenance가 분리된 opt-in 후속 경로.
9. adversarial tests, clean archive import, source/workspace/installed parity, 설치본 `--check`.

코드 PASS, installed READY, live sensor readiness, 물리 안전과 과학적 결과는 각각 별도 gate다.
