# sitea_4.0m_r120_20260828_v4 학습 전 분포 보고서

> 이 보고서는 사전등록된 정보 경계를 지킨다. 전체 120행에서는 행동만 공개하고,
> 결과(reward, d_lateral, terminal)는 P 0~71만 요약한다. S/H 결과는 봉인한다.

## 1. 완료·검열 회계

| 항목 | 값 |
|---|---:|
| valid retained | 120 |
| attempted | 122 |
| censored | 2 |
| verdict | `complete` |
| incomplete_for_training | `false` |

## 2. 전체 retained 행동 분포 (결과 미사용)

| 축 | 평균 | SD | 최소 | 중앙값 | 최대 | 균등이론 SD | 10-bin entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| dx | -0.0004 | 0.0242 | -0.0397 | 0.0020 | 0.0397 | 0.0231 | 0.983 |
| dy | -0.0007 | 0.0342 | -0.0557 | 0.0005 | 0.0594 | 0.0346 | 0.981 |
| dmass | -0.1125 | 1.1220 | -1.9825 | -0.2146 | 1.8768 | 1.1547 | 0.991 |

### 유한표본 균등 기준선 (고정 seed Monte Carlo)

| 축 | 관측 평균 z | 관측 SD z | SD null 95% | 관측 entropy | entropy null 95% |
|---|---:|---:|---|---:|---|
| dx | -0.19 | 1.22 | [0.0212, 0.0249] | 0.983 | [0.965, 0.995] |
| dy | -0.20 | -0.28 | [0.0317, 0.0374] | 0.981 | [0.965, 0.995] |
| dmass | -1.07 | -0.66 | [1.0591, 1.2446] | 0.991 | [0.965, 0.995] |

기준선은 축별로 사전 고정된 seed와 20,000회 시뮬레이션을 쓴다. 관측 SD와 entropy는 모두 120회 균등 무작위 표본에서 기대되는 범위와 함께 해석한다.
전체 행동을 보는 것은 결과를 이용한 선택이 아니라 사전등록 seed가 만든 behavior schedule의 유한표본 coverage를 확인하는 절차다.

### 검열된 시도

| draw | trial_uid | outcome | dx | dy | dmass |
|---:|---:|---|---:|---:|---:|
| 39 | 40 | crash_unresolved | -0.0288 | -0.0530 | -1.4637 |
| 87 | 88 | marker_lost | -0.0192 | 0.0467 | -1.9277 |

## 3. P(0~71) 결과 분포 — 학습 진단에만 사용

| 지표 | n | 평균 | SD | 최소 | Q25 | 중앙값 | Q75 | 최대 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 비-cliff d_lateral (cm) | 65 | 13.8757 | 7.6198 | 2.1603 | 8.4107 | 12.4935 | 19.8787 | 29.9892 |
| 비-cliff reward | 65 | -0.8657 | 0.4530 | -2.2487 | -1.1645 | -0.8914 | -0.4324 | -0.1071 |

P end reason: `d_lateral_limit` 7, `stationary_trial` 65

주 요약은 비-cliff 정상행이다. terminal 7행은 유효한 안전 실패 transition이라 P의 raw reward 학습에서는 제거하지 않지만, 서로 다른 metric을 섞은 pooled 평균으로 시간 개선을 주장하지 않는다.

`d_lateral_limit` 의미: live 순간 terminal 5건, settle forward-buffer max_abs 2건.

| P end reason | n | d_lat 평균(cm) | d_lat SD(cm) | reward 평균 | reward SD |
|---|---:|---:|---:|---:|---:|
| d_lateral_limit | 7 | 59.0830 | 1.1537 | -26.9068 | 0.9729 |
| stationary_trial | 65 | 13.8757 | 7.6198 | -0.8657 | 0.4530 |

### P 내부 시간창 (각 24행)

| 창 | retained index | 비-cliff n | 비-cliff d_lat 평균(cm) | SD(cm) | reward 평균 | terminal |
|---|---|---:|---:|---:|---:|---:|
| P1 | 0~23 | 21 | 13.7518 | 7.7319 | -0.8560 | 3 |
| P2 | 24~47 | 20 | 13.3152 | 7.4767 | -0.8559 | 4 |
| P3 | 48~71 | 24 | 14.4511 | 7.9225 | -0.8824 | 0 |

비-cliff 전반 48행−후반 24행 평균 차이는 -0.9123 cm (SE 1.9983 cm, t=-0.46)다. 검출된 개선 추세가 아니라 평평한 진단 결과로 해석한다.

### 중단·검열 caveat

- 전원 차단 draw 39은 retained index 38/39 사이(P2)에 있다.
- `SS_REF_REFRESH`는 121회다. retained 120회와 marker_lost 1회는 trial별 기준선을 새로 고정했고, crash attempt는 refresh에 도달하지 않았다.
- marker_lost는 1/122건이다. ignorability는 보장되지 않고 편향 방향도 미확정이다. 빈도는 낮지만 영향 크기는 관측되지 않았다.
- 근거리 marker_lost 회계는 nominal limit-over 단일 snapshot도 censor할 수 있으나, 동결된 3연속 검출 cliff 기준이 입증된 것은 아니다. v4를 소급 재라벨하지 않는다.

### 사전등록 이탈 공개

- S 시점 censored attempt 응답의 조기 노출 기록: `20260828_173500_user_authorized_s_window_censor_contamination_note.md` (recorded=true).
- 노출 값은 이 보고서·후보 설계·선택·게이트에 사용하지 않았고, 보고서에 값이나 response 열을 추가하지 않았다. B/C 계약과 S/H 봉인은 바뀌지 않는다.

## 4. 봉인 상태

- S 72~95: 행동만 표시. reward/d_lateral/end_reason 요약은 생성하지 않음.
- H 96~119: 행동만 표시. B/C 동결 후 1회 gate 전까지 결과를 열지 않음.
- 이 보고서는 후보 순위, 최적 행동 또는 정책 성능을 주장하지 않음.

## 5. 산출물

- `action_distribution.png`: 전체 행동·시도/보존·P/S/H 행동 순서
- `p_outcome_distribution.png`: P-only d_lateral/reward/시간순 분포
- `behavior_actions.csv`: 전체 120행 행동만 포함
- `p_outcomes.csv`: P 72행 결과만 포함
- `censored_attempts.csv`: 검열된 2개 시도
- `summary.json`: 기계 판독용 동일 요약
