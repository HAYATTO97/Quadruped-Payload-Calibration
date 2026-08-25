# 고정 무게 fresh O100 보상·측정·수집 방식 통합 검토

**상태: 2026-08-24 사용자 결정으로 현행 RMS 보상·h128 baseline·x+-0.04/y+-0.06을 고정했다.**
**warmup=32도 사용자 결정으로 고정됐다. sync/build, ROS 실행과 물리 수집은 별도 승인 전 미확정이다.**

- 작성일: 2026-08-24
- 범위: Site-A 고정 무게 단계 종료와 참외 단계 전환 전 fresh O100
- 근거: Claude Code의 reward/warmup/1-step-bandit 분석, Codex의 코드·Git·동결 O100·raw Marker frame 독립 검토
- 정본 역할: `experiment_design_writeup_draft.md`의 2026-08-20 초기 수집안 중 다음 O100 관련 부분을 보충한다. 기존 실측 결과를 소급 변경하지 않는다.

## 1. 질문에 대한 통합 답변

endpoint/drift가 RMS보다 `offset_y`에 선명하게 반응한 진단은 유효하지만, 서로 다른 물리 목표를
최적화하며 새 보상은 별도 독립 수집 없이는 온라인 효과를 주장할 수 없다. 고정 무게를 빨리
마무리하고 과거 실험과 직접 비교하기 위해 사용자는 **현행 RMS 보상을 그대로 유지**하기로 했다.

- 주 학습 보상: 현행 `d_lat_rms^2` 기반 식, action cost와 soft-boundary 유지
- 모델 폭: h128을 사전 고정 baseline으로 유지, 64/256 추가 sweep 제외
- 행동 상자: x `+-0.04 m`, y `+-0.06 m`
- `d_lat_end`, `drift_cm_per_m`, `resid_sd`, `max_abs`: 사후 진단·안전 지표로만 사용
- fresh 결과를 본 뒤 endpoint/drift 보상으로 소급 변경하거나 같은 자료로 최종 보상을 다시 고르지 않음

## 2. 현재 구현에서 실제로 학습하는 것

stationary trial은 행동 한 번 뒤 모든 transition을 `terminal=True`로 저장한다. SAC target은

```text
y = r + (1-done) * gamma * Q_target = r
```

이므로 config의 `gamma` 값과 무관하게 bootstrap이 없다. 알고리즘 구현은 SAC지만 문제 구조는
**1-step bandit**이고 critic은 보상 회귀기다. 고정 무게에서는 상태도 거의 무정보이므로 현재
자료 범위에서는 사실상 1차원 `offset_y` 최적화에 가깝다.

현재 성공 trial의 reward는 다음과 같다.

```text
r = -alpha * d_lat_rms^2 - beta * action_cost - soft_boundary(d_lat_rms)
```

즉 `RMS`가 centering, 진행 중 drift, 보행 흔들림, 센서 잡음을 한 항에 섞는다. 최초 구현은 전진
전체 구간을 한 값으로 요약하고 부호 상쇄를 막기 위해 RMS를 사용했으며 코드 주석은 "노이즈에
견고"를 근거로 적었다. 그러나 다른 지표와 사전 비교해 RMS를 확정한 기록은 찾지 못했다.

## 3. 동결 O100에서 지표를 직접 비교한 결과

2026-08-21 동결 O100 성공 100행에 대해 각 지표를 `metric ~ 1 + offset_y`로 적합했다.

| metric | R2 | residual을 y로 환산한 sd | zero crossing |
|---|---:|---:|---:|
| `d_lat_rms` | 0.5203 | 0.02254 m | 정의하지 않음 |
| `d_lat_bias` | 0.5968 | 0.01929 m | -0.02456 m |
| `d_lat_end` | 0.8056 | 0.01153 m | -0.01741 m |
| `drift_cm_per_m` | **0.8552** | **0.00966 m** | -0.01548 m |

관찰 사실은 endpoint/drift가 이 O100에서 `offset_y` 효과를 RMS보다 선명하게 보였다는 것이다.
하지만 zero crossing이 bias와 7~9 mm 다르므로 지표 교체는 단순 노이즈 제거가 아니라
**최적화하려는 물리 목표의 변경**이다.

raw Marker log에서 trial당 forward 유효 프레임은 22~31개(중앙 27개)였고 `d_lat_end`는 마지막
0.25 m의 중앙 3개 프레임 평균이다. Claude가 위 표를 독립 재현하고 궤적 곡률이 y에 의존함을
확인했으며, Codex 재검산도 정성 판정을 유지했다. 이는 지표 교체가 단순 잡음 제거가 아니라 목표
변경임을 강화하므로 endpoint/drift는 이번 fresh O100의 reward로 승격하지 않는다.

## 4. 작은 오차를 강조하는 reward 형태

오차는 먼저 독립적으로 정한 물리 허용척도 `tau`로 나눠 `z=|error|/tau`처럼 무차원화한다.

| 후보 | 작은 오차 민감도 | 핵심 위험 |
|---|---|---|
| `z^2` | 낮음 | 현 제곱 보상과 같은 평탄화 |
| `z` | 높음 | 측정 잡음을 따라갈 수 있음 |
| `log(1+z)` | 높음 | 큰 오차가 포화됨 |
| `1-exp(-z)` | 높음 | 큰 실패들이 비슷해짐 |
| `z^p`, `1<p<2` | 중간 | p 선택이 추가 자유도 |
| `p<1` 또는 `-log(eps+z)` | 매우 높음 | 원점 특이성·noise chasing 때문에 비권고 |

동결 자료 MC 대리지표의 필요 표본/팔은 현 `RMS^2` 141, `bias^2` 80, `|bias|` 62였다.
BerHu는 사전 후보 구간에서 `|bias|`보다 낫지 않아 기각 권고됐다. 이 수치는 물리 성공 예측이
아니며 fresh O100의 coverage와 독립 검증을 대체하지 않는다.

사용자 결정에 따라 위 후보들은 후속 탐색 연구로만 남기고 이번 fresh O100에는 적용하지 않는다.

```text
주 학습 보상: 현행 RMS 제곱항 + 기존 action cost + 기존 soft-boundary
사후 진단   : endpoint, drift, residual, RMS 분해
안전        : max_abs 및 lateral-limit terminal event
```

따라서 reward 코드 변경과 endpoint 정지 후 로깅 추가는 이번 수집의 필수 작업이 아니다.

## 5. fresh O100의 목적 선택: warmup 32와 120

현재 launcher는 `warmup_steps=32`로 1~32 random, 33~100 policy 행동이다. 과거 08-20 기록에는
coverage를 위해 100개 전부 무작위로 만드는 `warmup_steps=120` 결정도 있으나, 08-21 실제 O100과
현재 프로젝트 계약은 온라인 behavior를 유지하는 32를 사용했다. 두 기록은 목적이 다르므로
120을 버그 수정처럼 자동 적용하지 않는다.

| 선택 | 실제 의미 | 장점 | 대가 |
|---|---|---|---|
| A. `warmup=32` | online 1-step bandit | 정책 탐색/활용을 검증 | reward를 수집 전에 동결해야 하며 coverage 실패·재수집 위험 |
| B. `warmup=120` | random design + offline fitted bandit | 동일 자료에서 reward 후보 비교, 양측 coverage에 유리 | 온라인 학습·탐색 주장을 포기 |
| C. 40 random + 60 online | 두 목적 혼합 | 양쪽을 일부 관찰 | 표류와 블록이 교락되고 외곽 coverage가 얇아 비권고 |

사용자는 **A, `warmup=32`**를 선택했다. 따라서 fresh O100은 1~32 random, 33~100 policy 행동인
온라인 1-step bandit 수집이며, 종료 후 동일 세션 buffer로 offline 학습·검증을 수행한다. 이 자료를
전구간 무작위 설계라고 부르지 않고 behavior source와 32→33 전환을 provenance에 남긴다.

## 6. 권고하는 최소 실행 순서

1. Claude가 x/y 비대칭 action range의 정규화·보상·agent·offline/OPE 전파를 감사하고 Codex가 독립 검증한다.
2. hidden h128, 현행 RMS reward, warmup32, x +-0.04/y +-0.06 계약을 launcher와 새 manifest에 고정한다.
3. sync/build 별도 승인 후 설치본 action-range 파라미터와 launcher `--check`를 검증한다.
4. 새 results directory와 `resume=false`로 fresh O100 100개를 수집한다.
5. 유효 100행, 양측 action coverage, reward 유한성, cliff/stale/clip과 endpoint/drift 진단을 검사한다.
6. 시간순 P/S/H 계약으로 **고정 RMS reward 하에서** 모형 후보를 선택하고 support 밖 후보는 승격하지 않는다.
7. 모든 SAC 후보가 부적격이면 1D response fit을 고정 anchor 후보로 사용하고 "고정 무게에서
   RL이 1D 적합을 이기지 못했다"고 결과를 그대로 보고한다.
8. 독립 고정 무게 실기 검증을 통과한 anchor만 참외 실험에 사용한다. 참외 held-out 결과로
   hidden 또는 reward를 다시 고르지 않는다.

## 7. 허용되는 주장과 금지되는 주장

- 허용: endpoint/drift가 과거 O100에서 y 식별력이 더 높았다.
- 금지: endpoint reward가 정책을 개선했다고 이미 검증됐다.
- 허용: 이번 fresh O100은 과거와의 비교 가능성을 위해 현행 RMS 보상을 사전 고정했다.
- 금지: fresh 결과를 본 뒤 endpoint/drift로 재라벨링해 confirmatory 최종 보상으로 바꾼다.
- 허용: +-0.06이 설계 대리지표상 판별 가능성을 높인다.
- 금지: +-0.06이면 O100 성공이 보장된다.
- 허용: `warmup=120`은 깨끗한 무작위 설계다.
- 금지: `warmup=120` 수집을 온라인 SAC 학습이라고 부른다.
- 금지: box, entropy 좌표, warmup, reward를 동시에 바꾼 fresh 결과를 특정 한 변경의 효과로 귀속한다.

## 8. 수집 전 남은 gate

reward, hidden, action 범위, warmup32는 결정됐다. 남은 것은 Claude 영향감사→Codex 독립 PASS,
사용자 승인 아래 sync/build, 설치본 launcher `--check`, 물리 preflight다. 이 gate들을 통과하기 전에는
fresh O100을 시작하지 않는다.
