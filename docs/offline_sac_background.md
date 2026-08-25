# Offline SAC 배경 — γ=0 bandit

정지 보정(stationary)은 한 trial이 "정지 → 보정 action 1회 → 전진 → d_lateral 측정"으로
끝나는 **horizon=1 bandit** 문제다 (γ=0). 이 구조 덕분에 offline 학습이 일반 RL보다 훨씬 단순하다.
offline 단계(`train.py`의 `offline_sac` 모드, `compare_policies.py`)는 바로 이 성질을 활용한다.

## 오프라인 학습 정의

환경과 상호작용하지 않고 고정된 replay buffer만으로 policy를 학습한다. 로봇 없이 PC에서 돌린다.
온라인 수집(`sac_calibrator` stationary 모드)으로 모아 둔 `(θ, |d_lateral|)` buffer를 그대로 다시 쓴다.

## γ=0 bandit이 특별한 이유

일반 offline RL이 어려운 진짜 이유는 Bellman target을 계산할 때 buffer에 없는 action까지 평가하면서
Q가 폭주하는 **OOD(out-of-distribution) extrapolation** 문제 때문이다.

```
γ > 0:   y = r + γ · Q_target(s', π(s'))   ← OOD action 평가 → 위험
γ = 0:   y = r                              ← 단순 supervised regression
```

γ=0이면 target term이 통째로 사라져 `Q(s,a) ≈ r`을 맞추는 **단순 Q regression** 문제가 된다.
그래서 CQL / BCQ / IQL 같은 pessimism(보수화) 장치를 쓸 필요가 없다.

## 구현

- `SACAgent(gamma=0.0)`로 만들면 target term이 자동으로 0이 된다
- `critic_target` soft update는 그대로 둬도 무해하다 (γ=0이라 계산에 쓰이지 않음)
- 온라인용 `agent.py` / `train.py`를 거의 그대로 다시 쓴다 (online과 offline이 같은 코드)

## 수집 정책과 오프라인 목표 정책의 네트워크 폭

replay buffer를 만든 **수집 정책(behavior policy)** 과 고정 buffer로 새로 학습하는
**오프라인 목표 정책(target policy)** 은 서로 다른 정책이다. buffer에는 actor/critic의
가중치나 hidden 폭이 아니라 `(state, action, reward, next_state)` transition이 저장된다.
따라서 수집 당시 actor/critic이 `hidden=256`이었거나 warmup 구간의 random action이
포함됐더라도, 같은 buffer로 `hidden=16,32,64,128,256` 후보를 각각 학습해 선택할 수
있다. 이는 SAC의 off-policy 학습 정의와 모순되지 않는다.

과거의 `hidden=256`은 일반적인 코드 기본값이었으며, 그 값 자체가 현재 B장소 데이터에
대해 최적이라는 사전 검증 결과를 뜻하지 않는다. 이번 최종 정책은 다음 절차로 정한다.

1. B장소에서 이미 수집한 고정 buffer를 사용한다. 폭 선택을 위해 데이터를 새로
   수집하지 않는다.
2. 사전에 정한 폭 후보 `16,32,64,128,256`을 동일한 `5-fold x 3-seed` OPE 절차로
   비교한다.
3. 평균 OPE와 fold/seed 변동성이라는 동일 기준으로 35D 폭 하나를 선택하고 고정한다.
4. 선택된 폭으로 새 checkpoint를 재학습한다.
5. 폭과 checkpoint를 고정한 뒤, 학습과 폭 선택에 사용하지 않은 4 m 및 8 m 실제
   주행으로 일반화 성능을 검증한다.
6. 실제 주행 결과를 본 뒤 폭을 다시 고르지 않는다. 변경이 필요하면 기존 결과는
   탐색 결과로 분리하고 새 평가를 별도로 수행한다.

이 절차가 답하는 질문은 "수집 당시 256 온라인 정책 자체가 얼마나 좋은가"가 아니라,
"고정된 수집 buffer로 만든 후보 중 사전 정의된 절차로 선택한 최종 오프라인 정책이
새 실제 주행에서 일반화되는가"이다. 전자를 주장하려면 당시 256 checkpoint를 별도
조건으로 그대로 평가해야 한다.

표본이 100개로 작으므로 선택 결과는 신경망 폭의 보편적인 최적값으로 주장하지 않는다.
보고서에는 **이 buffer, 후보군, 선택 기준 안에서 채택된 폭**이라고 한정하고, 같은
100개가 학습과 폭 선택에 사용됐다는 사실을 명시한다. 최종 4 m/8 m 결과는 폭 선택에
되먹임하지 않는 독립 외부 검증으로 보고한다.

평가 시에는 checkpoint에 기록된 hidden 구조와 action scale로 agent를 구성해야 한다.
구조 불일치나 load 실패 상태에서 평가를 계속해서는 안 되며, `eval_mode`에서는 이를
치명 오류로 처리한다. 과거 무효 평가처럼 checkpoint load 실패 후 무작위 정책이
실행되는 결과는 최종 검증으로 인정하지 않는다.

## 활용

- `train.py --mode offline_sac` : 정제된 buffer로 offline 재학습
- `compare_policies.py` : 오염 버퍼(dirty99)와 정제 버퍼(clean82)로 각각 offline 학습한
  정책을 비교해, marker_lost 보상 오염이 정책에 미친 순효과를 정량화한다
- 다만 buffer가 작을 때는 capacity 한계 탓에 절대 보정값만 놓고 보면 SAC actor보다 **GP/BO 적합**(`gp_estimate.py`)이 더 믿을 만하다

---
*이 문서는 Phase B 방법론 문서에서 정지 bandit offline 학습에 필요한 배경만 추려 정리한 것이다.*
