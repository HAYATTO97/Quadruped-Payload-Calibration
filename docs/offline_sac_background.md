# Offline SAC 배경 — γ=0 bandit

정지 보정(stationary)은 한 trial이 "정지 → 1회 보정 action → 전진 → d_lateral 측정"으로
끝나는 **horizon=1 bandit** 문제다 (γ=0). 이 구조 덕분에 offline 학습이 일반 RL보다 훨씬 단순해진다.
6월 파이프라인의 offline 단계(`train.py`의 `offline_sac` 모드, `compare_policies.py`)는 이 성질에 기반한다.

## 오프라인 학습 정의

환경 interaction 없이 고정된 replay buffer만으로 policy를 학습한다. 로봇이 필요 없고 PC에서 수행한다.
온라인 수집(`sac_calibrator` stationary 모드)으로 모은 `(θ, |d_lateral|)` buffer를 그대로 재사용한다.

## γ=0 bandit이 특별한 이유

일반 offline RL이 어려운 근본 원인은 Bellman target에서 buffer에 없는 action을 평가하며
Q가 폭주하는 **OOD(out-of-distribution) extrapolation** 문제다.

```
γ > 0:   y = r + γ · Q_target(s', π(s'))   ← OOD action 평가 → 위험
γ = 0:   y = r                              ← 단순 supervised regression
```

γ=0이면 target term이 사라져 `Q(s,a) ≈ r`의 **단순 Q regression** 문제가 된다.
따라서 CQL / BCQ / IQL 같은 pessimism(보수화) 장치가 필요 없다.

## 구현

- `SACAgent(gamma=0.0)`로 생성 → target term 자동으로 0
- `critic_target` soft update는 남겨도 무해 (γ=0이라 계산에 안 쓰임)
- 온라인용 `agent.py` / `train.py`를 거의 그대로 재사용 (online ↔ offline 동일 코드)

## 6월 활용

- `train.py --mode offline_sac` : 정제된 buffer로 offline 재학습
- `compare_policies.py` : 오염 버퍼(dirty99) vs 정제 버퍼(clean82)로 각각 offline 학습한
  정책을 비교해, marker_lost 보상 오염의 순효과를 정량화
- 단, 소규모 buffer에서는 capacity 한계로 절대 보정값은 SAC actor보다 **GP/BO 적합**(`gp_estimate.py`)이 신뢰도 높음

---
*이 문서는 2026-04-24 Phase B 방법론 문서에서 정지 bandit offline 학습에 필요한 배경만 추려 정리한 것이다.*
