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

## 활용

- `train.py --mode offline_sac` : 정제된 buffer로 offline 재학습
- `compare_policies.py` : 오염 버퍼(dirty99)와 정제 버퍼(clean82)로 각각 offline 학습한
  정책을 비교해, marker_lost 보상 오염이 정책에 미친 순효과를 정량화한다
- 다만 buffer가 작을 때는 capacity 한계 탓에 절대 보정값만 놓고 보면 SAC actor보다 **GP/BO 적합**(`gp_estimate.py`)이 더 믿을 만하다

---
*이 문서는 Phase B 방법론 문서에서 정지 bandit offline 학습에 필요한 배경만 추려 정리한 것이다.*
