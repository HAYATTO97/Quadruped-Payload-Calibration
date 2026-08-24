# Phase 1 Stage A 보고 — /home/cv_test/chamdog_ws/results/payload_rl_stationary/sitea_4.0m_o100_20260821_v1

- 표본: success 100 행 / buffer 100
- action box: offset_y ∈ ±0.040 m

## GP coverage gate — **FAIL**

| # | 검사 | 값 | 문턱 | 판정 |
|---|---|---|---|---|
| 1 | y* 95% CI 반폭 | 0.0054 | 0.0050 | **FAIL** |
| 2 | GP - 선형 zero crossing 차이 | 0.0003 | 0.0050 | PASS |
| 3 | 후보 ±0.02 양쪽 표본 | 21.0000 | 5.0000 | PASS |
| 4 | first/last half y* 차이 | 0.0148 | 0.0050 | **FAIL** |
| 5 | 후보의 action box 여유 | 0.0158 | 0.0020 | PASS |

### 추정
- 선형: slope -3.002 ± 0.249, resid sd 0.0579, R² 0.597
- **y\* (선형) = -0.0246 ± 0.0028** (95% CI 반폭 0.0054)
- y\* (GP) = -0.0242, 95% CI [-0.0378, +0.0144]
- 2차항 +4.50 (t=+0.38)
- 5-fold CV: resid sd 0.0592, R² 0.574
- 전반 y\* -0.0330 ± 0.0048 / 후반 -0.0182 ± 0.0031
- bracketing: 왼쪽 21 / 오른쪽 25

## C 정책

| step | update | alpha | det dy 평균 | sd | 포화률 |
|---|---|---|---|---|---|
| 25 | 300 | 0.328 | -0.0019 | 0.0002 | 0.00 |
| 50 | 1050 | 0.423 | -0.0036 | 0.0001 | 0.00 |
| 75 | 1800 | 0.534 | -0.0034 | 0.0003 | 0.00 |
| 100 | 2550 | 0.663 | -0.0041 | 0.0004 | 0.00 |

### 보상모형 hold-out (5-fold, gamma=0 이라 Q≡r)

| 특징 | RMSE | R² |
|---|---|---|
| 상수 기준선 | 0.4554 | 0.000 |
| action_y_only | 0.3857 | +0.283 |
| action_only | 0.3936 | +0.253 |
| state_plus_action | 0.3951 | +0.247 |
| state_only | 0.4446 | +0.047 |

- 살아있는 state 차원 29/35 (상수 6)
- C_LEARNING_GATE: **FAIL**

