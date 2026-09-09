# Site-A C축 hidden ablation

- verdict: **SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED**
- buffer SHA256: `d10332e940f20ecd702aa046e9cb09471f4e2818b03ac9743470ab339ff22f70`
- scope: hardware-free diagnostic only; no checkpoint promotion

| states | hidden | primary median (m) | predicted |bias| median (m) | median dy (m) | min support | max dy saturation |
|---|---:|---:|---:|---:|---:|---:|
| all | 16 | 0.01580 | 0.04755 | -0.04040 | 0.000 | 0.000 |
| all | 32 | 0.01612 | 0.04852 | -0.04072 | 0.000 | 0.000 |
| all | 128 | 0.01467 | 0.04415 | -0.03927 | 0.000 | 0.000 |
| temporal-val | 16 | 0.01581 | 0.04758 | -0.04041 | 0.000 | 0.000 |
| temporal-val | 32 | 0.01618 | 0.04868 | -0.04078 | 0.000 | 0.000 |
| temporal-val | 128 | 0.01500 | 0.04515 | -0.03960 | 0.000 | 0.000 |

- all-state best hidden: `128`
- temporal-val best hidden: `128`
- h128 대비 중앙 개선: `N/A` (best hidden 이 128 — 비교 대상 없음)
- seed별 개선 방향 일치: `N/A` (비교 대상 없음)
- 판정 gate: 작은 hidden의 개선 >=0.005 m, 2/3 seed 같은 방향, temporal-val best 일치.
