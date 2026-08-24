# Site-A C축 hidden ablation

- verdict: **SMALLER_HIDDEN_BENEFIT_NOT_ESTABLISHED**
- buffer SHA256: `d10332e940f20ecd702aa046e9cb09471f4e2818b03ac9743470ab339ff22f70`
- scope: hardware-free diagnostic only; no checkpoint promotion

| states | hidden | primary median (m) | predicted |bias| median (m) | median dy (m) | min support | max dy saturation |
|---|---:|---:|---:|---:|---:|---:|
| all | 16 | 0.01632 | 0.04912 | -0.04092 | 0.000 | 0.000 |
| all | 32 | 0.01608 | 0.04839 | -0.04068 | 0.000 | 0.000 |
| all | 128 | 0.00934 | 0.02815 | -0.03394 | 0.890 | 0.000 |
| temporal-val | 16 | 0.01633 | 0.04914 | -0.04093 | 0.000 | 0.000 |
| temporal-val | 32 | 0.01608 | 0.04839 | -0.04068 | 0.000 | 0.000 |
| temporal-val | 128 | 0.00635 | 0.01917 | -0.03095 | 0.000 | 0.000 |

- all-state best hidden: `128`
- temporal-val best hidden: `128`
- h128 대비 중앙 개선: `N/A` (best hidden 이 128 — 비교 대상 없음)
- seed별 개선 방향 일치: `N/A` (비교 대상 없음)
- 판정 gate: 작은 hidden의 개선 >=0.005 m, 2/3 seed 같은 방향, temporal-val best 일치.
