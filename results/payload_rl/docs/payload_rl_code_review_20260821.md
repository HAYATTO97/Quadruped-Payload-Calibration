# payload_rl 코드 리뷰 — O100 적합·재학습 노트북 (2026-08-21)

- **날짜**: 2026-08-21
- **요청자/배경**: 사용자. Codex 가 `notebooks/sitea_o100_fit_retrain_validate_20260821.ipynb`
  와 `tools/summarize_o100_offline_retrain.py` 를 작성했고, 실행 전에 문제가 없는지 확인 요청.
- **브랜치**: `feat/measurement-tooling-20260803` (HEAD `d445836`, 리뷰 대상은 전부 미커밋)
- **검토 대상**
  - `notebooks/sitea_o100_fit_retrain_validate_20260821.ipynb` (15셀, 소스 171행) — Codex 신규
  - `tools/summarize_o100_offline_retrain.py` (10,257 B) — Codex 신규
  - 의존하는 기존 코드: `payload_rl/payload_rl/train.py`, `tools/checkpoint_manifest.py`,
    `tools/analyze_phase1_online100.py` (Claude 작성)
- **검토자**: Claude Code. **이 리뷰에서 코드는 수정하지 않았다.**

## 0. 총평

파이프라인은 실제로 돈다. 스모크로 체인 전체를 실행해 확인했다(§5). CLI 인자 14개, 체크포인트
글롭 규칙, 해시 가드가 전부 실제 코드와 일치한다. **결함은 코드 버그가 아니라 검증 설계에 있고,
그중 2건은 판정을 뒤집을 수 있다.** 실행 자체는 안전하다(ROS·로봇 미접촉, 공식 C 불변).

| # | 이슈 | 심각도 | 조치 주체 |
|---|---|---|---|
| 1 | 무작위 분할 + 분산이 한 표본에 집중 → 기준선이 5.4배 흔들림 | **치명** | train.py + 노트북 |
| 2 | 시간 분할 없음 (세션 내 표류와 충돌) | **치명** | 노트북 |
| 3 | 선택 기준이 08-11 에 폐기된 val critic MSE | 높음 | train.py + summarize |
| 4 | 정책 품질(y\* 대비 거리·예측 \|bias\|)을 아무 데서도 안 잼 | 높음 | summarize |
| 5 | cell 11 재개 가드 비대칭 — 덮어쓴다 | 낮음 | 노트북 |
| 6 | hidden 128 단일축 | 낮음 | 노트북 |
| 7 | action box 가 물리 box(±0.04)보다 넓음 | 낮음 | train.py |
| 8 | seed 민감도가 분할 운과 교락 | 낮음 | #1 과 동일 처방 |
| 9 | 문서 수치 2개 오류 (CPU/GPU, 소요시간) | 낮음 | 노트북 |
| 10 | manifest `--steps` 가 step_limit 이고 early-stop step 미기록 | 낮음 | 노트북 |

---

## 1. [치명] 무작위 분할 + 분산이 한 표본에 집중

**문제.** O100 보상은 **단일 표본이 총분산의 30.2%**, 5개가 51.9% 를 차지한다.
그래서 상수예측 기준선 MSE 가 split seed 에 따라 **5.4배** 흔들린다.

| split seed 20개 | 기준선 MSE |
|---|---|
| 최소 | 0.0836 |
| 중앙 | 0.1985 |
| 최대 | 0.4535 |
| **seed 42 (노트북 기본)** | **0.4627 — 거의 최대 = 가장 관대한 분할** |

`summarize_o100_offline_retrain.py` 는 seed 별 `critic_gate` 와 `val_r2` 를 한 표에 나란히 놓고
`aggregate.pass_count` 를 센다. 기준선이 seed 마다 다르므로 **이 표는 학습 가능성이 아니라
분할 운을 센다.** 세 seed 의 PASS 개수는 해석할 수 없다.

**클리핑은 처방이 아니다.** 최저 보상 5건은 다음과 같이 전부 최적점 반대편(y>+0.01)이다 —
물리적으로 정당한 신호이고, `train.py` 주석이 경고하는 08-19 pose-flip 외란과 성질이 다르다.

| episode | reward | offset_y | d_lat_rms | bias |
|---|---|---|---|---|
| 32 | −3.191 | +0.0378 | 0.3310 | −0.2855 |
| 3 | −2.111 | +0.0370 | 0.2831 | −0.2446 |
| 31 | −1.631 | +0.0275 | 0.2287 | −0.1935 |
| 12 | −1.619 | +0.0290 | 0.2636 | −0.2392 |
| 10 | −1.548 | +0.0100 | 0.2088 | −0.1910 |

`--reward-clip` 을 쓰면 참 신호를 자르게 된다. 노트북이 클리핑을 안 쓰는 것은 **옳은 선택**이다.
따라서 분산 집중은 제거할 수 없고 **분할 설계로만** 다뤄야 한다.

**수정 방향.** 분할을 전 seed 공통으로 고정하고 seed 는 network init·batch 추출에만 쓴다.
`train.py:main()` 은 `np.random.seed(args.seed)` 와 `train_val_split(data, val_ratio, args.seed)`
에 같은 값을 넘기므로 **`--split-seed` 를 분리해야 한다.** 대안은 5-fold CV 로 전 표본 사용.

## 2. [치명] 시간 분할이 없다

**문제.** 같은 날 확인된 세션 내 표류(`bias ~ y + time` 의 time 계수 t=+3.06,
`worklog/2026-08-21.md` 15:35) 때문에 무작위 분할은 시간 이웃을 학습 집합에 넣는다.
같은 ridge(state+action) 로 두 분할을 실측 비교하면:

| 분할 | 기준선 MSE | R² |
|---|---|---|
| 무작위(seed 42) | 0.4627 | +0.322 |
| **시간 (앞 80 / 뒤 20)** | **0.0935** | +0.351 |

R² 는 비슷해도 **기준선이 5배 달라 "기준선을 이겼다" 의 의미가 완전히 다르다.**
미래 세션 일반화를 묻는다면 시간 분할이 정직한 쪽이다.

**수정 방향.** 무작위·시간 두 분할을 나란히 보고한다. 시간 분할에서 기준선을 못 이기면
"이 자료로 학습된 정책이 이후 시점에 통한다" 는 주장을 하지 않는다.

## 3. [높음] 선택 기준이 08-11 에 폐기된 val critic MSE

**문제.** `train.py:299-302` 는 `val_mean = 0.5*(val_q1+val_q2)` 가 개선될 때만 `_best.pt` 를
저장하고, `summarize` 의 `critic_gate` 도 그 MSE 를 상수 기준선과 비교한다. 그런데 08-11 에
사용자가 이 기준을 폐기하고 **"hold-out 보상모형으로 정책 품질을 재고 그걸로 선택"** 으로
대체하기로 확정했다(메모리 `payload-rl-bandit-positioning`). 근거는 Q 회귀 정확도와 argmax
위치가 별개라는 실측 — 상태 20개 중 **85% 가 Q 최대점이 행동 격자 끝(−8.6 cm)에 붙어** 있었다.

추가로 `best_val` 은 같은 20점 val 에 대한 최대 30회 평가의 **최소값**이므로 낙관 편향이 있다.
`--require-beat-baseline` 은 노트북에서 사용하지 않으므로 FAIL 도 경고만 남고 통과한다.

**수정 방향.** 보상모형 정책평가로 `_best` 선택과 gate 를 교체한다. 구현은 이미 확정돼 있다 —
`d_lat²` 를 `[1, dy, dy²]` 에 선형회귀 → `r̂ = −14·d̂² − 0.5·(|dx|+|dy|+|dm|)`, train fold 에서만
적합, val fold 상태에서 정책 평가.

## 4. [높음] 정책 품질을 아무 데서도 안 잰다

**문제.** `summarize` 가 내는 것은 `det_action_mean/sd/min/max`,
`behavior_support_inside_frac`, `saturation_frac` 뿐이다. **y\* 대비 거리도, 예측 \|bias\| 도
없다.** 그래서 critic gate PASS 인 정책이 실제로는 최적점의 17% 지점이어도 표에서 드러나지
않는다 — **공식 온라인 C 가 정확히 그 경우다** (dy −0.0041, y\* −0.0246).

**수정 방향.** 같은 날 확정된 응답모형 `bias = −0.07374 − 3.00210·y` (resid sd 0.0579,
`results/payload_rl/docs/phase1_20260821/stage_a_report.json`) 를 써서 표에 두 열을 추가한다.

```
predicted_bias   = -0.07374 - 3.00210 * det_dy
distance_to_ystar = det_dy - (-0.0246)
```

참고값: 온라인 C dy −0.0041 → 예측 \|bias\| 0.061 / y\* 에서는 ~0.00.
스모크에서 SAC critic 이 R² +0.661 로 같은 분할의 ridge +0.322 를 크게 이겼으므로
**critic gate 는 전 seed PASS 가 유력하고, 그래서 더 무정보하다.** 이 두 열이 없으면
"PASS 3/3" 이 "학습이 됐다" 로 오독된다.

## 5. [낮음] cell 11 재개 가드 비대칭 — 덮어쓴다

```python
if SUMMARY_JSON.exists() and ALLOW_EXISTING_OUTPUT:
    print('[resume] ...')
else:
    run([...])            # ← 존재 + ALLOW=False 면 여기로 와서 덮어쓴다
```

cell 1 주석("기존 파일을 덮어쓰지는 않음")과 cell 6 패턴(`raise FileExistsError`)에 어긋난다.
파생 산출물이라 피해는 작지만 계약이 어긋난다. cell 6 과 같은 형태로 맞출 것.

## 6. [낮음] hidden 128 단일축

08-11 에 폭 단조 효과가 실측돼 있다 — hidden 16/32/128/256 → dy −0.42/−1.57/−3.64/−6.21 cm
(참 최적 −2.15). 노트북 목적에 "학습 가능성" 이 들어 있는데 128 만 보면 **"offline SAC 가 못
배운다" 와 "128 이 n=100 에 과파라미터화다" 를 가를 수 없다.** 비용은 seed 당 약 11분이므로
16/32/128 × 3 seed = 9런 약 100분.

## 7. [낮음] action box 가 물리 box 보다 넓다

`train.py:_action_bounds_from_data(margin=0.05)` 는 버퍼 action min/max 에 span 5% 를 더한다.
스모크 실측 출력: `low=[-0.0436 -0.0427 -2.072] high=[0.0411 0.0428 2.153]`.
물리 box 는 `ss_delta_xy_range=0.04` 이므로 **±0.04 를 넘는 행동을 낼 수 있고 배포 시 clip 된다.**
또한 온라인 C 의 `action_scale=[0.04,0.04,2.0]` 과 축이 달라 seed 간 편차를 온라인 C 와
같은 자에서 읽을 수 없다. 진단 목적이면 허용 가능하지만 보고서에 명시해야 한다.

## 8. [낮음] seed 민감도가 분할 운과 교락

`train.py` 가 `args.seed` 를 분할·init·배치추출에 모두 쓴다. 3 seed 차이는 학습 확률성과
분할 운의 합이다. #1 의 `--split-seed` 분리로 같이 해결된다.

## 9. [낮음] 문서 수치 2개 오류

| 노트북 서술 | 실측 |
|---|---|
| "Jetson CPU에서 대략 10~20분" | 실제 `device=cuda` (train.py 가 GPU 사용) |
| 3 seed 10~20분 | 1500 step 에 65 s → 15000 step 은 seed 당 약 11분, 3 seed 약 33분 (early stop 없으면) |

## 10. [낮음] manifest 의 steps 의미

cell 9 가 `checkpoint_manifest.py --steps 15000` 을 넘기는데 이는 `step_limit` 이고 best ckpt 의
실제 update 수와 다르다. `--early-stop-step` 을 쓰지 않는다. 단 manifest 는 ckpt 에서 읽은
`checkpoint_updates` 를 따로 기록하므로 복원은 가능하다.

---

## 잘 된 것 (변경하지 말 것)

- **cell 4 fail-closed 가드** — 경로 존재, `sample_count==100`, `state_dim==35`, manifest 의
  buffer/checkpoint 경로 일치, **buffer·ckpt SHA256 재검증**, 출력 경로 충돌 거부, 버퍼 전 배열
  finite 검사. 이 수준의 입력 검사는 이 저장소에서 모범 사례다.
- **`summarize.train_val_baseline` 이 train.py 의 분할·기준선을 정확히 재현** — 둘 다
  `np.random.RandomState(seed)` + `perm[:n_val]`. 수치로 확인: seed 42 → 0.4627, train.py
  실행 출력 `상수예측 기준선 val MSE = 0.4627` 과 일치.
- **`stem = name.removesuffix('_best.pt')`** 가 `train.py:_prepare_outputs` 의
  `{tag}_{ts}.pt` / `{tag}_{ts}.csv` 규칙과 정확히 맞는다.
- 공식 C 불변·자동 승격 금지가 코드와 문서 양쪽에서 지켜진다. duplicate seed 거부.
- reward clipping 미사용이 이 자료에서는 옳다(§1).
- `--hidden` 을 명시해 06-12~08-11 무효화의 원인이던 hidden 불일치를 피한다.

## 미수정 사항

**이 리뷰에서 코드를 고치지 않았다.** 대상 파일 2개가 Codex 작성분이고, #1·#3·#7 은
`train.py`(공용 학습 경로)와 `summarize` 양쪽을 건드리므로 합의가 필요하다.
`train.py` 를 수정하면 Site-A 3D 회귀와 melon sequence-v2 통합 smoke 를 다시 돌려야 한다
(작업지시서 §9 말미 규정).

즉시 고칠 수 있는 것: #5(cell 11 가드), #9(문서 수치), #10(manifest 인자).

## 검증 상태

| 항목 | 상태 |
|---|---|
| 노트북 CLI 인자 ↔ `train.py` argparse 대조 | 14개 전부 일치 확인 |
| 체크포인트/로그 글롭 규칙 | 일치 확인 |
| 버퍼 finite 검사 (`dones` bool 포함) | `np.isfinite` bool 배열 정상 동작 확인 |
| 기준선 재현성 | seed 42 에서 tool 계산 = train.py 출력 (0.4627) |
| **스모크 실행** | `--steps 1500 --seed 42 --hidden 128` 실제 실행 → `best val MSE=0.1568 기준선=0.4627 R²=+0.661 PASS`. 산출물은 scratchpad 에만 씀 |
| 전체 15000 step × 3 seed | **미실행** |
| `summarize_o100_offline_retrain.py` 실행 | **미실행** (manifest 가 없어 아직 못 돌림) |
| 시간 분할·분할 seed 분산 | ridge 대리모형으로 실측 (§1, §2). SAC 로는 미검증 |

## 참조

- `worklog/2026-08-21.md` 15:50 항목 (이 리뷰의 시간순 기록), 15:35 (세션 내 표류 근거)
- `results/payload_rl/docs/phase1_stage_a_result_for_codex_20260821.md` (Stage A 결과 인계)
- `results/payload_rl/docs/phase1_20260821/stage_a_report.json` (응답모형 계수 출처)
- 메모리 `payload-rl-bandit-positioning` (#3 의 폐기 근거), `payload-rl-ystar-drifts` (#2)
