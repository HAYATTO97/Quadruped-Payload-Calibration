# B 응답 복구 계약 (P 결측 `signed d_lat_bias`)

**마지막 실측 검증: 2026-09-01**

날짜 스탬프 없이 계속 갱신하는 기준 문서다. 검증 경위와 교차검증 왕복은 `worklog/` 와
`.agents/`(로컬 보관)에 있고, 여기에는 **재현에 필요한 계약과 동결값만** 둔다.

---

## 1. 문제 — 결측은 데이터 부재가 아니었다

`sitea_4.0m_r120_20260828_v4` 의 P 블록(0–71) 중 5행(uid 16/20/22/30/42)에서
`d_lat_bias` 를 포함한 전진 지표 7개가 전부 NaN 이었다. 원인은 측정 실패가 아니라
**metric extraction lifecycle 공백**이다.

- live `d_lateral_limit` abort 경로가 `stop_collecting()` 만 부르고
  `get_forward_phase_metrics()` 를 호출하지 않았다.
- `stop_collecting()` 은 `_collect_pos_list` 를 비우지 않고, frame CSV 에도 프레임이 남는다.

`tools/fit_b_offset.py` 는 P 72행 전부에 유한 response 를 요구하므로(사전등록 §2.1 에 cliff
제외 조항이 없다) 이 5행 때문에 B 가 fail-closed 됐다. 즉 **estimand 변경이 아니라 설계된
입력의 완성**이 필요한 상황이었다.

## 2. 복구 정의

```
bias = mean(d_lateral_raw)      # phase=forward ∧ marker_detected=1 ∧ used_in_average=1
```

이 필터가 런타임 표본과 같다는 근거: `stop_collecting()` 은 3σ MAD outlier rejection 을
적용하지만 stats 를 만든 `get_forward_phase_metrics()` 는 적용하지 않는다. 따라서
`used_in_average` 플래그(버퍼 삽입 여부)가 곧 metric 표본이다.

**검증** — P 정상 67행에서 `round(recon, 4) == stats` 가 **bias 67/67 · rms 67/67** 일치
(최대오차 `4.992593e-05` / `4.976503e-05 m`, stats `%.4f` 반올림 상한 `5.0e-05` 내).
`max_abs` 는 66/67(1건은 오차가 정확히 반올림 동률). 이 재현은
`tools/tests/test_p_bias_recovery.py` 가 fail-closed 계약으로 고정한다.

## 3. 조인 함정 — `episode_id` 는 `trial_uid` 다

`marker_frames_*.csv` 의 `episode_id` 는 stats 의 `episode` 열이 아니라 **`trial_uid`** 다
(`stationary_fsm.py` 의 `reset_for_new_episode(episode_id=self.node._trial_uid)`).
v4 는 전원차단으로 run 이 둘이고, 2차 run 에서 stats `episode` 40 ↔ `trial_uid` 41 로 한 칸
밀린다. **항상 uid 로 조인한다.**

## 4. 복구값과 truncation

| uid | bias (m) | n_frames | 진행거리 근사 (m) | 한계 초과 | 최대 연속 초과 |
|---|---|---|---|---|---|
| 16 | −0.2685067 | 27 | 2.5845 | 3/27 | 3 |
| 20 | −0.2925063 | 23 | 2.2132 | 4/23 | 3 |
| 22 | −0.2569596 | 25 | 2.5473 | 3/25 | 3 |
| 30 | −0.3146472 | 26 | 2.6146 | 4/26 | 3 |
| 42 | −0.2743290 | 28 | 2.6391 | 3/28 | 3 |

정상 67행은 프레임 27.6개(26–29), 진행거리 평균 2.82 m 다. 즉 복구행은 **경로의 78–94%**
까지 진행한 절단 관측이고(중앙 결손 ~8%, 최악 22%), 한계 초과는 경로 끝 10–15% 에만 있다.
최대 연속 초과가 5건 모두 정확히 3인 것은 `ss_dlat_limit_consec_frames=3` 과 일치한다
(`max_d_lateral_m=0.5`).

## 5. 민감도 — 복구 결정은 y* 를 0.1 mm 움직인다

production `fit_b_response`/`b_minimizer` 로 세 판을 적합한다. **항상 셋을 함께 보고한다.**

| 변형 | n | resid_sd | y* |
|---|---|---|---|
| CC67 complete-case (5행 제외) | 67 | 5.076 cm | **−29.278 mm** |
| REC72-all 복구·전 프레임 (**주 분석**) | 72 | 4.994 cm | **−28.326 mm** |
| REC72-under 복구·한계 이하만 | 72 | 4.908 cm | **−29.601 mm** |

- 복구 5행 추가 효과 **+0.952 mm**, terminal 프레임 포함/제외 직접 차이 **+1.275 mm**.
- 대비 기준: y* case-bootstrap(4000회) SD **≈3.0 mm**(box 경계 도달 0회), 알려진 세션내 y*
  표류 **18 mm**. → 복구·절단 결정은 **immaterial**.
- 곡률 `a` 는 판에 따라 6.84~13.86 으로 38% 흔들린다. **`a` 를 물리량으로 해석하지 말 것.**
- 복구 5행은 이상치가 아니다: |studentized| < 1.4, leverage 0.079~0.161(중앙 0.079, 최대
  leverage 행은 이 5개 밖).
- 부호 정합: 67행에서 `d_lat_bias ~ offset_y` 기울기 **−3.34 m/m (t=−16.2)**. `+dy → 음의
  d_lat` 이므로 `y=+0.044~+0.058` 인 5행의 음의 bias 는 예상대로다.
- 주 분석을 REC72-all 로 두는 이유: tail 제외는 **안전 실패를 관측에서 지우는** 낙관 방향이다.
  세 값이 갈라지는 세션이 나오면 fail-closed 로 사용자 판정에 올린다.

## 6. 산출물 계약 (`tools/recover_p_bias.py`)

원본 `training_stats`·`replay_buffer`·`censor_ledger` 는 **절대 수정하지 않는다.** 복구값은
sidecar 전용이다.

**2단계 CLI** — 정본성은 열거가 아니라 검토된 목록 + hash 로 정해진다. 세션 디렉터리 glob 은
pin 이 아니다(파일을 더 넣으면 그것이 곧 "세션 자기 파일" 이 된다).

```bash
# 1) manifest 생성 — 내용과 sha256 을 출력하고 끝난다 (복구는 하지 않는다)
python tools/recover_p_bias.py --session-root <세션> \
    --write-manifest results/payload_rl/analysis/<세션>_p_bias_recovery/input_manifest.json

# 2) 내용을 검토하고 sha256 을 PINNED_INPUT_MANIFESTS 에 등록한 뒤 복구
python tools/recover_p_bias.py --session-root <세션> \
    --manifest .../input_manifest.json --out .../p_bias_recovered.json
```

**fail-closed 검사** — 하나라도 어긋나면 sidecar 를 쓰지 않고 죽는다.

1. manifest 자기 sha256 이 내장 pin(권위, CLI 로 덮을 수 없다) 또는
   `--expect-manifest-sha256` 과 일치. 입력 목록은 manifest 에서만 나온다.
2. manifest 의 각 파일 sha256 일치. `relpath` 의 절대경로·`..` 거부.
3. 원장 final `trial_uid` **전역 유일성**(검열↔보존 통합).
4. 원장 retained 120행 ↔ buffer action ↔ stats offset/mass **3-way 결속**
   (`OFFSET_TOL 2e-4`, `MASS_TOL 0.06`). **회귀 설명변수는 원장 commanded** 다 — stats 사본은
   결속 검사에만 쓴다(응답 재현 검사는 설명변수 변조를 잡지 못한다).
5. P 정상행 전부 `round(·,4)` 재현(bias·rms 동시).
6. forward `frame_idx_in_phase` 중복 없음 + `0..n-1` 연속(used 필터 **전에** 검사).
   init/between 은 한 trial 에 여러 블록이 생겨 인덱스가 정상 반복되므로 **검사 대상이 아니다.**
7. 복구 대상은 `RECOVERABLE_REASONS = ("d_lateral_limit",)` + 원장 `retained` +
   **프레임 종단 서명**(마지막 프레임 한계 초과 ∧ `max_abs > limit` ∧ 연속 초과 ≥ 1)을 모두 만족.
   결측이라는 사실만으로 `truncated` 를 붙이지 않는다.
8. `--out` 이 실험 트리 안이면 거부. publish 는 tmp → fsync → `os.replace` 로 원자적.

**sidecar 가 기록하는 것** — 행별 `truncated`·`truncation_basis`(증거 문장)·`span_proxy_m`·
`frames_over_limit`·`max_consecutive_over_limit`·`action_source`, 입력 manifest(경로·hash·파일
목록), **도구 소스 hash·분석 의존 모듈 hash·런타임 버전**, 그대로 재실행 가능한 재현 명령.

**표시 의무** — 복구 5행은 어떤 표·그림에서도 `truncated` 표시 없이 정상행과 같은 마커로
그리지 않는다.

## 7. 동결값 (2026-09-01)

| 대상 | sha256 |
|---|---|
| 입력 manifest `results/payload_rl/analysis/sitea_4.0m_r120_20260828_v4_p_bias_recovery/input_manifest.json` | `ee9c861cf4dd2250d76db575fdb4a17271091031386f9cc4b43ca3912def1a8e` |
| `tools/recover_p_bias.py` (`recover_p_bias/2.0.0`) | `f8ff3c8b553e21c7c155a2d16afedbbee2d1b2bc6498f679cfffa94cc817c1e5` |
| `payload_rl/payload_rl/offline_selection.py` | `55ee8576283e960618b843afc80bcc5ad76d8f1eb567ffd38104605d620d8d99` |

manifest hash 는 도구의 `PINNED_INPUT_MANIFESTS` 와 이 문서 **두 곳**에 둔다 — 한쪽만 조용히
바뀌는 것을 막는다. manifest 가 가리키는 세션 파일 7개(원장 `467abee2` / buffer `8869eca6` /
meta `9a3ed746` / stats 2 / frames 2)는 실 세션과 독립 대조했다.
런타임은 python 3.10.12 / numpy 1.26.4.

## 8. 런타임 수정 (설치 반영: 2026-09-01)

`stationary_fsm._consume_forward_metrics_once()` — abort 경로에서 전진 지표를 **한 번만**
소비한다. 불변식 둘:

1. **`_fwd_metrics` 가 이미 있으면 손대지 않는다.** settle abort 는 이미 추출하고 버퍼를 비운
   뒤 abort 로 들어오므로, 재추출하면 빈 dict 로 **유한한 값을 NaN 으로 파괴**한다(v4 uid 37·47).
2. **marker 모드일 때만 소비한다.** lidar 모드는 `_lidar_trajectory.metrics()` 가 채워지기
   **전에** abort 로 들어오는 경로가 있어(`final.action != success`, settle 실패, guard/timeout),
   센서 출처를 확인하지 않으면 다른 센서 값이 같은 stats 열에 섞인다.

`n_used == 0` 이면 값을 만들지 않는다(조용한 0 금지). **보상 계약과 무관하다** — abort 보상은
`d_lat` 인자와 `mdp.compute_reward()` 로 계산되고 `_fwd_metrics` 를 읽지 않는다.

stats CSV 에 `fwd_metrics_source`(`marker_normal`/`marker_abort`/`lidar`/빈값)·`fwd_truncated`
열을 **뒤에** 추가했다. **앞으로의 분석은 `fwd_truncated` 로 걸러야 한다** — "abort 행이면
지표가 NaN" 이라는 옛 전제를 쓰면 절단행을 정상행으로 섞는다. 기존 세션 CSV 에는 이 열이
없으므로 두 세대를 함께 읽는 도구는 `row.get()` 으로 다룬다.

회귀 테스트: `tools/tests/test_fwd_metrics_single_consume.py` (T-A~T-H).

## 9. 남은 것

- **production B artifact 는 아직 없다.** `tools/fit_b_offset.py` 가 sidecar 를 소비하지 않고
  `PREREG_SHA256` 버전 잠금이 걸려 있어, 사전등록 개정과 함께 가야 한다.
- 탐색 C 물리시험 프로토콜 동결(정책 π(s) 대 고정 중앙값 K=median(π(S)) 대조, hard box·안전
  stop, 결과 경로 분리, 팔당 반복수) → 사용자 승인 → 물리 실행.
- 설계 참고: 동등성 프레이밍은 폐기(δ=2 cm 에 98회/arm 필요). 우월성 대조는 `dy` 1 cm 가
  bias 3.4 cm 를 움직이므로 예상차 10~12 cm → **팔당 4회**(여유 2배로 ~10회).

## 10. 관련 결정 (요약)

- **A/B/C 3팔 유지** (2026-08-31 사용자 결정) — 08-28 의 `B unavailable` 판정 철회. 사전등록
  §3.4 의 분기 공백 문제는 이 복구로 해소된다.
- **탐색 C 는 seed11 단일** — 동결 checkpoint
  `results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/seed11_20260828_174215.pt`
  sha256 `3766bb7cd6f5196036f8b59f063031d1343a7f8fd1d6d11904c8fbfe5f30d823`,
  training manifest sha256 `e6a0d011cba70397a283961f6d2f71166c4fc4c48039e1e5f3c11d07f0c381e0`
  (seed 11 / hidden 128 / steps 15000 / gamma 0.0 / val_split psh / bounds_rows 72).
  `_best` 는 production guard 가 거부한다.
  선택 근거는 **"물리 결과를 보기 전에 정한 deterministic seed 선택"** 이다 — S 성능이나
  local-support 순위가 아니다(세 후보 모두 사전등록 C 승격 실패, winner `None`, H 미개봉).
- **`behavior-support warning`** — seed12 median `dy −0.05830`, seed13 `−0.05703` 은 R120 실현
  `dy` 범위(`[−0.05574, +0.05943]`) 밖이다. hard action box 위반이 아니라 유한 균등추출의 표본
  경계이므로 **물리 후보 자동 탈락 규칙이 아니다.** 다만 그 결과를 B 응답면으로 예측·해석하면
  외삽이다.

## 변경 이력

| 날짜 | 내용 |
|---|---|
| 2026-09-01 | 신설. B 복구 계약·동결 hash·런타임 단일 소비 수정을 한 곳에 모았다. 근거는 08-31~09-01 Codex 교차검증 6라운드(F1~F6·C1~C4 전부 종결, 최종 독립 검증 PASS) |
