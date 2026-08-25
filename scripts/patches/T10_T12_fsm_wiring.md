# T10~T12 FSM 배선 제안 (2026-08-25, 갱신 16:5x)

> **상태**: Group C 커밋(`10e6ca6`)으로 HEAD-only import 계약이 닫혀
> **hunk 충돌은 해소됐다**(worktree modified 0). 남은 전제는 `ss_action_seed` 값(사용자 승인)과
> 최대 시도 횟수 결정이다. 아래 코드는 strict seed·표 길이 미결을 반영해 갱신했다.

Codex `20260825_153327` 요구 4: "minimal, separately reviewable FSM wiring patch. …
if safe hunk separation cannot be proved, leave the wiring patch unapplied and state the
conflict explicitly."

## 왜 적용하지 않았나 — hunk 분리를 증명할 수 없다

| 파일 | 사용자 미커밋 변경 | 내 배선 대상 | 겹침 |
|---|---|---|---|
| `payload_rl/payload_rl/stationary_fsm.py` | **42 hunk / +686 −64** | `_do_decide` 본문(1031-1065), `discard_current_trial`(215-268) | **직접 겹침** — 사용자 hunk 가 1038·1040-1041(행동 선택/적용 라인)과 215·249·262 에 있다 |
| `payload_rl/payload_rl/sac_calibrator.py` | 21 hunk / +239 −25 | `random_action` 교체 지점, 파라미터 선언, 세션 계약 | 파라미터·계약 영역에 사용자 hunk 존재 |

git 은 **경로 단위**로만 stage 한다. 위 겹침 때문에 내 배선만 떼어 커밋할 방법이 없고,
`git add`(경로) → 사용자의 686줄이 함께 들어간다. 2026-08-24 에 HEAD 를 깨뜨린 패턴이다.
따라서 **적용 보류**하고 제안만 여기 남긴다. 소유자가 그 변경을 정리한 뒤 최소 hunk 로 붙이고
Codex 재검증을 받는다.

## 필요한 새 파라미터 (사용자 승인 사항)

| 파라미터 | 기본값 제안 | 이유 |
|---|---|---|
| `ss_action_seed` | **필수, 기본값 없음** | 현재 `mdp.random_action()` 은 전역 `np.random` 을 쓰고 config 에 `seed` 항목이 0건 — 지금 상태로는 R120 표집이 **재현 불가능**하다. 기본값을 주면 "seed 없음" 이 조용히 지나간다. 값은 **사용자 승인 정수**이며 launcher 가 pin·기록한다 |
| `ss_action_schedule_len` | **미결 — 기본값 제안 없음** | 표 길이는 곧 "최대 시도 횟수" 정지 규칙을 함의한다(예: 140 이면 검열 20회까지만 허용). **별도 사용자 결정 + 사전등록 버전 변경** 사항이다(Codex `20260825_160114` 결함 3). 배선은 값을 받기만 하고 계약으로 못 박지 않는다 |
| `ss_censor_ledger_path` | `<results>/censor_ledger.jsonl` | 시행별 durable 기록 |

## 배선 ① 행동 표집 — `ActionSchedule` (T12)

세션 시작 시(`start_session` / `load_session_state` 양쪽) 표를 만들고 `_draw_index` 를 세션
상태에 넣는다. **재시작 시 seed 로 Generator 를 다시 만들면 draw 0 으로 되돌아가므로**
표 + `draw_index` 이어받기가 필수다.

```python
from payload_rl.collection_integrity import ActionSchedule, CensorLedger, check_commanded_action

# start_session:
self._schedule = ActionSchedule(
    # ⚠ `int(...)` 로 감싸지 않는다 — 그러면 True/1.5/'7' 이 통과한다
    #   (Codex `20260825_160114` 결함 1, `validate_seed()` 로 fail-closed).
    seed=self.node._p("ss_action_seed"),
    x_half=float(self.node._p("ss_delta_x_range")),
    y_half=float(self.node._p("ss_delta_y_range")),
    mass_half=float(self.node._p("ss_delta_mass_range")),
    n_draws=int(self.node._p("ss_action_schedule_len")))
self._draw_index = 0
self._ledger = CensorLedger(jsonl_path=str(self.node._p("ss_censor_ledger_path")))
# 세션 상태 저장 항목에 schedule provenance + _draw_index 를 추가한다.
# 복원: self._schedule = ActionSchedule.from_provenance(state["action_schedule"])  # sha256 검증
```

## 배선 ② `_do_decide` — requested vs commanded (T10)

현재(사용자 변경 포함) 구조:

```python
if self._condition_uses_policy(self._condition):
    action = self.node._select_action(self._prev_obs)
else:
    action = np.zeros(ACTION_DIM, dtype=np.float32)
self._prev_action = action.astype(np.float32)
applied = self.node._apply_action(action)
```

제안 (R120 무작위 조건에서만 표 사용, 정책 조건은 그대로):

```python
if self._condition_uses_policy(self._condition):
    action = self.node._select_action(self._prev_obs)
elif self._uses_random_schedule(self._condition):          # R120 수집 조건
    action = self._schedule.draw(self._draw_index).astype(np.float32)
else:
    action = np.zeros(ACTION_DIM, dtype=np.float32)
requested = tuple(float(v) for v in action)
self._prev_action = action.astype(np.float32)
apply_ok = bool(self.node._apply_action(action))

# post-clip **명령 델타** — 노드 자신의 파라미터 상태에서 읽는다.
# ⚠ 물리 실행의 독립 관측이 아니다(readback 아님). 이름을 commanded 로 유지한다.
ox, oy, om = self._pre_trial_offset
commanded = (self.node._offset_x - ox, self.node._offset_y - oy,
             self.node._payload_mass - om)
mism = check_commanded_action(requested, commanded)
if mism or not apply_ok:
    reason = "apply_action_failed"
    self._ledger.record(self._draw_index, self._trial_idx, self._condition,
                        requested, reason, commanded=commanded, apply_ok=apply_ok,
                        note=";".join(f"{m.axis}:{m.delta:+.6f}" for m in mism))
    self._draw_index += 1          # 폐기도 draw 를 소비한다
    self.discard_current_trial(reason)
    return
```

`_apply_action()` 의 반환 계약을 바꿀 필요가 없다.

## 배선 ③ 보존·폐기 기록 (T11)

- 보존: `_do_measure` 에서 buffer push 성공 직후
  `self._ledger.record(self._draw_index, ..., OUTCOME_RETAINED, commanded=..., apply_ok=True)`
  후 `self._draw_index += 1`.
- 폐기: `discard_current_trial(reason)` **입구**에서 사유를 닫힌 집합으로 사상해 기록하고
  `_draw_index += 1`. **FSM 의 모든 비-보존 종료 경로를 매핑해야 하며 `other` 가 일상 경로를
  흡수해서는 안 된다**(Codex). 현재 확인된 경로: `user_discard`, `melon_load_changed`,
  `low_frames_forward`(전진 프레임 부족), `low_frames_reference`(기준선 부족), `marker_lost`,
  `emergency_abort`, `sensor_stall`.

## 배선 ④ provenance

`session_contract` / `<results>_preflight.json` 에 `action_schedule` provenance
(seed·n_draws·box_half·actions_sha256)와 세션 종료 시 `censor_ledger` 집계를 넣는다.

## 배선 후 필요한 end-to-end 테스트

1. **재시작 등가성**: 세션을 N trial 진행 → 상태 저장 → 재시작 → 나머지 진행. 전체 행동 수열이
   중단 없이 돈 경우와 **동일**해야 한다. 폐기 trial 을 섞어 draw 소비를 함께 검증한다.
2. **clip 위반 실패**: offset 한계를 좁혀 clip 을 유발하고 trial 이 `apply_action_failed` 로
   폐기되며 buffer 에 들어가지 않음을 확인한다.
3. **원장 항등식**: `n_attempted = n_retained + n_censored` 이고 `draw_index` 가 연속임을,
   그리고 보존 행동의 균등성(외측 밴드 비율)이 검열로 깨졌는지 보고함을 확인한다.
4. **seed 없으면 기동 거부**: `ss_action_seed` 미지정 시 launcher/노드가 fail-closed.
