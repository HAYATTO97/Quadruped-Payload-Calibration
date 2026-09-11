# 참외 v3 현장 절차 체크리스트 — 2026-09-11 재개판 (09-09 Codex 3차 종합 PASS + 18:26 후속 PASS; `MELON_V3_RUNTIME_REVIEWED` 는 commissioning·parity 뒤 사용자 활성화까지 비활성 유지)

전제: 런너 검토 PASS(09-09 완료) + 사용자 결정 기록에 `MELON_V3_RUNTIME_REVIEWED=1` 허용 명시. 아래 어느 단계도 이 문서만으로 승인되지 않는다.
모든 명령은 저장소 루트에서. 검출기/ROS 가 필요한 단계는 `PAYLOAD_RL_RUN_PY=~/torch_env/bin/python3`.

## 0. 전날(오늘) 결정 — 상태
| 필드 | 값 | 상태 |
|---|---|---|
| absolute_y_min / max | −0.06 / 0.00 | **승인**(2026-09-08 17:4x, 후보 그대로) — 근거는 참외 없는 R120 관측 범위; 참외 하중 창은 commissioning 에서 확인·기록 |
| delta_y_limit | 0.02 | **승인** |
| behavior_target_y_grid | [−0.05, −0.04, −0.03, −0.02, −0.01] | **승인** |
| hard_abort_roll_deg / pitch_deg | 8.0 / 8.0 | **승인**(17:5x, 고정무게 관측 기반 값과 동일 — 근거 재기술) |
| max_d_lateral_m · K · T | 0.5 m · 3 · 1.0 s | **승인·기입(2026-09-09 17:1x)** — 통로 반폭 0.25 m 초과율은 분석 보조 지표(`corridor_half_width_m 0.25`) |
| 기준 실하중 · 질량 상한 2 | 미계량·미검사 | **사용자 결정(17:25)** `mass_caps_enforced: false` — 계량 불필요 |

## 1. 아침 — 실측 (ROS 불필요, yolo_env)
1. 저울 영점 확인 시각·저울 ID·분해능 기록. 참외 16개(M01~M16) 각 3회 계량 → `registry.json` (`tools/register_melons_v3.py template --out registry.json` 로 템플릿, 채운 뒤 `validate`).
2. `tools/register_melons_v3.py split --registry registry.json --out split.json` → DEV/TEST1/TEST2 8/4/4 + 층 출력 확인.
3. ~~기준 실하중 계량~~ · 4. ~~질량 상한~~ — 사용자 결정(09-09 17:25) 으로 이번 실험은 미계량·미검사(`mass_caps_enforced: false`).
5. `bash scripts/s2_melon_v3.sh --check --registry registry.json --split split.json` → `registry/split: OK` 확인. 이 시점 READY=NO(rc 2) 가 정상 — commissioning 2 필드가 비어 있기 때문. **2026-09-11 완료**: `results/payload_rl/melon_v3_field_inputs/registry_20260911.json`(sha256 21048ee0…) · `split_20260911.json`(sha256 a98fbf2d…), DEV[M02,M03,M04,M08,M10,M12,M15,M16] TEST1[M06,M07,M11,M13] TEST2[M01,M05,M09,M14].

## 2. commissioning (단계 적재 시운전) — ROS 기동은 별도 승인 · **schedule 생성보다 먼저** (schedule 도구가 `require_ready` 로 commissioning artifact 를 요구 — `make_melon_schedule_v3.py:38`)
- 빈 바구니 → 참외 4 → 8 → 12 단계로 anchor y 에서 전진, 모니터의 roll/pitch 최대·Marker 검출 확인. 관측을 `tools/melon_commissioning_v3.py record --stage … --verdict pass|fail` 로 기록 → 파일 sha 를 config `commissioning_manifest` 에 기입(사용자 승인).
- 이미지 bag 기반 Marker parity(pinned 노드 대비) — 도구 `tools/melon_marker_parity_v3.py`(09-09 작성, Codex 검토 대기). 절차: (1) ZED 이미지 bag 을 pinned 노드에 live 재생해 `marker_frames_*.csv` 확보(ROS 기동 = 승인 항목) (2) 같은 bag 을 `replay --bag … --marker-stale-s <승인값> --out v3_records.json`(torch_env, throttle 없이 전 프레임) (3) `compare --v3 v3_records.json --reference marker_frames_*.csv --out report.json`. pinned 은 wall clock 시각·tag_id 미기록이라 **pose_t 단조 매칭**으로 대조하며 exact/tolerance 를 둘 다 보고한다. 성공 문턱은 코드가 정하지 않는다 → report 를 보고 사용자·Codex 가 `MELON_V3_RUNTIME_REVIEWED` 판단에 쓴다.
- commissioning 기록 sha 를 config `physical.commissioning_manifest.{path,sha256}` 에 기입(사용자 승인) → `bash scripts/s2_melon_v3.sh --check --registry … --split …` → **READY=YES rc 0** 확인.

## 3. schedule 생성 (무ROS) — READY=YES 이후에만 가능
`python tools/make_melon_schedule_v3.py --config … --registry registry.json --split split.json dev --out-prefix RUN/dev` (72행, target 균형·coverage 통과가 amendment §3 의 유효 조건) / `mixed` / `unseen`. 각 `_manifest.json` 과 sha 기록.

## 4. DEV 수집
1. dry-run: `python tools/run_melon_v3.py … --role dev --dry-run` → 승인 문자열 확인.
2. 실행: `MELON_V3_RUNTIME_REVIEWED=1 MELON_V3_ALLOW_ROS=1 PAYLOAD_RL_RUN_PY=~/torch_env/bin/python3 bash scripts/s2_melon_v3.sh --run --role dev --schedule RUN/dev.csv --schedule-sha256 <sha> --registry … --split … --result-dir RUN/dev_collect --speed … --duration … --settle … --approve "<문자열>"`
3. 별도 터미널 모니터: `python tools/melon_monitor_v3.py --result-dir RUN/dev_collect --schedule RUN/dev.csv`. 적재 확인 입력은 **런너 터미널**에서 두 자리(빈 바구니 00).
4. 중단 시 같은 result-dir 로 재실행 → 완료 sequence 건너뜀, 중단 sequence 는 질문(계속/L0 재시작). pending 잔존이면 `DISCARD_PENDING="사유"` 로만 시작.
5. 종료 후 `RUN/dev_collect/dev_buffer_v3.npz`(원장 채택표 재구성) 확인, 72행.

## 5. 학습 → 평가(이튀날 권장, 3팔 264 주행)
동결: `python tools/freeze_training_artifacts_v3.py --config … --registry … --split … --dev-buffer RUN/dev_collect/dev_buffer_v3.npz --dev-schedule RUN/dev.csv --ensemble-manifest RUN/train/c_median_ensemble_manifest.json --gp-manifest RUN/train/gp_response_manifest.json --out RUN/train/frozen_training_manifest_v3.json` → 평가 런처에 `TRAINING_MANIFEST=…`(없으면 rc 3). commissioning 기록은 `melon_commissioning_v3.py record … --config <yaml>`(core sha 결합) 로 한다.
`python tools/train_melon_v3.py --buffer RUN/dev_collect/dev_buffer_v3.npz --config … --out-dir RUN/train` → `c_median_ensemble_manifest.json`.
G 팔: `python tools/train_gp_baseline_v3.py --buffer RUN/dev_collect/dev_buffer_v3.npz --config … --out RUN/train/gp_response_manifest.json`(yolo_env 가능, numpy GP; DEV 안에서만 하이퍼파라미터) → `gp_response_manifest.json`.
평가: `ENSEMBLE_MANIFEST=… GP_MANIFEST=… … --role mixed|unseen` (런처가 `GP_MANIFEST` 를 `--gp-manifest` 로 전달; 런너는 schedule 팔 순서에 있는 모든 팔의 콜러블이 없으면 시작하지 않는다). 같은 result-dir 에 runner 가 이미 살아 있으면 `runner.lock` 으로 두 번째 실행을 거부한다(비정상 종료로 남은 stale lock 은 자동 교체 + 원장 `runner_lock_replaced_stale`). 모니터는 팔 순서·stage 별 팔 상태를 표시하고, 분석 CLI 는 primary C−B 와 secondary G−B·C−G 를 함께 출력한다. 분석: `python tools/analyze_melon_v3.py --ledger RUN/eval_x/melon_events_v3.jsonl --role MIXED|UNSEEN --out …`.

## 6. 하지 않는 것
- 물리값 창작·상속, config 기본값 채우기, pin 9·v2 수정, 설치본 sync/build 무승인, 결과를 보고 seed/feature/metric 변경.

## 변경 이력
- 2026-09-11: 옛 REVISE(09-09 02:36) 배너 제거(이후 3차 종합 PASS·후속 PASS). §2 schedule ↔ §3 commissioning 순서 교환 — schedule 이 READY(=commissioning artifact) 를 요구하는 순환 정정(Codex 09-09 19:07 handoff 지적). §1.5 를 registry/split 검사로 한정, READY=YES 검사는 commissioning 뒤로 이동. registry/split 2026-09-11 실측 완료 기입.
