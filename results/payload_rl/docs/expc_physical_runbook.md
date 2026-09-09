# 동결 프로토콜 물리시험 런북 — 터미널 명령 정리 (살아있는 문서)

**마지막 실측 검증: 2026-09-03** — v3(탐색 C, 09-02 완주)와 A0(4팔, 09-03 `expa0_sitea_20260903_v1` 60/60 완주·verify·분석까지)
에서 실제로 쓴 명령이다. 프로토콜은 `s2_exploratory_a0.sh`(A0 4팔 60 trial) /
`s2_exploratory_c.sh`(탐색 C 3팔 30 trial) 두 진입점 중 **하나만** 쓴다.

관련 문서: `exploratory_a0_physical_prereg_20260902_v2.md`(A0 사전등록, sha 354b3db9…) ·
`exploratory_c_physical_prereg_20260901_v3.md`(v3) · `rl_run_guide.md`(영향 매트릭스) ·
`expc_v3_preservation.md`(09-02 세션 재검증 경로).

## 0. 사전 조건 (런처 밖, 사람이 확인)

- 로봇 전원·ghost manager 응답, ZED 연결, **고정 페이로드 실물 적재(선언 PAYLOAD_MASS 8.0 kg; 실물 ≈9 kg 추정·미계량)**, E-stop 접근.
- ROS 환경변수(`ROS_DOMAIN_ID=123`, cyclonedds)는 `~/.bashrc` 에 있다 — 새 터미널이면 자동.
- 세션명은 영숫자로 시작, `[A-Za-z0-9._-]`, **새 이름**(기존 폴더·preflight·manifest 와 겹치면 런처가 거부).

## 1. 터미널 1 — ZED

```bash
bash ~/payload_rl_project/scripts/s2_zed.sh
```

## 2. 터미널 3 — 마커 모니터 (배치 확인: 검출● / d≈4 m / |y|<0.3 / |yaw|<3°)

```bash
bash ~/payload_rl_project/scripts/s2_monitor.sh
```

## 3. 터미널 4 — 점검 (기동 전)

```bash
ros2 topic hz /zed/zed_node/rgb/image_rect_color                     # ZED 발행율 (09-02 실측 30 Hz)
ros2 service call /set_param ghost_manager_interfaces/srv/SetParam \
  "{param: {planner: false, name: 'PC_PEXTB_Y', val: []}}"           # val:[] = 읽기, 로봇 응답 확인
```

## 4. 터미널 2 — 런처: dry check → 실제 기동

### A0 (4팔 A0/A1/A2/A3, 15블록 × 4 = 60 trial, ≈36~45 분)
```bash
cd ~/payload_rl_project
export SESSION=expa0_sitea_$(date +%Y%m%d)_v1

bash scripts/s2_exploratory_a0.sh --check $SESSION     # 파일 안 쓰고 ROS 안 부름
#  → "[--check] 전부 통과", "계약 manifest sha = <64hex>" (이 sha 를 분석 때 그대로 쓴다)
#  → PARAMS 에 ss_expc_protocol:=expc_a0_v1, ss_n_trials:=60, resume:=true, eval_ckpt_sha256:=3766bb7c… 확인

bash scripts/s2_exploratory_a0.sh $SESSION             # 노드 기동, IDLE 에서 대기 (이동 없음)
```

### 탐색 C v3 (3팔 A1/A2/A3, 10블록 × 3 = 30 trial) — 09-02 에 완주한 프로토콜
```bash
export SESSION=expc_sitea_$(date +%Y%m%d)_v1
bash scripts/s2_exploratory_c.sh --check $SESSION
bash scripts/s2_exploratory_c.sh $SESSION
```

### 기동 로그에서 확인할 것
- `SAC ckpt loaded: …seed11_20260828_174215.pt` 와 `[AGENT] action scale ← ckpt`
- `SS_SESSION_REFUSED` 가 **없어야** 함 (있으면 사유 그대로 보고: `protocol:pin` / `ckpt:not_loaded` / `events:…`)
- 산출물: `~/chamdog_ws/results/payload_rl_stationary/${SESSION}/`, `${SESSION}_preflight.json`,
  `${SESSION}_contract_manifest.json`; 노드 로그·`eval_meta_*.json`(로드 ckpt sha) 은 `${SESSION}/<날짜>/`

## 5. 터미널 4 — 기동 후 점검

```bash
ros2 topic hz /payload_rl/marker_state                                # 0.5 s throttle → ≈2 Hz 정상
ros2 topic echo --once --full-length /payload_rl/marker_state         # "detected": true 인지 (false 면 [f] 금지)
find ~/chamdog_ws/results/payload_rl_stationary/$SESSION -name 'eval_meta_*.json' -exec cat {} \;
```

## 6. 조작 (터미널 2)

| 키 | 뜻 | 주의 |
|---|---|---|
| `[f]` | 다음 trial 시작 → **로봇 이동**. 첫 [f] 에서 이벤트 header 가 `expc_events.jsonl` 에 기록 | 마커 **검출●** 상태에서만 |
| `[f]` (복귀 대기) | 로봇을 출발선에 두고 누르면 다음 cell | 마지막 cell 뒤에는 **자동 종결**(09-03 이후) — 추가 [f] 불필요 |
| `[s]` 활성 trial 중 | 세션 **incomplete 종결** — 그 세션명 재사용 불가 | 이상이 보이면 먼저 알릴 것 |
| `[s]` 복귀 대기 중 | 일시정지(IDLE) — 재개 가능 | |
| `Ctrl+C` IDLE | 안전 종료 (이벤트 없음) | `--check --resume` 로 재개 점검 가능 |

## 7. 세션 후 — verify · 분석 (터미널 4, 로봇 불필요)

```bash
cd ~/payload_rl_project
export SESSION=expa0_sitea_YYYYMMDD_v1                # 실제 세션명
RB=~/chamdog_ws/results/payload_rl_stationary
SHA=$(~/torch_env/bin/python3 tools/expc_manifest.py sha --manifest $RB/${SESSION}_contract_manifest.json)

# ① 계약 manifest 재검증 (동결 상수·ckpt·소스 hash)
~/torch_env/bin/python3 tools/expc_manifest.py verify --manifest $RB/${SESSION}_contract_manifest.json --expect-sha $SHA

# ② 종결 상태 확인 — 마지막 이벤트가 session_end(incomplete=false, final_pos=60) 이어야 분석 가능
tail -1 $RB/$SESSION/expc_events.jsonl | python3 -c "import json,sys;print(json.load(sys.stdin))"
cat $RB/$SESSION/session_verdict.json

# ③ 사전 지정 분석 (A0: paired-block t 단일 판정 + 탐색 2 + 민감도)
mkdir -p results/payload_rl/exploratory_a0_$(date +%Y%m%d)
~/yolo_env/bin/python3 tools/analyze_exploratory_c.py \
  --stats  $RB/$SESSION/*/stats/training_stats_*.csv \
  --events $RB/$SESSION/expc_events.jsonl \
  --manifest $RB/${SESSION}_contract_manifest.json --manifest-sha256 $SHA \
  --protocol expc_a0_v1 \
  --out results/payload_rl/exploratory_a0_$(date +%Y%m%d)/analysis_${SESSION}.json
# v3 세션이면 --protocol expc_c_v3 (09-02: results/payload_rl/exploratory_c_20260902/analysis_expc_sitea_20260902_v1.json)

# ④ 재개 가능 여부 판정 (무기록) — 중단됐을 때만
bash scripts/s2_exploratory_a0.sh --check --resume $SESSION
```

분석기는 다음이면 산출물 없이 종료한다(정상 fail-closed): session_end 없음(크래시/진행 중), incomplete 종결,
manifest sha 불일치, stats↔event 결속 불일치, `--protocol` 과 manifest 불일치.

## 8. 실측 참고값 (09-02 v3 · 09-03 A0 세션)

A0: 60 trial 42.4 분(검열 0). v3: trial 간격 중앙값 35.6 s(복귀 포함) · 30 trial 21 분 · ZED 30 Hz · marker_state 1.76 Hz(throttle) ·
기준선 프레임 n_ref=5 는 정상 종료값(위험 신호 아님).

## 변경 이력
| 날짜 | 내용 |
|---|---|
| 2026-09-03 | 신설 — v3 실행·A0 설치본 `--check` 까지 실측한 명령 정리 |
| 2026-09-04 | §0 "페이로드 8 kg 실물" → "선언 PAYLOAD_MASS 8.0; 실물 ≈9 kg 추정·미계량" 으로 정정(config:120, 08-04 저울 미측정 결정) |
| 2026-09-03 | A0 세션 완주로 §4·§7 명령 실측 검증. 모니터 "출발 보정값" 은 공통 baseline (0,0,8) 만 표시한다 — A2/A3 처치는 SS_DECIDE 뒤 적용되며 이벤트 원장 action_pending 에서 확인 (UI 분리 표시는 후속) |
