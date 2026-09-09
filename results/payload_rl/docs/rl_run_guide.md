# 강화학습 실행 가이드 (온라인 · 오프라인 · 그래프)

**마지막 실측 검증: 2026-09-03** (A0 프로토콜 sync/build 후 9모듈 3자 parity·설치본 `s2_exploratory_a0.sh --check` rc 0 실측. A0 물리 세션 `expa0_sitea_20260903_v1` 60/60 완주·verify·분석 완료 — 이력표 09-03 참조)

이 문서는 날짜 스탬프 없이 계속 갱신한다. 날짜별 경위는 `worklog/` 에 있다.

---

## 1. 전체 그림

| 단계 | 무엇 | 로봇 | 산출물 | 명령 |
|---|---|---|---|---|
| 온라인 RL | 걸으면서 trial 마다 정책 갱신 | **필요** | `buffer/replay_buffer.npz` | `bash scripts/s2_sac.sh` |
| 필터 | pose flip 오측 제거 | 불필요 | `buffer_filtered_pose_flip.npz` | `s3_offline.sh` 안에 포함 |
| 오프라인 RL | 버퍼로 정책 재학습 → **조건 C** | 불필요 | `offline_ckpts/*_best.pt` | `bash scripts/s3_offline.sh` |
| GP 적합 | 곡면 최저점 θ̂ → **조건 B** | 불필요 | 표준출력 | `s3_offline.sh` 안에 포함 |
| 그래프 | 성능 곡선 | 불필요 | `results/payload_rl/learning_curves/` | `python3 tools/plot_learning.py` |
| 3-way 평가 | A/B/C 비교 | **필요** | `stats/training_stats_*.csv` | `bash scripts/s2_eval_rcb.sh` |

노트북으로 2~5단계를 한 번에: `notebooks/rl_run_and_plot.ipynb`

---

## 2. 파이썬 환경이 셋으로 갈린다

**검증 명령**
```bash
~/torch_env/bin/python3 -c "import torch, matplotlib; print('ok')"
~/yolo_env/bin/python3  -c "import sklearn; print(sklearn.__version__)"
python3 -c "import scipy"        # 2026-08-20 실측: 정상 import 된다 (1.15.3)
                                 # (예전엔 numpy 2.2.6 불일치로 죽었다. 그래도 학습·GP 는 전용 env 사용)
```

| 용도 | 인터프리터 | 이유 |
|---|---|---|
| 온라인/오프라인 RL, 그래프 | `~/torch_env` | torch + matplotlib |
| GP 적합 | `~/yolo_env` | sklearn 1.7.2 (torch_env 에 없음) |
| 시스템 `python3` | **쓰지 말 것** | numpy 2.2.6 vs scipy 불일치 → `numpy.core.multiarray failed to import` |

`scripts/s3_offline.sh` 가 단계별로 맞는 인터프리터를 골라 부르므로, 스크립트를 쓰면
신경 안 써도 된다. 노트북 커널은 `torch_env` 로 띄운다.

---

## 3. 온라인 RL

```bash
bash scripts/s2_zed.sh        # 터미널 1: ZED
bash scripts/s2_sac.sh        # 터미널 2: 수집 + 학습
bash scripts/s2_monitor.sh    # 터미널 3: 모니터 (선택)
```

**시작 전 확인 — 페이로드가 물리적으로 실려 있는가.** 파라미터 `PAYLOAD_MASS=8` 이
읽혀도 그건 값이지 실물이 아니다. 2026-08-06 에 페이로드 없이 정착 시간을 재다가
측정 2건을 통째로 버렸다.

**검증 명령** (파라미터가 실제 반영됐는지 — 서비스 수락만으로는 부족하다)
```bash
ros2 service call /set_param ghost_manager_interfaces/srv/SetParam \
  "{param: {planner: false, name: 'PC_PEXTB_Y', val: []}}"    # val:[] = 읽기
```

**trial 안에서 일어나는 일** (`stationary_fsm.py`)
```
보정값 초기화 (init_offset_y = −0.02)
  ↓ ss_pre_standstill_settle_sec
standstill 관측 → 정책이 액션 결정 → /set_param 적용
  ↓ ss_post_action_settle_sec        0.8s
_ensure_walk_mode()                  1.0s (stand 0.5 + walk 0.5)
  ↓ ss_walk_settle_sec               1.0s
기준선 수집 (min_frames 5, 최대 4.0s)   ← 여기까지 실측 4.1s
  ↓
전진 (twist) → 마커로 횡편차 측정 → 보상 → 버퍼 + SAC 갱신
```
**기준선은 walk 모드이되 twist 전에 잡힌다** — 로봇이 발을 떼기 전이다.

`warmup_steps`(32)까지는 랜덤 액션이다. 밴딧이라 온라인/오프라인 trial 비율보다
**액션 공간 커버리지**가 중요하다 (GP 씨앗이 된다).

---

## 4. 오프라인 RL + GP

```bash
bash scripts/s3_offline.sh                            # 필터 + SAC + GP
bash scripts/s3_offline.sh --no-filter --tag raw100   # 비교군
bash scripts/s3_offline.sh --gp-only --session 20260612
```

### 필터가 무엇을 왜 빼는가

AprilTag pose ambiguity 는 **검출에 성공한 프레임에서 확신을 갖고 틀린 자세**를 낸다.
검출률 100% 여도 값이 옳다는 뜻이 아니다. 판정은 물리로 한다 — 한계 초과 프레임의
횡방향 변화 속도가 `--max-jump-rate`(기본 2.0 m/s)를 넘으면 오측이다. 전진이 0.3 m/s 다.

**검증 명령**
```bash
cd payload_rl && ~/torch_env/bin/python3 -m payload_rl.filter_buffer \
  --mode pose_flip --dry-run
```
08-05 실측 분포: 진짜 초과 20건 0.11~0.68 m/s / flip 1건 5.51 m/s. 임계가 8배 빈 구간에 있다.

제외한 것뿐 아니라 **검사한 전부**가 `buffer_filtered_pose_flip.json` 에 남는다 —
임계를 바꿀 때 원 데이터를 다시 훑지 않아도 된다.

### GP 출력을 조건 B 에 넣을 때 주의

**격자 argmin 을 그대로 붙여넣지 말 것.** 그 축이 평평하면 최저점이 박스 경계에
아무렇게나 찍힌다. 판단은 `θ̂ 위치 불확실성` 블록의 사후 분포로 한다 — 표준편차가
박스 폭만큼 큰 축은 데이터로 정해지지 않은 것이므로 0 으로 두는 편이 낫다.

08-06 적합 결과: `offset_y` 만 식별(ARD length scale 1.28 vs x·mass 는 상한 100).
θ̂_y ≈ −0.025~−0.035 로 기존 조건 B(−0.03)와 일치.

---

## 5. 그래프

```bash
~/torch_env/bin/python3 tools/plot_learning.py
~/torch_env/bin/python3 tools/plot_learning.py --tags full99,raw100
~/torch_env/bin/python3 tools/plot_learning.py --mode online --session 20260805
```

**y 축을 두 개 쓰지 않는다.** 단위가 다른 두 양은 패널을 나눈다 — 한 축에 겹치면
눈금 배치만으로 아무 상관관계나 만들어 보인다.

### 진단용 그림과 보고용 그림을 나눈다

같은 데이터라도 **읽는 사람이 다르면 다른 그림**이다. 섞으면 둘 다 못 쓴다.

| 쓰임 | 도구 | 산출물 | 라벨 |
|---|---|---|---|
| 진단 — 시행별 궤적·산포·마커 위치 | `plot_topdown.py` | 조건당 8패널 × 6장 | 영어 |
| 진단 — 드리프트율·offset_y 회귀 | `plot_eval3way.py` | `docs/eval3way_20260612.png` (4패널) | 영어 |
| **보고 — 결론 한 장** | `plot_eval3way_ko.py` | `results/payload_rl/docs/eval3way_ABC_20260612_ko.png` | **한글** |
| 진단 — 라이다 벽·궤적·마커대조 | `plot_lidar_room.py` | `<lidar csv>_room.png` (3패널) | 영어 |

```bash
~/torch_env/bin/python3 tools/plot_eval3way_ko.py            # 한글 (기본)
~/torch_env/bin/python3 tools/plot_eval3way_ko.py --lang en  # 폰트 없는 환경
```

**한글 라벨은 보고용 그림에만 쓴다.** CJK 폰트가 없으면 글자가 깨지므로, 진단용 도구는
영어를 고수한다. `plot_eval3way_ko.py` 는 폰트를 찾아보고 없으면 경고를 내고 영어로
떨어진다. 검증 명령:
```bash
fc-list :lang=ko | head -1      # 비면 sudo apt install fonts-noto-cjk
```

보고용에서 **뺀 것**: 시행별 점 번호, 마커 M 위치, 마커 좌표계, 드리프트율, offset_y 회귀.
전부 진단에는 필요하지만 "보정이 먹혔나" 를 읽는 데는 방해다. 남긴 것은 두 가지 —
조건별 시행 산포(공식 지표)와 조건별 궤적.

**프레임 로그로 궤적을 그릴 때는 시각 순으로 나누고 stats 에 정합시킨다.** `episode_id`
로만 묶으면 06-12 C 세션처럼 노드 재시작으로 id 가 겹친 로그에서 **서로 다른 두 시행이
한 궤적으로 합쳐진다** (실제로 ep2·ep5 가 각각 두 번 나온다). 조용히 틀린 그림이 나오므로
`plot_eval3way_ko.py` 는 나눈 시행을 stats 의 평균 |횡편차| 에 순차 정합하고, 개수가
안 맞으면 경고를 낸다. 정합이 맞으면 프레임 로그에만 있는 중단 시행(B 1건)도 자동으로 빠진다.

### validation 패널이 핵심이다

`best @ N` 이 **실제로 저장된 정책**이다. early stopping 이 이 곡선을 보고 멈춘다.

| 모양 | 뜻 |
|---|---|
| 내려갔다 올라감 | 정상적인 과적합 곡선. 최저점이 좋은 지점 |
| 계속 내려감 | 아직 덜 학습. step 을 늘려볼 만함 |
| **평평함** | 학습이 안 된 게 아니라 **지표가 망가진 것**을 의심 |

08-06 실례: 보상 −132.29 짜리 오측 표본 하나가 검증셋에 들어가 val MSE 의 **90.3%** 를
혼자 차지했다(빼면 900.9 → 92.2). 훈련에서 본 최악이 −23.88 이라 모델은 그 값을
영원히 못 맞히고, 그 오차는 줄지 않는 상수가 된다. 나머지 19개의 개선이 묻혀
step 500 짜리가 best 로 남았다. **train loss 는 133 → 15 로 정상 감소했다** — 망가진 건
학습이 아니라 심판이다.

---

## 6. 영향 매트릭스 — 이걸 바꾸면 저기가 깨진다

| 바꾸는 것 | 깨지는 곳 |
|---|---|
| `init_offset_y`, `randomize_init_offset` | 액션 변화량과 결과 offset 이 완전 공선이 되어 **과도분 편향을 데이터로 판별 불가**. 지금 그 상태다 |
| `max_d_lateral_m`, `ss_dlat_limit_consec_frames` | 필터 임계의 근거(0.5m)와 가드 지연(3프레임 = 0.85s @ 3.5Hz)이 함께 바뀐다 |
| `marker_nthreads` | **올리면 안 된다** — pupil_apriltags heap 손상. 검출률이 아니라 프로세스가 죽는다 |
| `marker_quad_decimate`, 해상도 | 코너 정밀도 → d_lateral 정확도 직격. 검출 속도와 맞바꾸는 것 |
| `warmup_steps` | 액션 커버리지 → **GP(조건 B)가 먼저 나빠진다**. 정책보다 GP 가 민감하다 |
| `ss_min_frames_forward` | 전진 프레임 게이트. **조도로 프레임률이 바뀌면 폐기율이 폭증한다** — B장소 2.6Hz 에서 20 은 성공률 9%. 사전등록 프로토콜 §8 에도 값이 적혀 있어 **둘을 같이 고쳐야 한다** |
| 조도·`detector_profile` | 검출 *성공률*이 아니라 **프레임률**로 먼저 나타난다 (A 3.7Hz → B 2.6Hz). n_used 가 게이트에 걸리는 경로 |
| **빌드 방법** | `colcon build` 를 직접 돌리면 **노드가 아예 안 뜬다**. setuptools 가 `#!/usr/bin/python3` 를 박는데 torch 는 `~/torch_env` 에만 있다 → `PyTorch not found` 로 즉사. **반드시 `bash scripts/sync_to_ws.sh --apply --build`** (shebang 을 `#!/usr/bin/env python3` 로 되돌리는 단계가 그 안에 있다) |
| **sync 신선도 판정** | `sync_to_ws.sh` 는 `cp -p` 라 **ws 사본의 mtime = 저장소 파일 mtime** 이다. ws 파일이 오래돼 보여도 stale 이 아닐 수 있고 그 반대도 가능하다. 신선도는 `--check` 의 `runtime_module_sha256`(또는 `cmp`)로만 판정한다 |
| **`--symlink-install`** | `build/payload_rl/payload_rl/*.py` 는 `src/payload_rl` 를 가리키는 심링크다. 즉 **sync 하면 빌드 없이도 런타임 코드가 바뀐다** — 빌드는 entry script·share 갱신용. 반대로 ws src 를 직접 고치면 즉시 런타임에 반영되므로 저장소와 조용히 갈린다 |
| **`ss_action_seed` 기본 −1** | 전량 무작위 세션(`warmup >= n_trials`)은 seed 미지정이면 **세션을 거부**한다. launcher 가 pin 한다. A/B/C 평가·sweep_y 는 warmup < n_trials 라 무관 |
| **`hidden_dim` (config) ↔ `train.py --hidden`** | 두 값이 달라도 **에러 없이 평가가 돌아간다** — 예전엔 로드 실패를 삼키고 무작위 정책으로 세션을 마쳤다(06-12·08-07·08-11 세 평가 무효). 2026-08-11 수정 후: ckpt 가 자기 구조를 들고 다니고, 노드가 **ckpt 기준으로 agent 를 다시 짓는다**. eval_mode 로드 실패는 **치명 오류**다 |
| **action delta range** (`ss_delta_xy_range`, `ss_delta_mass_range`) | 학습은 버퍼 min/max(`_action_bounds_from_data`), 평가는 config 로 스케일을 잡는다. 다르면 **정책 출력 크기가 그대로 틀어진다**(06-12 clean82 는 dm 84% 차). 새 ckpt 는 스케일을 저장해 해결되지만, **구 ckpt 는 복원 불가** — 로드 시 경고가 뜨면 재학습할 것 |
| `buffer/` 경로·이름 | `train.py:_resolve_buffer_dir`, `scripts/_artifacts.sh` 둘 다 같은 규칙을 쓴다. 한쪽만 고치면 조용히 갈린다 |
| stats CSV 컬럼명 | `filter_buffer`, `gp_estimate`, `plot_learning`, `stats_eval_rcb`, `plot_eval3way_ko` 가 전부 이름으로 읽는다 |
| **stats 열 추가** | 소비자 전부가 이름으로 읽고 위치기반 `csv.reader` 는 저장소에 0건이므로 **뒤에 붙이면 안전**하다(`sac_calibrator.py` 헤더 주석도 같은 규칙). 단 변경 전후로 **resume 하면 한 세션에 헤더가 두 종류** 섞인다 — `check_r120_resume.py` 의 `runtime_module_sha256` 가드가 그 경로를 막는다. 검증: `grep -rn 'csv.reader' tools/ payload_rl/` 가 비어야 하고 헤더 문자열을 단정하는 테스트가 없어야 한다 |
| **`fwd_metrics_source` / `fwd_truncated`** (2026-08-31 신설) | 지표 출처를 잃으면 정상 4m 측정과 조기종료 측정을 사후에 구별할 수 없다. 값은 `marker_normal`(정상+settle) / `marker_abort`(절단) / `lidar` / 빈 문자열(측정 전 폐기). **앞으로의 분석은 `fwd_truncated` 로 걸러야 한다** — 예전처럼 "abort 행이면 지표가 NaN" 이라는 전제를 쓰면 절단행을 정상행으로 섞는다 |
| **abort 경로의 지표 소비** (`_consume_forward_metrics_once`) | abort 에서 **무조건** 추출하면 두 곳이 깨진다 — settle abort 는 이미 추출·버퍼 비움 후라 재추출이 빈 dict 로 **유한값을 NaN 으로 파괴**하고(v4 uid 37·47), lidar 경로는 `_fwd_metrics` 가 `_lidar_trajectory.metrics()` 라 **다른 센서 값이 같은 열에 섞인다**. 그래서 "이미 값이 있으면 손대지 않는다" 가 불변식이다. 보상은 이 지표에서 나오지 않는다(`mdp.compute_reward(d_lat…)`) — 동결된 보상 계약과 무관하다. 회귀 테스트: `tools/tests/test_fwd_metrics_single_consume.py` (T-A~T-G) |
| **탐색 C 단일 이벤트 권위 `expc_events.jsonl`** (2026-09-01 신설) | 동결 30-cell 스케줄의 위치·검열·종결 **정본**이다. `cell_outcomes.jsonl`·`block_aborts.jsonl` 은 **폐지** — 그 파일을 읽거나 쓰는 코드를 되살리면 권위가 둘로 갈라진다. 레코드 5종(session_header/trial_open/action_pending/trial_final/session_end), 검증은 `EXPC.replay_events()` 하나를 runtime resume 과 분석기가 공유한다. `ss_contract_manifest_sha256`(64-hex) 파라미터가 없으면 동결 세션이 시작을 거부한다 — launcher 가 pin 해야 한다. 재생 오류·open trial·session_end 는 전부 시작/복원 거부 사유다(fail-closed). 회귀: `tools/tests/test_expc_event_replay.py` + `test_exploratory_c_contract.py` |
| **검열 stats 증거 행** (2026-09-01) | 모든 검열 exit(`_close_censored_attempt`)이 stats 1행을 남긴다(`_write_censor_stats_row`). 재생 규칙이 회계 전이(advance/stay/abort)에 `stats_written=True` 를 요구하므로, stats 를 안 쓰는 검열 경로를 추가하면 **동결 세션이 integrity 종결된다**. stats 실패의 유일한 출구는 `integrity_*` 사유의 end_incomplete 다 |
| **stats identity 3열 `run_id,segment_id,cell_id`** (2026-09-02, F5, 맨 뒤에 추가) | 동결 C 에서만 채워지고 legacy 는 빈값/-1 이다(이름 기반 소비자 무영향 — 09-01 impact-check 안전 판정). `analyze_exploratory_c` 2.2.0 은 이 셋을 **필수 열**로 요구하고 event final 과 `(run, segment, uid, cell, block, arm, outcome)` 으로 대조한다 — 09-02 이전 세션 CSV 는 이 분석기의 입력이 아니다. `_stats_identity_kwargs()` 가 `_stats_metric_kwargs()` 에 합쳐지므로 `_stats_metric_kwargs` 를 넘기지 않는 새 `_write_stats` 호출은 identity 를 잃는다 |
| **탐색 C 전용 런처 `scripts/s2_exploratory_c.sh`** (2026-09-02 신설) | 런처의 fresh/`--resume` 은 **산출물 모드**이고 ROS 노드의 `resume` 파라미터는 "checkpoint 를 로드한다" 의 의미라 **두 모드 모두 `resume:=true`** 다. `eval_mode=true && resume=false` 면 노드는 checkpoint 를 읽지 않은 초기 가중치로 A1 을 돌린다(Codex `20260902_141059` F1) — 그래서 `eval_ckpt_sha256` pin 을 함께 주고, 노드 `_load_checkpoint` 가 파일 sha 를 대조하며, 동결 C `_ensure_event_session` 이 **실제 로드한 sha** 와 pin·동결값(`EXPC.CKPT_SHA256`) 일치를 시작 게이트로 요구한다(`SS_SESSION_REFUSED ckpt:not_loaded`). 계약 manifest 는 `tools/expc_manifest.py` 하나가 만들고(정규 JSON sha) 런처→노드 header→analyzer `--manifest` 삼중 일치. 재개는 `tools/check_expc_resume.py`(read-only) 통과 필수. `--check` 는 파일 무기록·ROS 무호출. `PAYLOAD_RL_WS`/`PAYLOAD_RL_PY` 는 테스트/대체 워크스페이스용 override 이며 preflight 에 기록된다. 회귀: `tools/tests/test_expc_launcher_contract.py` |
| **학습 비활성 증거 (탐색 C)** | `meta.json` 은 eval 에서 만들어지지 않는다(`_save_checkpoint` no-op) — 사후 게이트로 쓰지 말 것. 증거는 manifest/preflight 의 exact params + 설치 parity + eval-mode skip 회귀 + 시작 시 sha 검증이며, "세션 전후 sha 동일" 은 사람이 `expc_manifest.py verify --manifest <file> --expect-sha <sha>` 로 확인한다 |
| **동결 프로토콜 선택 (`expc_c_v3` / `expc_a0_v1`)** (2026-09-02) | 프로토콜은 `payload_rl/exploratory_c.py` 의 `Protocol` 객체 하나로 고른다 — v3 는 모듈 상수를 묶은 `C_V3`, A0 는 별도 불변 모듈 `exploratory_a0.py`(사전등록 v2 sha `354b3db9…8386`, 15블록×4팔 시퀀스 `029c51ad…`). FSM 은 `EXPC.protocol_for_schedule(스케줄)` 로 **정확히 하나**를 매핑하고, `ss_expc_protocol` pin 이 그 id 와 다르면(또는 A0 인데 비어 있으면) 시작 거부. 런처는 `s2_exploratory_c.sh`(v3) / `s2_exploratory_a0.sh`(EXPC_PROTOCOL=expc_a0_v1 래퍼), manifest `--protocol`, analyzer `--protocol`(manifest 없으면 필수 — 추정 안 함). **v3 manifest(protocol_id 없음)는 v3 로만 읽힌다.** `ss_expc_protocol` 은 노드에 **선언된** ROS 파라미터다(미선언이면 rclpy 가 예외 → FSM 이 '읽을 수 없다' 로 거부). pin 검증은 `start_session` 에서 스케줄 매핑과 **독립적으로** 먼저 돈다(미등록 id·모듈 부재·매핑 불일치·동결 스케줄에 빈 pin 전부 거부). 필수 프로토콜 모듈 import 실패는 삼키지 않는다(설치본에 `exploratory_a0.py` 가 없으면 세션이 죽어야 한다 — parity 목록·manifest code 에 포함). 계약 객체는 tuple/MappingProxy 로 불변 A0 는 zero delta 를 같은 apply 경로로 보내고 `_condition_uses_policy("A0")=False`, 블록 4. 회귀: `tools/tests/test_expc_a0_protocol.py` |
| **자동 종결·eval attempt 폐쇄** (2026-09-02) | 마지막 cell 소비 후 `_to_wait_return` 이 WAIT_RETURN 대신 `_finish_session` 을 부른다(추가 [f] 불필요). eval 성공 경로가 attempt 를 닫아 다음 decide 의 원장 backstop 거짓 경보가 사라짐. 두 변경 모두 과학 설계 불변(Codex `20260902_183433` 6) |
| 조건 정의(A/B/C 의 offset·질량) | `plot_eval3way_ko.py` 의 `COND` 부제에 값이 글로 적혀 있다. 조건을 바꾸면 그림 라벨이 조용히 거짓말을 한다 |
| **조건 라벨을 늘릴 때** (`ss_eval_sweep_y` 의 `Y0..Y9` 등) | 세 곳을 같이 고쳐야 한다 — `_condition_offsets`(값), **`_condition_uses_policy`(빠뜨리면 정책이 호출돼 사전 고정 설계가 무너진다)**, `_schedule_block_size`(블록 크기 오산). 그리고 `tools/analyze_lidar_official.py`·`estimate_lidar_mount_yaw.py`·`join_marker_lidar.py` 는 `condition in ("A","B","C")` 로 **조용히 필터**하므로 새 라벨 행이 분석에서 사라진다 |
| **평가 결과 폴더 ↔ GP 입력** | `gp_estimate.py` 는 `BASE/YYYYMMDD/stats/` 를 읽지만 평가는 `results_dir/YYYYMMDD/stats/` 에 쓴다. **평가·sweep 자료는 GP 기본 경로에 자동으로 안 잡힌다** — `--stats-glob` 으로 명시할 것 |

---

## 7. 미해결

- **정착 시간 미검증** — 페이로드를 달고 `measure_settle --mode param` 을 돌려야 한다.
  판정선은 3.87s (액션→전진 최소 간격 실측). 08-05 데이터는 이 전제 미검증 상태로 쓴다.
- **d_lateral 4m 잔차 sd** — 스케일 **자체는 검증됐다**: 06-09 격자(19점, [2,3,4,5]m ×
  5횡편차) 재분석 결과 pooled 기울기 0.9684 ± 0.0186 (−3.2%, 1과 t=−1.70 으로 구별 안 됨,
  허용 ±5% 안). 남은 건 **4 m 잔차 sd 2.63 cm** 하나다 — 다른 거리(0.35~0.96 cm)의 6~7배고,
  B vs C 차이 0.9~1.8 cm 보다 크다. 06-09 은 흰 여백 수정(08-03) 전이고 그때 4~4.5 m
  검출률이 36%(현재 100%)였으므로 검출 품질 탓으로 보인다.
  **검증 명령** (4 m 한 거리, 횡 5점, 10분 — 06-09 과 같은 도구라 전후 비교가 깨끗하다):
  `ros2 launch payload_rl marker_accuracy.launch.py`
- **검출 3.55 Hz vs 벤치마크 5.7 fps** — 62%. ZED 발행율인지 노드 내 부하인지 미확인.
  ZED 켜질 때 `ros2 topic hz /zed/zed_node/rgb/image_rect_color` 로 갈린다.
- **GP 입력 ≠ SAC 입력** — GP 는 세션 폴더의 stats 전부(짧게 죽은 세션 포함)를 읽어
  n 이 버퍼보다 크다 (08-05: GP 105 vs 버퍼 100).

---

## 8. 자주 밟는 함정

**서로 다른 키를 조인한다** — 오늘 두 번 밟았다. 둘 다 **에러 없이 그럴듯한 답**을 낸다.
- `marker_frames_*.csv` 의 `episode_id` 는 `trial`(1~100)이 아니라 **`uid`**(75~175).
  범위가 겹치는 구간에서 우연히 매칭돼 25건이 조인됐다.
- 버퍼 인덱스(`buffer_size-1`)는 **그 버퍼를 만든 세션 안에서만** 유효하다. 전체 세션을
  훑었더니 04-23 의 idx=63 이 08-05 버퍼의 63번으로 잡혔다.

**액션값은 컬럼이 아니라 문자열에 있다** — stats 의 `delta_*` 컬럼은 비어 있고, 값은
로그 `detail` 의 `dx=… dy=… dm=…` 에 들어 있다.

**경로가 코드에 박혀 있는지 본다** — `gp_estimate.py` 는 `20260612` 가 하드코딩돼 있어
새 데이터를 모아도 조용히 옛 결과를 냈다(08-06 수정). `plot_offline.py`(ws 전용)는
아직 4월 variant 목록이 박혀 있다 — 쓰지 말고 `plot_learning.py` 를 쓴다.

**선행 측정을 찾을 때 ws 결과 폴더도 훑는다** — 저장소 `results/payload_rl/` 에만 있는 게
아니다. 실제로 08-06 에 "마커 스케일 검증이 없다" 고 하루 종일 말했는데, 06-09 격자 측정
19점이 `~/chamdog_ws/results/payload_rl_stationary/marker_accuracy/` 에 그래프까지 있었다.
도구(`marker_accuracy_eval.py`)도 ws 전용이라 저장소 grep 으로는 안 잡힌다.

---

## 변경 이력

| 날짜 | 내용 |
|---|---|
| 2026-09-03 | **A0 sync/build 실행 (사용자 승인 `decisions/*_user_approved_sync_build_for_a0`)** — dry-run ws-only 31줄 전부 구버전(역방향 손실 없음). 41파일 복사, colcon 2.10s. 계약 모듈 **9개** 3자 hash 동일(`sac_calibrator` 227ec5d5, `stationary_fsm` b2df0c67, `exploratory_c` 97e76dfc, `exploratory_a0` afb4b134). 설치본 `sac_calibrator.py` 에 `D("ss_expc_protocol","")` 선언 확인. 설치본 `s2_exploratory_a0.sh --check` **rc 0**(manifest sha `7a1db3e3…c371`, PARAMS `ss_expc_protocol:=expc_a0_v1`·`ss_n_trials:=60`), results_base 무변화, ROS 프로세스 없음. v3 런처 `--check` 도 통과(manifest `9dacbfb9…5964` — 코드 hash 가 달라 09-02 세션 manifest `f3c37c16…` 과 다른 것이 정상; 그 세션은 archive a6e7912 로 검증) |
| 2026-09-03 | **A0 런타임 구멍 6건 폐쇄**(Codex `20260902_230148` F1~F6) — `ss_expc_protocol` 파라미터 선언, start_session 의 매핑 독립 pin 게이트, 필수 프로토콜 모듈 ImportError 전파, `exploratory_a0.py` parity/manifest 포함, 계약 불변화, analyzer 프로토콜별 constraints, 래퍼 bytes pin. 수정 전(db20895)에서 신규 회귀 7개 실패 확인. 전체 244 passed. 설치본은 여전히 v3 코드(parity 게이트에서 정당 실패) |
| 2026-09-02 | **A0 4팔 프로토콜 구현**(사전등록 v2 동결 `354b3db9…8386`, Codex 설계 승인 `194835`/구현 착수는 사용자 지시) — `exploratory_a0.py` 계약 모듈, EXPC `Protocol` 레지스트리·재생기 header `protocol_id` 규칙, FSM 프로토콜화(+`ss_expc_protocol` 게이트), manifest/가드/런처(래퍼)/analyzer 3.0.0(paired-block t primary·sign-flip·4팔 |bias| 모형 민감도) 프로토콜 인식, 운용 수정 2건. v3 보존 게이트(`expc_v3_preservation.md`, 커밋 a6e7912) 통과 후 진행. 전체 235 passed. 설치본 동기화·물리 검증 미수행 |
| 2026-09-02 | **sync/build 실행 (사용자 승인 `decisions/*_user_approved_sync_build_for_launcher`)** — dry-run 의 ws-only 줄 30개는 전부 이번 변경이 대체한 구버전 줄(역방향 손실 없음). `sync_to_ws.sh --apply --build` → 40파일 복사(실변경 `exploratory_c.py` 신규·`sac_calibrator.py` 45줄·`stationary_fsm.py` 1060줄), colcon 2.14s, shebang 복원 5. 계약 모듈 8개 **3자 hash 동일**(`sac_calibrator` d78bd313, `stationary_fsm` 8113c7d5, `exploratory_c` 2f0b8f12). 설치본에서 `s2_exploratory_c.sh --check` **rc 0**: 게이트 8건 통과, manifest sha `f3c37c16…b75b`, results_base 무변화, ROS 프로세스 없음 |
| 2026-09-02 | **탐색 C marker-only 런처 구현**(Codex 승인 설계 v2 `141627`) — `scripts/s2_exploratory_c.sh`, `tools/expc_manifest.py`, `tools/check_expc_resume.py`. 노드 `eval_ckpt_sha256` 파라미터(로드 sha 대조)·FSM 시작 게이트·header `eval_ckpt_sha256`·재생기 pin(`EXPC.CKPT_SHA256`)·F4 streak 방향 규칙(FSM load/시작·가드), analyzer 2.3.0(`--manifest` 삼중 일치, partial/allow_empty 모드). 소스/fixture 수준(가짜 WS·ros2 shim) 검증만 — sync/build·ROS·물리 미수행 |
| 2026-09-02 | **F5 stats identity 결속** — stats 헤더 끝에 `run_id,segment_id,cell_id` 추가(동결 C 만 채움, fall 행에도 uid/조건/블록/identity 추가). 분석기 2.2.0: 3열 필수, event final 과 identity·outcome 대조, `stats_written=false` 인 trial 의 행 존재는 주장 모순으로 거부, 재개 segment 별 결속. 소스/fixture 수준 검증만 — 설치본 동기화·물리 검증 미수행 |
| 2026-09-01 | **탐색 C 단일 이벤트 권위 배선** — Codex 승인 설계(`20260901_163706`)대로 `expc_events.jsonl` 5종 레코드를 FSM 에 배선(게이트→pre-append 재생→header→trial_open→action_pending→stats→trial_final→session_end→done 내구화). cell_outcomes/block_aborts journal 및 reader·reconciler 삭제, resume 는 `replay_events` 재생이 정본. 검열 전부에 stats 증거 행(감사 결함 B 폐쇄), durable append 실패는 각각 fail-closed. `ss_contract_manifest_sha256` 파라미터 신설. 소스 수준 fixture 검증: 실제 생성자 흐름(abort/fall/open-crash 재시작)이 재생 PASS/거부 — 설치본 동기화·물리 실행은 미수행. `pytest -q tools/tests` 193 passed |
| 2026-09-01 | **sync/build 실행 (사용자 승인)** — 08-31 의 abort lifecycle 수정과 stats 열 2개를 설치본에 반영했다. `bash scripts/sync_to_ws.sh --apply --build` → 39개 파일 복사(실제 변경은 `stationary_fsm.py` 71줄·`sac_calibrator.py` 13줄), `colcon build --symlink-install` 2.16s, shebang 복원 5개. **역방향 손실 없음** — dry-run 의 ws-only 줄 6개는 전부 이번 수정이 대체한 구 버전 줄이었다(`stop_collecting()` 블록, 옛 stats row). 적용 후 실측: source/ws/build 6개 모듈 **3자 hash 동일**(`stationary_fsm` `7515b2ab5442`, `sac_calibrator` `2959228cb04c`, 나머지 4개 불변), `build/payload_rl/payload_rl` 는 src 를 가리키는 **symlink 로 재확인**(기준 문서 기술 정확). `SEED=20260826 s2_collect_sitea_r120.sh --check` **전부 통과**하고 preflight provenance 의 `runtime_module_sha256` 이 새 hash 를 가리킨다. `--check` 는 출력만 하고 잔존물을 만들지 않았다. `pytest -q tools/tests` 104 passed, `git diff --check` PASS. 미승인 seed(`SEED=20260901`)는 게이트가 거부했다 — 승인값은 20260826 |
| 2026-08-31 | **live abort 지표 결측 수정 + B 복구 sidecar (Codex 6라운드 적대 검증 반영)** — abort 가 `get_forward_phase_metrics()` 를 부르지 않아 R120 v4 P 5행(uid 16/20/22/30/42)의 `d_lat_bias` 가 결측됐다. 원인은 데이터 부재가 아니라 추출 호출 누락(`stop_collecting()` 은 버퍼를 비우지 않는다). ① `stationary_fsm._consume_forward_metrics_once()` — **단일 소비 + 센서 출처 확인**(lidar 모드는 marker 를 소비하지 않는다)으로 settle·lidar 경로를 보호하고 `fwd_metrics_source`·`fwd_truncated` 열 추가. 보상 계약 무영향(abort 보상은 `mdp.compute_reward(d_lat…)`). ② `tools/recover_p_bias.py` **2.0.0** — 봉인된 v4 를 원본 무수정으로 복구하는 sidecar 생성기. **입력은 검토·고정된 manifest 에서만** 나온다(세션 디렉터리 열거는 pin 이 아니다), 정상 67행 `round(·,4)` 재현·3-way 행동 결속·원장 final UID 전역 유일성·결측 사유+프레임 종단 서명·frame identity 를 모두 fail-closed 로 요구하고, 도구·의존 모듈 hash 와 런타임을 산출물에 기록한다. 2단계 CLI: `--write-manifest` → 검토·pin → `--manifest --out`. ③ 테스트 32개 추가 → `pytest -q tools/tests` **104 passed**. 실측: 재현 최대오차 bias `4.9926e-05` m, y* CC67 −29.278 → REC72-all −28.326 mm (bootstrap SD 0.30 cm, all−under +1.275 mm). **설치본 미반영** — 승인 후 `sync_to_ws.sh --apply --build` 필요. 영향 매트릭스 3행 추가 |
| 2026-08-26 | **R120 sync/build 실행** — 저장소 → `chamdog_ws/src/payload_rl` 코드 20개(신규 12·변경 8) + `sac_stationary_config.yaml`(R120 키 3개) 반영, `colcon build --packages-select payload_rl --symlink-install` + shebang 복원 5개. 08-18 이후 stale 이던 런타임이 해소되고 `SEED=20260826 s2_collect_sitea_r120.sh --check` **전부 통과**(rc=0). 역방향 손실 없음 — ws 전용 줄은 전부 저장소가 뒤에 고친 구 버전 줄이었고 ws 전용 모듈 7개는 sync 대상이 아니다. 영향 매트릭스 3행 추가 |
| 2026-08-20 | (2) **offset_y sweep 조건 신설** — `ss_eval_sweep_y` + 스케줄 라벨 `Y0..Y9`. 정책을 호출하지 않고 사전 고정 수준만 적용한다. 08-10 수집이 첫 32 step 만 무작위였고 이후 온라인 정책이 탐색을 좁힌(마지막 1/3 sd 0.044→0.029) 설계 결함을 없애기 위한 것. `tools/make_sweep_y_schedule.py`(균형·결정성·폐기위험 게이트), `scripts/s2_sweep_y.sh`, `tools/tests/test_sweep_y_contract.py` 동반. 영향 매트릭스 2행 추가 |
| 2026-08-20 | (1) 문서 정정 — "시스템 python3 는 `import scipy` 가 실패하는 게 정상" 은 **더 이상 사실이 아니다**. 실측 scipy 1.15.3 / numpy 1.23.5 로 정상 import 된다 (numpy 가 2.2.6 → 1.23.5 로 내려가 불일치 해소). 다만 학습·GP 는 여전히 전용 env 를 쓴다 |
| 2026-08-11 | (4) **ckpt 가 구조·action scale 을 들고 다닌다** — `agent.checkpoint_arch()`/`ArchCheckMixin` 신설, `save()` 에 `arch`·`action_scale`·`action_bias` 추가, 노드가 ckpt 기준으로 agent 재구성(`_rebuild_agent_for_ckpt`), **eval_mode 로드 실패는 치명**(`_fail_or_warn`), 기동 배너에 `loaded ckpt` 표시. 영향 매트릭스 2행 추가 |
| 2026-08-11 | (3) `plot_lidar_room.py` 신설 — 벽·궤적·마커대조. **부호 있는 평균으로 대조할 것**(mean\|.\| 은 잡음 정류로 부풀어 절편 +7.05cm 가 생겼다). rosbag 불필요(CSV+사이드카로 충분), Foxglove 재생은 파생 토픽만 |
| 2026-08-11 | (2) `colcon build` 직접 실행이 shebang 을 깨 노드 기동 실패 — `sync_to_ws.sh --apply --build` 강제를 영향 매트릭스에 추가 |
| 2026-08-11 | `ss_min_frames_forward` 20 → **14** (B장소 조도로 프레임률 3.7→2.6Hz, 폐기율 59%). 사전등록 §8 동시 개정. ws↔저장소 config 양쪽 동기화 |
| 2026-08-07 | 보고용 한글 그림 `plot_eval3way_ko.py` 신설(§5) — 진단용/보고용 구분 명시. 프레임 로그 시행 분리를 stats 정합으로 검증(06-12 C 세션 `episode_id` 중복 대응) |
| 2026-08-06 | 최초 작성. `s3_offline.sh`·`plot_learning.py`·노트북 신설, `gp_estimate` 경로 인자화, pose flip 필터 추가, d_lat 가드를 프레임 기준으로 수정 |
| 2026-09-03 | **A0 4팔 물리 세션 완주** `expa0_sitea_20260903_v1`(60/60 success, 검열 0, 42.4 분, manifest `7a1db3e3…7c371` verify PASS). 사전 지정 분석: primary E[|b_A0|−|b_A3|] **+4.36 cm** CI [−0.72, +9.44] t=1.84 p=0.087 → **fail_to_reject**(무효과 아님 — CI 가 0 을 배제할 정밀도가 없었다; 관측 쌍차 SD 9.17 vs 사전등록 시나리오 6.26 cm); sign-flip p=0.0877; 4팔 |bias| 모형 민감도 +4.36 [+0.38, +8.34] p=0.033(판정 아님); 탐색 A0−A1 +4.19, A0−A2 +0.29. 팔 평균 부호/절댓값 cm: A0 −9.58/9.58 · A1 +4.68/5.38 · A2 +9.29/9.29 · A3 +1.48/5.22. 모니터 "출발 보정값" 은 공통 baseline 만 표시(UI 혼동, 처치는 정상 — Codex 14:15·Claude 독립 확인). 산출 `results/payload_rl/exploratory_a0_20260903/` |
