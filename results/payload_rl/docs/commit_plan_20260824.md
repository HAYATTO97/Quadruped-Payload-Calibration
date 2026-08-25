# 미커밋 변경 커밋 분리 계획 — 2026-08-24

현재 HEAD `d445836` 이후 여러 날짜·작성자의 변경이 같은 worktree와 tracked 파일에 섞여 있다.
경로 전체를 한 번에 stage하면 provenance가 사라지므로 아래 순서를 사용한다.

## 그룹 A — 2026-08-24 Codex 후속 작업 (독립 커밋 가능)

- `results/payload_rl/docs/phase1_next_prereg_20260824.md`
- `tools/run_hidden_ablation.sh`
- `tools/summarize_hidden_ablation.py`
- `tools/tests/test_summarize_hidden_ablation.py`
- `results/payload_rl/phase1_20260824/c_axis_hidden_v1/` 중 summary, eval JSON, CSV/log만
- 두 8월 21일 Phase 1 문서의 2026-08-24 보정 문단

checkpoint `*.pt`는 summary JSON에 SHA256이 기록돼 있으므로 기본 커밋에서 제외한다.
원본·재실행 artifact를 보존하되 Git binary 증가 여부는 별도 결정한다.

## 그룹 B — 2026-08-21 Claude/Codex Phase 1 핵심 (hunk 검토 후 커밋)

`agent.py`, `train.py`, `mdp.py`, `sac_calibrator.py`는 8월 11일 이후 변경과 8월 21일 변경이
같은 파일에 섞였다. 경로 단위 stage를 금지하고 entropy 좌표, split seed, x/y 범위,
checkpoint scale 결함 수정 hunk를 각각 검토한다. O100 launcher, 분석 도구, 관련 테스트와
8월 21일 Phase 1 문서·요약 artifact는 이 코드 hunk와 함께 묶는다.

## 그룹 C — 이번 범위 밖, stage 금지

LiDAR 장거리·제동, melon sequence, 기존 notebook/report, 과거 실험 results와 8월 21일 이전
대규모 untracked 파일은 이번 Phase 1 후속 커밋에 넣지 않는다. 작성자나 검증 상태가 불명확한
파일도 별도 감사 전까지 유지한다.

## 커밋 전 gate

1. `git diff --check`와 관련 회귀 테스트 PASS.
2. stage 목록을 `git diff --cached --name-status`와 `--stat`으로 재확인.
3. checkpoint·rosbag·원본 CSV가 의도치 않게 stage되지 않았는지 확인.
4. 그룹 A 커밋 뒤에도 그룹 B/C 변경이 worktree에 그대로 남는지 확인.
