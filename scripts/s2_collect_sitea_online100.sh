#!/bin/bash
# ⛔ **폐기된 계약 (2026-08-24) — 실행 경로 없음.** 이 파일은 문서로만 남는다.
#
# 무엇이었나: Site-A O100 수집 launcher. warmup_steps 32 (1~32 random, 33~100 online SAC),
#   ss_n_trials 100, x±0.04 / y±0.06 / mass±2.0, resume=false, fresh path.
#
# 왜 폐기됐나: 2026-08-24 사용자 결정으로 R120(120 전량 무작위 · 수집 중 학습 0회 ·
#   오프라인 학습)으로 전환됐다. **수집 명령은 `scripts/s2_collect_sitea_r120.sh` 다.**
#   사용자 원문: "그리고 warmup은 120개 무작위로 할게. 어차피 고정무게는 밴딧이라 오프라인
#   학습으로 진행하면 될 것 같아. SAC는 이후에 참외 추가 실험에서 연속적이니까 거기서 사용할게."
#
# ── 왜 opt-in 실행 경로까지 없애는가 (2026-08-25, Codex 재검토 20260825_132608) ──────
# 08-25 에 `--allow-deprecated-o100` 명시 opt-in 을 넣었지만 Codex 가 그 경로가 **영구 red**
# 임을 지적했다: opt-in 뒤 코드가 `install/payload_rl/lib/payload_rl/sac_calibrator` 를
# `grep ss_delta_y_range` 하는데 그 파일은 964 B easy-install entry script 라 어떤 빌드에서도
# 그 문자열을 갖지 않는다. 즉 "이력 재현용" 이라면서 재현이 끝까지 되지 않는 경로였다.
#
# 더 결정적인 사실: 이 파일은 **08-21 O100 세션을 돌린 스크립트가 아니다.** git 이력상
# `0b61a09`(2026-08-24 19:22)에서 처음 추가됐고 같은 날 19:50 경 폐기됐다 — 실제 08-21 수집은
# 이 파일 없이 이뤄졌다. 따라서 이 파일을 실행 가능하게 두는 것은 이력 재현이 아니라
# **폐기된 계약으로 새 데이터를 만들 위험**일 뿐이다. 그래서 runtime resolver 를 이식하는 대신
# (Codex 선택지 1) 실행 경로 자체를 제거한다 (선택지 2).
#
# 그때의 전체 본문(파라미터 목록·게이트 포함)이 필요하면 git 에서 꺼낸다:
#   git show 850963e:scripts/s2_collect_sitea_online100.sh    # 폐기 표시가 붙은 마지막 판
#   git show 0b61a09:scripts/s2_collect_sitea_online100.sh    # 최초 추가 판
# 그 판들도 위 stub grep 결함과 무검증 `"$@"` passthrough 를 갖고 있으므로, 되살릴 일이 있으면
# R120 launcher 의 인자 파서와 `resolve_runtime_pkg()` 게이트를 함께 이식해야 한다.
set -euo pipefail

echo "════════════════════════════════════════════════════════" >&2
echo " ⛔ 폐기된 계약: O100 (warmup 32 / 100 trial / online SAC)" >&2
echo "    2026-08-24 사용자 결정으로 R120 으로 전환됐다." >&2
echo "    이 스크립트에는 **실행 경로가 없다** (opt-in 플래그도 없다)." >&2
echo "════════════════════════════════════════════════════════" >&2
echo "[FAIL] 폐기된 O100 계약은 실행할 수 없다." >&2
echo "       수집 명령:  bash scripts/s2_collect_sitea_r120.sh --check <세션명>" >&2
echo "       그때의 본문: git show 850963e:scripts/s2_collect_sitea_online100.sh" >&2
echo "       (이 파일은 08-21 세션을 돌린 스크립트가 아니다 — 08-24 신규였다)" >&2
exit 1
