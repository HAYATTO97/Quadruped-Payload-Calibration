# 탐색 C v3 실행 소스 보존 기록 (살아있는 문서)

**마지막 실측 검증: 2026-09-02** — 아래 검증 명령으로 PASS.

세션 `expc_sitea_20260902_v1` 이 실행된 **정확한 소스·도구 상태**를 Git 커밋으로 고정한다.
이후 공유 런타임 모듈(`stationary_fsm.py`·`sac_calibrator.py`·`exploratory_c.py` 등)이 A0 프로토콜
때문에 바뀌어도, v3 manifest 의 `code`/`tools` hash 재검증은 **이 커밋의 archive 를 `--project`
로** 돌린다 (Codex `20260902_183433` 5항, 사전등록 A0 v2 §6-2).

| 항목 | 값 |
|---|---|
| v3 contract manifest sha256 | `f3c37c16fe91eafefcd6c053594fa89ae11ab5e2e045412588b7ed32c69ab75b` |
| manifest 사본(repo) | `results/payload_rl/exploratory_c_20260902/expc_sitea_20260902_v1_contract_manifest.json` |
| 보존 커밋 (소스·도구 상태) | `a6e7912` (누적: 2b43af3 → 3b5955d → 3793166 → a6e7912) |
| 사전등록 v3 sha256 | `7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c` |
| checkpoint | `results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/seed11_20260828_174215.pt` sha `3766bb7c…d823` (git 미추적 — 검증 시 archive 에 복사) |

## 검증 명령

```bash
A=$(mktemp -d); git archive a6e7912 | tar -x -C "$A"
mkdir -p "$A/results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints"
cp results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/seed11_20260828_174215.pt \
   "$A/results/payload_rl/model_select/sitea_4.0m_r120_20260828_v4/checkpoints/"
~/torch_env/bin/python3 "$A/tools/expc_manifest.py" verify \
  --manifest results/payload_rl/exploratory_c_20260902/expc_sitea_20260902_v1_contract_manifest.json \
  --project "$A" --expect-sha f3c37c16fe91eafefcd6c053594fa89ae11ab5e2e045412588b7ed32c69ab75b
```
회귀: `tools/tests/test_expc_v3_preservation.py` 가 같은 절차를 자동으로 돈다.

## 영향 매트릭스

| 이걸 바꾸면 | 깨지는 것 |
|---|---|
| 보존 커밋을 rebase/amend 로 재작성 | 커밋 hash 가 바뀌어 이 표와 회귀가 죽는다 — 이 브랜치의 a6e7912 이전 이력은 재작성 금지 |
| `expc_manifest.verify_manifest` 의 rehash 규칙 변경 | archive 안의 **옛 verify 코드**를 쓰므로 새 규칙과 어긋날 수 있다 — 검증은 항상 archive 의 도구로 |
| checkpoint 파일 이동/삭제 | v3·A0 재검증 모두 실패(ckpt sha pin) |

## 미해결
- 없음.

## 변경 이력
| 날짜 | 내용 |
|---|---|
| 2026-09-02 | 신설. archive a6e7912 로 v3 manifest 재검증 PASS, archive 전체 테스트 222 passed |
