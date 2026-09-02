"""무보정 대비 개선 물리시험(A0 4팔) — **동결 계약 v1** (protocol_id `expc_a0_v1`).

정본 문서: `results/payload_rl/docs/exploratory_a0_physical_prereg_20260902_v2.md`
          sha256 `354b3db9c8a3e7acc4edddcbe9656280e1344f10a6f74183d5bce0db74c88386`

이 모듈은 `payload_rl.exploratory_c.Protocol` 인스턴스 하나를 정의하고 등록한다. 값은 사전등록
§2·§3·§7 그대로다. A0 는 baseline (0,0,8.0) 에서 **zero delta** 를 같은 apply 경로로 보낸다.
A1/A2/A3·checkpoint·clip 경계·검열 규칙은 탐색 C v3 와 동일하다(Codex `20260902_194835` PASS).
"""
from __future__ import annotations

from payload_rl import exploratory_c as EXPC

PROTOCOL_ID = "expc_a0_v1"
ARMS = ("A0", "A1", "A2", "A3")
FIXED_DELTA = {
    "A0": (0.0, 0.0, 0.0),                      # 무보정 — 같은 apply 경로로 zero delta
    "A2": EXPC.FIXED_DELTA["A2"],
    "A3": EXPC.FIXED_DELTA["A3"],
}
POLICY_ARMS = ("A1",)
SEED = 20260903
N_BLOCKS = 15
# numpy.random.default_rng(20260903).permutation(ARMS) × 15 — 사전등록 v2 §3, Codex 독립 재현
SEQUENCE = (
    "A3", "A1", "A0", "A2",   "A2", "A0", "A3", "A1",   "A0", "A2", "A3", "A1",
    "A0", "A2", "A1", "A3",   "A3", "A0", "A2", "A1",   "A1", "A3", "A0", "A2",
    "A1", "A3", "A2", "A0",   "A0", "A1", "A2", "A3",   "A1", "A2", "A0", "A3",
    "A2", "A1", "A3", "A0",   "A2", "A3", "A1", "A0",   "A1", "A0", "A3", "A2",
    "A2", "A0", "A3", "A1",   "A0", "A2", "A1", "A3",   "A1", "A3", "A0", "A2",
)
SEQUENCE_SHA256 = "029c51adfb3c4ce80762c167b2eaca65a26eaf3bbbace2f5ab1e4ce8a1bb7878"
PREREG_RELPATH = "results/payload_rl/docs/exploratory_a0_physical_prereg_20260902_v2.md"
PREREG_SHA256 = "354b3db9c8a3e7acc4edddcbe9656280e1344f10a6f74183d5bce0db74c88386"

# 공개 상수도 읽기 전용으로 — Codex `20260903_021842` 비차단 정리 (런타임은 PROTOCOL 만 읽는다)
from types import MappingProxyType as _MPT  # noqa: E402
FIXED_DELTA = _MPT(dict(FIXED_DELTA))

PROTOCOL = EXPC.Protocol(
    protocol_id=PROTOCOL_ID, arms=ARMS, fixed_delta=dict(FIXED_DELTA),
    policy_arms=POLICY_ARMS, seed=SEED, n_blocks=N_BLOCKS, sequence=SEQUENCE,
    sequence_sha256=SEQUENCE_SHA256, prereg_relpath=PREREG_RELPATH,
    prereg_sha256=PREREG_SHA256,
)
EXPC.register_protocol(PROTOCOL)
