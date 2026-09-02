#!/usr/bin/env python3
"""탐색적 C 물리시험의 **사전 지정 분석**만 수행한다 (사전등록 v3 §6).

정본: `results/payload_rl/docs/exploratory_c_physical_prereg_20260901_v3.md`
      sha256 `7518dfa9055a3bfe42aa409e4767d3be79edd32fe2ecbb3f28314b0e2a41387c`

모형은 `bias ~ arm + block` (완전블록 고정효과). 대조는 **둘뿐이고 사전에 고정**됐다:

  주 대조  (A1,A2) 대 A3   가중 (0.5, 0.5, −1)   예상차 +9.15 cm
  부 대조  A1 대 A2        가중 (1, −1, 0)       예상차 −1.01 cm — **검출력 없음**(80% 에 382 block)

부 대조는 점추정과 신뢰구간만 낸다. `significant` 필드를 만들지 않는다 — 사전등록이 유의성
판정을 하지 않기로 했기 때문이다.

**fail-closed guard** (사전등록 §6, Codex C2)
  - 적합 **전에** design matrix full rank, 팔별 관측 ≥1, 두 대조의 estimability·유한 SE 확인
  - 완전 블록 < 6 이면 주 대조를 **보고하지 않는다**(exact 80% 는 5 block, 6 은 한 블록 여유)
  - 하나라도 실패하면 그 대조를 비우고 사유를 남긴다. 조용히 근사하지 않는다.

민감도는 항상 두 축으로 함께 낸다: `fwd_truncated` 포함/제외, 완전블록만/전체.

**회계 권위는 `expc_events.jsonl` 이다** (Codex `20260901_173909`) — stats CSV 는 측정표,
재시도 한도·cell 소비·종결은 runtime 과 같은 `EXPC.replay_events()` 재생이 정본이고,
stats 행은 event final 과 trial_uid 로 결속돼야 한다. 재생 오류·비종결·incomplete 종결·
결속 불일치는 전부 fail-closed 다.

사용:
  python tools/analyze_exploratory_c.py --stats <training_stats_*.csv> [--stats ...] \\
      --events <expc_events.jsonl> --manifest-sha256 <64hex> \\
      --out results/payload_rl/exploratory_c_20260901/analysis.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import exploratory_c as EXPC          # noqa: E402

# 프로토콜 선택 — 하나만, 명시적으로 (A0 v2 §6-1). `set_protocol()` 이 아래 전역을 바꾼다.
PROTOCOL = EXPC.C_V3
ARMS = EXPC.ARMS
BLOCK_SIZE = EXPC.BLOCK_SIZE


def set_protocol(protocol) -> None:
    global PROTOCOL, ARMS, BLOCK_SIZE, PREREG, PREREG_SHA256
    PROTOCOL = protocol
    ARMS = tuple(protocol.arms)
    BLOCK_SIZE = protocol.block_size
    PREREG = protocol.prereg_relpath
    PREREG_SHA256 = protocol.prereg_sha256
# 사전등록 §6 — 주 대조를 보고할 최소 완전 블록 수
MIN_COMPLETE_BLOCKS = 6
CONTRASTS = {
    "primary": {"weights": {"A1": 0.5, "A2": 0.5, "A3": -1.0},
                "label": "(A1,A2) 대 A3 — 정책 유래 3D 설정 대 B 3D 기준 설정의 총효과",
                "expected_cm": 9.145631,
                "gated_by_complete_blocks": True},
    "secondary": {"weights": {"A1": 1.0, "A2": -1.0, "A3": 0.0},
                  "label": "A1 대 A2 — 3축 상태의존성 상수화 (검출력 없음, 점추정·CI 만)",
                  "expected_cm": -1.014487,
                  "gated_by_complete_blocks": False,
                  "underpowered": True},
}
# ── reason 분류 — **exact allowlist + 제한된 동적 suffix** (Codex S4) ──────
# 광범위 prefix(`lidar_`, `other`)는 미등록 문자열까지 삼켜 "unknown 은 거부" 계약과
# 충돌한다. 실제 `_write_stats(reason=...)` 출력만 열거한다.
#
# **분석행**: 성공과 "조건 실패로 집계" 하기로 한 조기종료. 이 둘만 응답을 낸다.
# `lidar_stop_success` 는 라이다 종점 성공이므로 analyzed 다 — 다만 이 프로토콜은 marker
# 계측만 쓰므로 런처가 `ss_forward_distance_source:=marker` 를 pin 하고, 아래
# `--allow-lidar` 없이는 입력에서 거부한다.
ANALYZED_REASONS = ("success", "d_lateral_limit", "marker_lost_drift")
ANALYZED_LIDAR_REASONS = ("lidar_stop_success",)
# **검열 시도**: 스케줄을 소비하지 않는다. 같은 cell 에 뒤이어 분석행이 오는 것이 정상이다.
CENSORED_EXACT = (
    "user_discard", "melon_load_changed", "marker_lost_skip", "marker_lost",
    "low_frames_forward", "low_frames_reference", "apply_action_failed",
    "sensor_stall", "crash_unresolved", "other",
)
# 동적 suffix 는 **FSM 이 실제로 만드는 두 형태**만 허용한다:
#   `user_abort_<STATE>`  (세션 abort), `fall_<사유>` (전도)
CENSORED_DYNAMIC_PREFIXES = ("user_discard_", "user_abort_", "fall_")
PREREG = EXPC.PREREG_RELPATH
PREREG_SHA256 = EXPC.PREREG_SHA256
TOOL_VERSION = "analyze_exploratory_c/3.0.0"
# `fwd_truncated` 도 필수다 — 없으면 절단행을 정상행으로 섞는다(Codex F3).
# F5: identity 3열도 필수 — 없으면 09-02 이전 세션 CSV 이거나 legacy 세션이다.
REQUIRED_COLS = ("condition", "block_idx", "d_lat_bias", "reason", "trial_uid",
                 "fwd_truncated", "run_id", "segment_id", "cell_id")


def die(msg: str) -> None:
    sys.exit(f"ERROR: {msg}")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def strict_int(value, label: str) -> int:
    """정수 문자열만 받는다. `'1.5'` 를 조용히 1 로 자르지 않는다 (Codex R3)."""
    text = "" if value is None else str(value).strip()
    try:
        return int(text)
    except ValueError:
        die(f"{label} 이 정수가 아니다: {text!r} — 변환해서 수용하지 않는다")


def classify_reason(reason: str) -> str:
    """`analyzed` / `censored` / 알 수 없으면 죽는다.

    분류를 모르는 reason 을 조용히 한쪽에 넣으면 회계가 틀린 채로 결과가 나온다.
    """
    r = reason.strip().lower()
    if r in ANALYZED_REASONS:
        return "analyzed"
    if r in ANALYZED_LIDAR_REASONS:
        # 이 사전등록은 marker 계측을 pin 한다. 우회 플래그를 두지 않는다 —
        # 다른 계측 권위를 쓰려면 별도 계약이어야 한다(Codex `20260901_133228`).
        die(f"lidar outcome 이 입력에 있다: {reason!r} — v3 는 marker 계측을 pin 한다. "
            "라이다 세션은 이 프로토콜의 입력이 아니다")
    if r in CENSORED_EXACT:
        return "censored"
    for pref in CENSORED_DYNAMIC_PREFIXES:
        if r.startswith(pref) and len(r) > len(pref):
            return "censored"
    die(f"분류할 수 없는 reason 이다: {reason!r} — 계약에 먼저 등록할 것")


def fnum(value) -> float:
    text = "" if value is None else str(value).strip()
    if text == "" or text.lower() in ("nan", "none"):
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def load_events(path: str, manifest_sha256: str, *, require_ended: bool = True,
                protocol=None) -> dict:
    """이벤트 journal 을 재생해 **회계 정본**을 만든다. 어긋나면 죽는다.

    `require_ended=False` 는 재개 가드(`check_expc_resume.py`) 전용 — 비종결 스트림을
    허용하되 open trial·awaiting_end 는 재생기가 그대로 거부한다. 파일이 없으면 빈
    스트림(pos 0)으로 본다.
    """
    if not require_ended and not os.path.exists(path):
        raw = ""
    else:
        try:
            raw = open(path, encoding="utf-8").read()
        except OSError as e:
            die(f"event journal 을 읽을 수 없다: {e}")
    if raw and not raw.endswith("\n"):
        die("event journal 의 마지막 줄이 개행으로 끝나지 않는다 (partial write) — "
            "명시적 처분 없이 분석 입력이 아니다")
    records = []
    for lineno, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError as e:
            die(f"event journal line {lineno} JSON 손상: {e}")
    st, err = EXPC.replay_events(records, manifest_sha256=manifest_sha256,
                                 protocol=protocol or PROTOCOL)
    if err:
        die(f"event journal 재생 실패: {err}")
    if require_ended and not st["ended"]:
        die("event journal 이 종결되지 않았다 (session_end 없음) — 크래시/진행 중 세션은 "
            "명시적 처분 없이 분석 입력이 아니다")
    if not require_ended and st["ended"]:
        die("event journal 에 session_end 가 있다 — 이 실행은 이미 종결됐다. 재개 불가, "
            "새 SESSION 으로 시작할 것")
    if st["incomplete"]:
        die("incomplete 로 종결된 실행이다 — 안전/무결성 종결은 자동 분석 대상이 아니다. "
            "처분을 결정한 뒤 별도 계약으로 다룰 것")
    adopted: dict[int, tuple] = {}
    censored: dict[int, tuple] = {}
    for rec in records:
        if rec.get("kind") != "trial_final":
            continue
        uid = int(rec["trial_uid"])
        key = (int(rec["block"]), str(rec["arm"]))
        reason = str(rec["reason_or_outcome"])
        ident = (str(rec["run_id"]), str(rec["segment_id"]), int(rec["sched_pos"]))
        if rec["adopted"]:
            adopted[uid] = (key, reason, ident)
        else:
            censored[uid] = (key, bool(rec["stats_written"]), reason, ident)
    return {"state": st, "adopted": adopted, "censored": censored,
            "run_id": st["run_id"], "n_records": len(records)}


# event final reason ↔ stats reason 의 **좁고 명시적인** canonical mapping.
# FSM 은 `discard_current_trial()` 의 stats 행만 `{reason}_{prev_state}` 로 쓴다
# (활성 4 state). 그 외 모든 검열·채택 reason 은 event 와 stats 가 exact 일치해야 한다.
# 광범위 prefix 로 임의 suffix 를 받지 않는다 (Codex `20260901_175720`).
_DISCARD_STATES = ("SS_STANDSTILL", "SS_DECIDE", "SS_FORWARD", "SS_MEASURE")
CANONICAL_STATS_REASONS = {
    "user_discard": tuple(f"user_discard_{s}" for s in _DISCARD_STATES),
}


def _stats_reason_matches(event_reason: str, stats_reason: str) -> bool:
    if stats_reason == event_reason:
        return True
    return stats_reason in CANONICAL_STATS_REASONS.get(event_reason, ())


def bind_events(rows: list[dict], ev: dict) -> None:
    """stats 행 ↔ event final 결속 — event 가 정본이다.

    분석행은 채택 final 과 **전단사**(양쪽 누락·초과 모두 fatal), 검열행은 비채택
    final 에 결속, event 가 `stats_written` 을 주장한 검열은 stats 행이 실재해야 한다.
    """
    analyzed = {r["trial_uid"]: r for r in rows if r["kind"] == "analyzed"}
    censrows = {r["trial_uid"]: r for r in rows if r["kind"] == "censored"}

    def _check_identity(uid, row, ident, what):
        run_id, segment_id, pos = ident
        if row["run_id"] != run_id:
            die(f"uid {uid} {what}의 run_id {row['run_id']!r} 이 event {run_id!r} 와 "
                "다르다 — 다른 실행의 CSV 가 섞였다")
        if row["segment_id"] != segment_id:
            die(f"uid {uid} {what}의 segment_id {row['segment_id']!r} 이 이 trial 을 "
                f"기록한 segment {segment_id!r} 와 다르다")
        if row["cell_id"] != pos:
            die(f"uid {uid} {what}의 cell_id {row['cell_id']} 이 event sched_pos {pos} "
                "와 다르다")

    # 모든 C 행은 이 실행의 run_id 여야 한다 (event 에 없는 uid 라도 먼저 잡는다)
    foreign = sorted({r["run_id"] for r in rows if r["run_id"] != ev["run_id"]})
    if foreign:
        die(f"event run_id {ev['run_id']!r} 와 다른 run_id 의 stats 행이 있다: "
            f"{foreign[:3]} — 다른 실행의 CSV 가 섞였다")
    missing = sorted(set(ev["adopted"]) - set(analyzed))
    if missing:
        die(f"event 의 채택 final 에 대응하는 stats 분석행이 없다: uid {missing[:5]}")
    extra = sorted(set(analyzed) - set(ev["adopted"]))
    if extra:
        die(f"event 에 없는 stats 분석행이 있다: uid {extra[:5]} — 다른 세션 CSV 가 "
            "섞였거나 회계가 위조됐다")
    for uid, row in analyzed.items():
        key, outcome, ident = ev["adopted"][uid]
        _check_identity(uid, row, ident, "분석행")
        if (row["block"], row["arm"]) != key:
            die(f"uid {uid} 분석행의 (block, arm)=({row['block']}, {row['arm']}) 이 "
                f"event {key} 와 다르다")
        if row["reason"] != outcome:
            # 성공 ↔ 채택 실패가 바뀌어도 bias 분석은 계속되므로 provenance 표기
            # 문제가 아니다 — 결과 종류까지 event 정본과 exact 일치해야 한다.
            die(f"uid {uid} 분석행의 outcome {row['reason']!r} 이 event 채택 final "
                f"{outcome!r} 과 다르다 — 측정표와 회계 정본이 다른 결과를 주장한다")
    for uid, row in censrows.items():
        if uid not in ev["censored"]:
            die(f"event 에 없는 stats 검열행이 있다: uid {uid} — 재시도 회계가 "
                "event 권위와 어긋난다")
        key, sw, reason, ident = ev["censored"][uid]
        if not sw:
            # event 가 stats_written=false 를 선언한 trial 의 행은 있을 수 없다 —
            # 있다면 다른 출처의 행이거나 event 주장이 거짓이다 (둘 다 거부).
            die(f"uid {uid} 의 event final 은 stats_written=false 인데 stats 검열행이 "
                "있다 — 주장 모순")
        _check_identity(uid, row, ident, "검열행")
        if (row["block"], row["arm"]) != key:
            die(f"uid {uid} 검열행의 (block, arm)=({row['block']}, {row['arm']}) 이 "
                f"event {key} 와 다르다")
        if not _stats_reason_matches(reason, row["reason"]):
            die(f"uid {uid} 검열행의 reason {row['reason']!r} 이 event 검열 final "
                f"{reason!r} 과 결속되지 않는다 (허용 표기: exact 또는 "
                f"{CANONICAL_STATS_REASONS.get(reason, ())})")
    claimed = {uid for uid, (_k, sw, _r, _i) in ev["censored"].items() if sw}
    lost = sorted(claimed - set(censrows))
    if lost:
        die(f"event 가 stats_written=true 를 주장한 검열의 stats 행이 없다: "
            f"uid {lost[:5]} — 측정 증거 유실")


def load_rows(paths: list[str], *, allow_empty: bool = False) -> list[dict]:
    """stats CSV 의 탐색 C 행. `allow_empty` 는 재개 가드 전용(header-only no-op segment)."""
    rows: list[dict] = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in REQUIRED_COLS if c not in (reader.fieldnames or [])]
            if missing:
                die(f"stats 에 필수 열이 없다: {missing}\n       파일: {path}")
            for row in reader:
                cond = str(row.get("condition", "")).strip()
                if cond not in ARMS:
                    continue                       # 다른 프로토콜 행은 읽지 않는다
                reason = str(row.get("reason", "")).strip()
                rows.append({
                    "arm": cond,
                    "block": strict_int(row.get("block_idx"), "block_idx"),
                    "bias": fnum(row.get("d_lat_bias")),
                    "reason": reason,
                    "kind": classify_reason(reason),
                    "trial_uid": strict_int(row.get("trial_uid"), "trial_uid"),
                    "truncated": str(row.get("fwd_truncated", "")).strip(),
                    "run_id": str(row.get("run_id", "")).strip(),
                    "segment_id": str(row.get("segment_id", "")).strip(),
                    "cell_id": strict_int(row.get("cell_id"), "cell_id"),
                    "_source": path,
                })
    if not rows:
        if allow_empty:
            return rows
        die("탐색 C 조건(A1/A2/A3) 행이 하나도 없다")
    validate_rows(rows)
    return rows


def validate_rows(rows: list[dict]) -> None:
    """분석 **전에** 세션 정합성을 확인한다. 어긋나면 산출물을 만들지 않는다.

    불완전 블록은 **누락**을 허용하는 것이지 중복·범위 밖 cell 을 허용하는 것이 아니다
    (Codex `20260901_124401` F3). 예전 판은 block 20..25, 중복 uid, 중복 (block,arm) 을
    정상 분석으로 채택했다.
    """
    # 사전등록 실제 bytes 검증 (F4)
    err = PROTOCOL.verify_prereg(ROOT)
    if err:
        die(err)

    # 분석행은 `fwd_truncated` 가 반드시 채워져 있어야 한다. 검열 시도는 측정 전에
    # 끝났을 수 있으므로 비어 있어도 된다(그 행은 분석에 쓰지 않는다).
    for r in rows:
        if r["kind"] == "analyzed":
            if r["truncated"] not in ("0", "1"):
                die(f"uid={r['trial_uid']} 의 fwd_truncated 가 0/1 이 아니다: "
                    f"{r['truncated']!r} — 09-01 이전 세션 CSV 는 이 프로토콜 입력이 아니다")
            r["truncated"] = (r["truncated"] == "1")
        else:
            r["truncated"] = (r["truncated"] == "1")
    for r in rows:
        if r["trial_uid"] <= 0:
            die(f"trial_uid 는 양의 정수여야 한다: {r['trial_uid']}")

    # block 은 동결 범위 안이어야 한다
    bad_block = sorted({r["block"] for r in rows
                        if not (1 <= r["block"] <= PROTOCOL.n_blocks)})
    if bad_block:
        die(f"동결 범위(1..{PROTOCOL.n_blocks}) 밖 block 이 있다: {bad_block}")

    # trial_uid 유일성
    uids = [r["trial_uid"] for r in rows]
    dup_uid = sorted({u for u in uids if uids.count(u) > 1})
    if dup_uid:
        die(f"trial_uid 가 중복됐다: {dup_uid[:5]} — 여러 CSV 가 같은 세션이 아닐 수 있다")

    # cell 당 **분석행**은 하나여야 한다. 검열 시도는 여러 개일 수 있다 —
    # `discard_current_trial()` 은 스케줄을 소비하지 않으므로 같은 cell 에 뒤이어
    # 성공행이 오는 것이 프로토콜이 허용한 정상 자료다(Codex R4).
    analyzed_cells = [(r["block"], r["arm"]) for r in rows if r["kind"] == "analyzed"]
    dup_cell = sorted({c for c in analyzed_cells if analyzed_cells.count(c) > 1})
    if dup_cell:
        die(f"같은 (block, arm) cell 에 **분석행**이 둘 이상이다: {dup_cell[:5]} — "
            "세션이 겹쳤거나 재시도분이 분석행으로 분류됐다")
    # 재시도 한도 — 한 cell 의 검열 시도가 계약을 넘으면 회계가 어긋난 것이다
    cens = [(r["block"], r["arm"]) for r in rows if r["kind"] == "censored"]
    over = sorted({c for c in cens if cens.count(c) >= PROTOCOL.censor_limit
                   and c in analyzed_cells})
    if over:
        die(f"cell 당 검열 시도가 계약({PROTOCOL.censor_limit})을 넘었는데 분석행도 있다: "
            f"{over[:5]} — 블록이 중단됐어야 한다")

    # 관측된 cell 은 동결 스케줄의 부분집합이어야 한다
    frozen = set(EXPC.cells(PROTOCOL))
    outside = sorted({(r["block"], r["arm"]) for r in rows} - frozen)
    if outside:
        die(f"동결 스케줄에 없는 cell 이 있다: {outside[:5]}")


def design(rows: list[dict]):
    """`bias ~ arm + block` 설계행렬. 절편 + 팔 더미 2 + 블록 더미 (참조수준 제외)."""
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    blocks = sorted({r["block"] for r in rows})
    cols = ["intercept"] + [f"arm:{a}" for a in arms[1:]] + \
           [f"block:{b}" for b in blocks[1:]]
    X = np.zeros((len(rows), len(cols)), dtype=float)
    X[:, 0] = 1.0
    for i, r in enumerate(rows):
        if r["arm"] in arms[1:]:
            X[i, 1 + arms[1:].index(r["arm"])] = 1.0
        if r["block"] in blocks[1:]:
            X[i, 1 + len(arms) - 1 + blocks[1:].index(r["block"])] = 1.0
    y = np.asarray([r["bias"] for r in rows], dtype=float)
    return X, y, cols, arms, blocks


def contrast_vector(weights: dict, cols: list[str], arms: list[str]) -> np.ndarray | None:
    """팔 가중을 설계행렬 좌표로 옮긴다. 참조수준은 절편에 실린다."""
    if any(w != 0 and a not in arms for a, w in weights.items()):
        return None                                # 관측 없는 팔에 가중이 걸렸다
    c = np.zeros(len(cols), dtype=float)
    # 절편은 **모든 팔 평균에 공통으로** 들어가므로 계수는 가중의 총합이다.
    # 참조수준 가중만 넣으면(예전 판) 대조가 절편만큼 밀린다.
    # 두 사전 대조는 합이 0 이라 결과적으로 0 이지만, 일반형으로 둔다.
    c[0] = float(sum(weights.values()))
    # 블록 항은 완전블록에서 대조에 기여하지 않는다 (0 으로 둔다).
    for a in arms[1:]:
        w = weights.get(a, 0.0)
        if w:
            c[cols.index(f"arm:{a}")] = w
    return c


def fit(rows: list[dict]) -> dict:
    """적합 + guard. 실패하면 사유만 담아 돌려준다 (조용히 근사하지 않는다)."""
    X, y, cols, arms, blocks = design(rows)
    out: dict = {"n": len(rows), "arms_present": arms,
                 "blocks_present": [int(b) for b in blocks],
                 "n_per_arm": {a: sum(1 for r in rows if r["arm"] == a) for a in ARMS}}
    if not np.all(np.isfinite(y)):
        out["available"] = False
        out["reason"] = "응답에 비유한 값이 있다"
        return out
    if len(rows) <= X.shape[1]:
        out["available"] = False
        out["reason"] = f"자유도가 없다 (n={len(rows)}, 모수={X.shape[1]})"
        return out
    rank = int(np.linalg.matrix_rank(X))
    out["rank"], out["n_params"] = rank, X.shape[1]
    if rank < X.shape[1]:
        out["available"] = False
        out["reason"] = f"design matrix rank deficient: {rank} < {X.shape[1]}"
        return out
    missing_arm = [a for a in ARMS if out["n_per_arm"][a] == 0]
    if missing_arm:
        out["available"] = False
        out["reason"] = f"관측이 없는 팔이 있다: {missing_arm}"
        return out

    beta, _res, _rk, _sv = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(rows) - X.shape[1]
    s2 = float(resid @ resid / dof)
    xtx_inv = np.linalg.inv(X.T @ X)
    out.update({"available": True, "dof": dof,
                "resid_sd_cm": math.sqrt(s2) * 100.0,
                "arm_mean_bias_cm": {
                    a: float(np.mean([r["bias"] for r in rows if r["arm"] == a])) * 100.0
                    for a in ARMS}})
    out["_beta"], out["_xtx_inv"], out["_s2"], out["_cols"], out["_arms"] = \
        beta, xtx_inv, s2, cols, arms
    return out


def estimate_contrast(fitted: dict, weights: dict) -> dict:
    if not fitted.get("available"):
        return {"available": False, "reason": fitted.get("reason", "적합 불가")}
    c = contrast_vector(weights, fitted["_cols"], fitted["_arms"])
    if c is None:
        return {"available": False, "reason": "가중이 걸린 팔에 관측이 없다"}
    var = float(c @ fitted["_xtx_inv"] @ c) * fitted["_s2"]
    if not math.isfinite(var) or var <= 0:
        return {"available": False, "reason": f"대조 분산이 유효하지 않다: {var!r}"}
    est = float(c @ fitted["_beta"])
    se = math.sqrt(var)
    from scipy import stats                                   # noqa: PLC0415
    tcrit = float(stats.t.ppf(0.975, fitted["dof"]))
    tstat = est / se
    return {"available": True,
            "estimate_cm": est * 100.0, "se_cm": se * 100.0,
            "ci95_cm": [(est - tcrit * se) * 100.0, (est + tcrit * se) * 100.0],
            "t": tstat, "dof": fitted["dof"],
            "p_two_sided": float(2 * stats.t.sf(abs(tstat), fitted["dof"]))}


def complete_blocks(rows: list[dict]) -> list[int]:
    per: dict[int, set] = {}
    for r in rows:
        per.setdefault(r["block"], set()).add(r["arm"])
    return sorted(b for b, arms in per.items() if arms == set(ARMS))


def analyze(rows: list[dict], label: str) -> dict:
    fitted = fit(rows)
    cb = complete_blocks(rows)
    block = {"complete_blocks": cb, "n_complete_blocks": len(cb),
             "min_required": MIN_COMPLETE_BLOCKS}
    result = {"label": label, "fit": {k: v for k, v in fitted.items()
                                      if not k.startswith("_")},
              "blocks": block, "contrasts": {}}
    for name, spec in CONTRASTS.items():
        if spec.get("gated_by_complete_blocks") and len(cb) < MIN_COMPLETE_BLOCKS:
            result["contrasts"][name] = {
                "available": False,
                "reason": (f"완전 블록 {len(cb)} < {MIN_COMPLETE_BLOCKS} — 사전등록 §6 에 따라 "
                           "주 대조를 보고하지 않고 사용자 판정에 올린다"),
                "label": spec["label"], "expected_cm": spec["expected_cm"]}
            continue
        est = estimate_contrast(fitted, spec["weights"])
        est["label"] = spec["label"]
        est["expected_cm"] = spec["expected_cm"]
        est["weights"] = spec["weights"]
        if spec.get("underpowered"):
            est["underpowered"] = True
            est.pop("p_two_sided", None)          # 판정하지 않기로 한 대조다
            est["note"] = ("사전등록이 유의성 판정을 하지 않기로 한 대조다 "
                           "(80% 에 382 block 필요). 점추정·CI 만 읽을 것")
        elif est.get("available"):
            # 주 대조만 사전 지정 판정을 한다 (v3 §6: 양측 alpha .05)
            lo, hi = est["ci95_cm"]
            est["alpha"] = 0.05
            est["decision"] = ("reject_null" if est["p_two_sided"] < 0.05
                               else "fail_to_reject")
            est["ci_excludes_zero"] = bool(lo > 0 or hi < 0)
        result["contrasts"][name] = est
    return result


# ── A0 v1 (사전등록 v2 §4): 블록 쌍차 paired-t primary + 민감도 ────────────────────
A0_MIN_PAIRS = 6
A0_CONTRASTS = {
    "primary": {"arm": "A3", "label": "|bias_A0| − |bias_A3| — 고정 B 가 무보정을 개선하는가",
                "expected_cm": 5.821, "decision": True},
    "explore_A1": {"arm": "A1", "label": "|bias_A0| − |bias_A1| — 탐색(판정 없음)",
                   "expected_cm": 1.337, "decision": False},
    "explore_A2": {"arm": "A2", "label": "|bias_A0| − |bias_A2| — 탐색(판정 없음)",
                   "expected_cm": 0.425, "decision": False},
}


def block_pairs(rows: list[dict], arm: str, *, signed: bool = False) -> dict[int, float]:
    """블록별 쌍차 D_b (cm). 기본은 |bias|, `signed` 는 방향 확인용 부호 bias."""
    by: dict[tuple, float] = {}
    for r in rows:
        if r["arm"] in ("A0", arm) and math.isfinite(r["bias"]):
            by[(r["block"], r["arm"])] = r["bias"] * 100.0
    out = {}
    for b in sorted({k[0] for k in by}):
        if (b, "A0") in by and (b, arm) in by:
            a0, ak = by[(b, "A0")], by[(b, arm)]
            out[b] = (a0 - ak) if signed else (abs(a0) - abs(ak))
    return out


def paired_t(diffs: dict[int, float], *, decision: bool) -> dict:
    from scipy import stats                                   # noqa: PLC0415
    n = len(diffs)
    out = {"n_pairs": n, "pairs_blocks": sorted(diffs)}
    if n < A0_MIN_PAIRS:
        out.update({"available": False,
                    "reason": f"완전 쌍 {n} < {A0_MIN_PAIRS} — 사전등록 §4 에 따라 보고하지 않는다"})
        return out
    d = np.asarray([diffs[b] for b in sorted(diffs)], dtype=float)
    mean = float(d.mean()); sd = float(d.std(ddof=1)); se = sd / math.sqrt(n); dof = n - 1
    if not (se > 0 and math.isfinite(se)):
        out.update({"available": False, "reason": "쌍차 표준오차가 유효하지 않다"})
        return out
    tstat = mean / se
    tcrit = float(stats.t.ppf(0.975, dof))
    out.update({"available": True, "estimate_cm": mean, "sd_cm": sd, "se_cm": se,
                "ci95_cm": [mean - tcrit * se, mean + tcrit * se], "t": tstat, "dof": dof})
    if decision:
        out["p_two_sided"] = float(2 * stats.t.sf(abs(tstat), dof))
        out["alpha"] = 0.05
        out["decision"] = "reject_null" if out["p_two_sided"] < 0.05 else "fail_to_reject"
        out["ci_excludes_zero"] = bool(out["ci95_cm"][0] > 0 or out["ci95_cm"][1] < 0)
    else:
        out["underpowered"] = True
        out["note"] = "사전등록이 판정하지 않기로 한 탐색 대조 — 점추정·CI 만 읽을 것"
    return out


def sign_flip_exact_p(diffs: dict[int, float]) -> dict:
    """블록 내 A0/A3 라벨 교환 정확 순열검정 (2^n 부호 조합, 양측)."""
    d = np.asarray([diffs[b] for b in sorted(diffs)], dtype=float)
    n = len(d)
    if n == 0 or n > 20:
        return {"available": False, "reason": f"n={n} (0 또는 20 초과)"}
    obs = abs(d.mean())
    count = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
        if abs((d * signs).mean()) >= obs - 1e-12:
            count += 1
    return {"available": True, "n_pairs": n, "p_two_sided_exact": count / (1 << n),
            "n_permutations": 1 << n}


def analyze_a0(rows: list[dict], label: str) -> dict:
    """A0 v1 한 판: primary(A3)·탐색(A1/A2) paired-t + |bias| 4팔 모형 대조 + sign-flip."""
    abs_rows = [dict(r, bias=abs(r["bias"])) for r in rows]
    fitted = fit(abs_rows)
    result = {"label": label, "n_rows": len(rows), "contrasts": {},
              "four_arm_abs_model": {k: v for k, v in fitted.items() if not k.startswith("_")}}
    for name, spec in A0_CONTRASTS.items():
        diffs = block_pairs(rows, spec["arm"])
        est = paired_t(diffs, decision=spec["decision"])
        est.update({"label": spec["label"], "expected_cm": spec["expected_cm"],
                    "estimand": f"E[|bias_A0| - |bias_{spec['arm']}|] (cm)"})
        result["contrasts"][name] = est
    # 민감도(주 대조 전용): 4팔 |bias| 모형의 A0−A3, sign-flip 정확 순열, 부호 bias 방향
    m = estimate_contrast(fitted, {"A0": 1.0, "A3": -1.0})
    result["sens_four_arm_abs_A0_minus_A3"] = m
    result["sens_sign_flip_primary"] = sign_flip_exact_p(block_pairs(rows, "A3"))
    signed = paired_t(block_pairs(rows, "A3", signed=True), decision=False)
    signed.pop("underpowered", None)
    signed["note"] = "부호 있는 bias 의 A0−A3 쌍차 — **방향 확인용**, 개선으로 해석하지 않는다"
    result["sens_signed_direction_only"] = signed
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", required=True, action="append")
    ap.add_argument("--events", required=True,
                    help="expc_events.jsonl — 회계 권위 (필수)")
    ap.add_argument("--manifest-sha256", required=True,
                    help="계약 manifest pin (64자 소문자 hex)")
    ap.add_argument("--manifest",
                    help="계약 manifest 파일 — 주면 sha 를 재계산해 --manifest-sha256·"
                         "event header 와 삼중 일치를 요구하고 동결 상수·ckpt 를 재검한다")
    ap.add_argument("--protocol", choices=list(EXPC.protocol_ids()),
                    help="protocol_id. --manifest 가 있으면 manifest 의 protocol_id 와 같아야 하고, "
                         "없으면 필수다 (모호성 거부)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    for path in args.stats + [args.events] + ([args.manifest] if args.manifest else []):
        if not os.path.isfile(path):
            die(f"입력 파일이 없다: {path}")
    if not args.manifest and not args.protocol:
        die("--manifest 또는 --protocol 이 필요하다 — 프로토콜을 추정하지 않는다")
    if args.manifest:
        # 런처·노드가 쓴 pin 과 같은 코드 경로로 재계산한다 (두 구현 금지)
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "expc_manifest", os.path.join(ROOT, "tools", "expc_manifest.py"))
        mm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mm)
        manifest_obj, manifest_sha = mm.load_manifest(args.manifest)
        if manifest_sha != args.manifest_sha256:
            die(f"manifest 파일의 정규 sha {manifest_sha} 가 --manifest-sha256 "
                f"{args.manifest_sha256} 와 다르다")
        errs = mm.verify_manifest(manifest_obj, project=ROOT)
        if errs:
            die("manifest 검증 실패: " + " | ".join(errs))
        mproto = mm.protocol_of(manifest_obj)
        if args.protocol and args.protocol != mproto.protocol_id:
            die(f"--protocol {args.protocol} 이 manifest 의 protocol_id {mproto.protocol_id} 와 다르다")
        set_protocol(mproto)
    else:
        set_protocol(EXPC.get_protocol(args.protocol))
    rows = load_rows(args.stats)
    ev = load_events(args.events, args.manifest_sha256)
    bind_events(rows, ev)

    analyzed = [r for r in rows if r["kind"] == "analyzed"]
    censored = [r for r in rows if r["kind"] == "censored"]
    finite = [r for r in analyzed if math.isfinite(r["bias"])]
    dropped = len(analyzed) - len(finite)
    cb = complete_blocks(finite)
    if PROTOCOL.protocol_id == "expc_a0_v1":
        variants = {
            "primary_all_rows": analyze_a0(finite, "주 분석 — paired-block |bias|, truncated 포함"),
            "sens_exclude_truncated": analyze_a0(
                [r for r in finite if not r["truncated"]], "민감도 — truncated 제외"),
            "sens_complete_blocks_only": analyze_a0(
                [r for r in finite if r["block"] in cb], "민감도 — 완전 블록(4팔)만"),
        }
    else:
        variants = {
            # 주 분석: 절단행 포함, 전체 블록
            "primary_all_rows": analyze(finite, "주 분석 — truncated 포함, 전체 블록"),
            # 민감도 1: 절단행 제외
            "sens_exclude_truncated": analyze(
                [r for r in finite if not r["truncated"]],
                "민감도 — truncated 제외"),
            # 민감도 2: 완전 블록만
            "sens_complete_blocks_only": analyze(
                [r for r in finite if r["block"] in cb],
                "민감도 — 완전 블록만"),
        }

    report = {
        "tool": TOOL_VERSION,
        "tool_source_sha256": sha256(os.path.abspath(__file__)),
        "prereg": PREREG, "prereg_sha256": PREREG_SHA256,
        "inputs": [{"path": os.path.abspath(p), "sha256": sha256(p)}
                   for p in args.stats],
        "events": {"path": os.path.abspath(args.events),
                   "sha256": sha256(args.events),
                   "manifest_sha256": args.manifest_sha256,
                   "n_records": ev["n_records"],
                   "final_pos": ev["state"]["pos"],
                   "n_adopted_finals": len(ev["adopted"]),
                   "n_censored_finals": len(ev["censored"])},
        "rows_total": len(rows),
        "rows_analyzed": len(analyzed), "rows_censored_attempts": len(censored),
        "rows_with_finite_bias": len(finite),
        "rows_dropped_non_finite": dropped,
        "retries_per_cell": {f"{b}:{a}": sum(
            1 for r in censored if (r["block"], r["arm"]) == (b, a))
            for (b, a) in sorted({(r["block"], r["arm"]) for r in censored})},
        "truncated_rows": sum(1 for r in finite if r["truncated"]),
        "protocol_id": PROTOCOL.protocol_id,
        "model": ("paired-block t on D_b=|bias_A0|-|bias_Ak| (+ |bias| ~ arm + block 민감도)"
                  if PROTOCOL.protocol_id == "expc_a0_v1"
                  else "bias ~ arm + block (완전블록 고정효과)"),
        "variants": variants,
        "constraints": (
            [
                "확증 대조는 A0 vs A3 하나다 — E[|bias_A0|-|bias_A3|] 의 블록 쌍차 paired-t",
                "A0 vs A1 / A0 vs A2 는 탐색 대조다 — 점추정·CI 만 읽고 판정하지 않는다 (판정 필드 없음)",
                "|bias| 는 folded outcome 이라 계획 검정력은 시나리오 값이다 — sign-flip 정확 순열을 함께 본다",
                "부호 있는 bias 분석은 방향 확인용이며 개선으로 해석하지 않는다",
                "주장 범위는 이 세션·이 장소·이 팔 조합까지다",
            ] if PROTOCOL.protocol_id == "expc_a0_v1" else [
                "대조는 사전 지정된 둘뿐이다. 사후 대조는 탐색적 관찰로만 보고한다",
                "부 대조는 검출력이 없다 — 점추정·CI 만 읽는다",
                "주 대조가 유의해도 주장 범위는 이 세션·이 장소·이 팔 하나까지다",
            ]),
    }

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)

    print(f"행 {len(rows)} (유한 bias {len(finite)}, 절단 {report['truncated_rows']})")
    for key, v in variants.items():
        print(f"\n[{key}] {v['label']}")
        if "fit" in v:
            fitv = v["fit"]
            if not fitv.get("available"):
                print(f"  적합 불가 — {fitv.get('reason')}")
                continue
            print(f"  n={fitv['n']}  dof={fitv['dof']}  resid_sd={fitv['resid_sd_cm']:.3f} cm  "
                  f"완전블록={v['blocks']['n_complete_blocks']}")
        else:
            sf = v.get("sens_sign_flip_primary", {})
            print(f"  rows={v['n_rows']}  sign-flip p(정확)="
                  f"{sf.get('p_two_sided_exact', float('nan')):.4f}")
        for name, c in v["contrasts"].items():
            if not c.get("available"):
                print(f"  {name:10s} 보고 안 함 — {c['reason']}")
                continue
            flag = " (검출력 없음)" if c.get("underpowered") else ""
            flag += f"  n_pairs={c['n_pairs']}" if "n_pairs" in c else ""
            print(f"  {name:12s} {c['estimate_cm']:+7.3f} cm  "
                  f"95% CI [{c['ci95_cm'][0]:+.3f}, {c['ci95_cm'][1]:+.3f}]  "
                  f"t={c['t']:+.2f}  (예상 {c['expected_cm']:+.2f}){flag}")
    print(f"→ {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
