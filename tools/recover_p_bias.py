#!/usr/bin/env python3
"""P 결측 `signed d_lat_bias` 를 원 trial 의 raw marker frame 에서 복구한다 (sidecar 전용).

정본 결정: `.agents/decisions/20260831_161800_user_authorized_b_recovery_3arms_and_c_seed11.md`
근거 회신: `.agents/to_codex/20260831_155800_...`, `.agents/to_claude/20260831_160605_...`

배경 — live `d_lateral_limit` abort 는 `_abort_forward_with_penalty()` 가
`get_forward_phase_metrics()` 를 호출하지 않아 stats 지표가 전부 NaN 이다. 그러나
`stop_collecting()` 은 수집 버퍼를 비우지 않고 frame CSV 도 남는다. 즉 **결측은 데이터 부재가
아니라 metric extraction lifecycle 공백**이다. 이 도구는 같은 정의로 값을 다시 계산한다.

    bias = mean(d_lateral_raw),  phase=forward ∧ marker_detected=1 ∧ used_in_average=1

이 필터가 런타임 표본과 같다는 근거: `stop_collecting()` 은 3σ MAD outlier rejection 을
적용하지만 `get_forward_phase_metrics()`(=stats 를 만든 경로)는 적용하지 않는다. 따라서
`used_in_average` 플래그(버퍼 삽입 여부)가 곧 metric 표본이며, 정상행 재현이 이를 증명한다.

**계약**
  - 입력은 **검토·고정된 manifest 에서만** 나온다. 세션 디렉터리 열거는 pin 이 아니다 —
    파일을 더 넣으면 그것이 곧 "세션 자기 파일" 이 되기 때문이다.
  - 원본 무수정. `--out`·manifest 산출 경로가 실험 트리 안이면 거부한다.
  - 정상행 **전부** 에 대해 `round(recon,4) == stats` 를 bias·rms 동시에 요구한다(fail-closed).
    이게 깨지면 추출 규칙이 바뀐 것이므로 복구값도 신뢰할 수 없다.
  - 설명변수는 **원장 commanded** 다. stats 의 offset/mass 는 3-way 결속 검사에만 쓴다.
  - 복구 대상은 `RECOVERABLE_REASONS` + 원장 retained + 프레임 종단 서명을 모두 만족해야 한다.
    복구행은 `truncated=true` 와 span/초과 회계를 함께 남긴다.
  - S/H response 는 읽지 않는다. S/H stats 는 `trial_uid` 순서 검사에만 쓴다.
  - 민감도 3종(CC / REC-all / REC-under)을 **항상 함께** 낸다. 하나만 인용하는 것을 막는다.
  - sidecar 는 도구 소스 hash·분석 의존 모듈 hash·런타임 버전을 함께 기록한다.

사용 (2단계 — 생성/검토/고정 → 복구):
  # 1) manifest 생성. 내용과 sha256 을 출력한다. 복구는 하지 않는다.
  python tools/recover_p_bias.py --session-root <세션 디렉터리> \
      --write-manifest results/payload_rl/analysis/<세션>_p_bias_recovery/input_manifest.json

  # 2) 내용을 검토하고 sha256 을 `PINNED_INPUT_MANIFESTS` 에 등록한 뒤 복구
  python tools/recover_p_bias.py --session-root <세션 디렉터리> \
      --manifest results/payload_rl/analysis/<세션>_p_bias_recovery/input_manifest.json \
      --out results/payload_rl/analysis/<세션>_p_bias_recovery/p_bias_recovered.json

  # 내장 pin 이 없는 세션은 hash 를 명시해야 한다 (내장 pin 은 CLI 로 덮을 수 없다)
  ... --expect-manifest-sha256 <manifest sha256>
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl.offline_selection import (  # noqa: E402
    B_MASS_REF, R120_N, assert_r120_buffer, b_minimizer, fit_b_response,
    time_ordered_split,
)

# material 변경마다 올린다. 같은 표기로 서로 다른 구현이 같은 형식의 산출물을 만들면
# "도구 버전 기록" 조건이 실질적으로 무의미하다 (Codex `20260831_170643` F6).
#   1.0.0 최초판
#   1.1.0 F1~F3 (센서 출처 / 3-way 결속 / 결측 사유·종단 서명) + unsafe-out 제거 + 원자적 publish
#   1.2.0 F4 (원장 final UID 전역 유일성) + F5 (frame identity·연속성)
#   2.0.0 F5 정본 pin — 세션 glob 대신 **검토·고정된 입력 manifest** (CLI 호환 파괴),
#         F6 도구 소스 hash 를 sidecar 에 기록
TOOL_VERSION = "recover_p_bias/2.0.0"
MANIFEST_SCHEMA = "payload_rl/p_bias_recovery_inputs/1"
# 도구 파일 hash 만으로는 부족하다 — 회귀·최소점 계산은 아래 모듈에서 import 한다.
# 이 파일이 바뀌면 `recover_p_bias.py` hash 가 같아도 결과·계약이 바뀔 수 있다
# (Codex `20260831_210720` C2).
ANALYSIS_DEPENDENCIES = ("payload_rl/payload_rl/offline_selection.py",)
# 검토를 마친 정본 세션의 입력 manifest hash. CLI 로 덮을 수 없다
# (`fit_b_offset.py` 의 `PREREG_SHA256` 과 같은 규율).
PINNED_INPUT_MANIFESTS = {
    # 2026-08-31 검토: 7개 파일(원장·buffer·meta·stats 2·frames 2)의 sha256 을 실 세션과
    # 대조했고 buffer 는 계약 문서의 `8869eca6...ad88` 과 일치한다.
    "sitea_4.0m_r120_20260828_v4":
        "ee9c861cf4dd2250d76db575fdb4a17271091031386f9cc4b43ca3912def1a8e",
    # 새 세션은 등록 전까지 --expect-manifest-sha256 로 명시해야 한다.
}
SOURCE_TAG = "marker_frames_raw"
# stats 는 `%.4f`, frame CSV 는 `%.6f` 로 쓴다 → 재현 허용오차는 4자리 반올림 폭이다.
STATS_DECIMALS = 4
ROUND_BOUND = 0.5 * 10 ** (-STATS_DECIMALS)
# 복구값이 물리적으로 말이 되는 최소 프레임 수. 런타임 `ss_min_frames_forward` 와 별개로,
# 표본이 이보다 적으면 평균을 만들지 않고 거부한다(조용한 0 금지).
MIN_FRAMES = 3
# stats 는 offset 을 `%.4f`, mass 를 `%.1f` 로 쓴다 → 반올림 폭을 결속 허용오차로 둔다
# (`tools/fit_b_offset.py` 와 같은 값).
OFFSET_TOL = 2e-4
MASS_TOL = 0.06
# 복구를 허용하는 결측 사유. 여기 없는 사유의 결측은 **거부**한다 — 결측이면 무조건
# `truncated=True` 를 붙이면 provenance 를 조작할 수 있다 (Codex `20260831_163652` F3).
RECOVERABLE_REASONS = ("d_lateral_limit",)
REQUIRED_STATS_COLS = ("trial_uid", "reason", "offset_x", "offset_y", "mass",
                       "d_lat_bias", "d_lat_rms")
REQUIRED_FRAME_COLS = ("episode_id", "phase", "step_idx", "frame_idx_in_phase",
                       "marker_detected", "used_in_average",
                       "d_lateral_raw", "distance_to_marker")


def die(msg: str) -> None:
    sys.exit(f"ERROR: {msg}")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fnum(value) -> float:
    if value is None:
        return math.nan
    text = str(value).strip()
    if text == "" or text.lower() in ("nan", "none"):
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


# ──────────────────────────────────────────────────────────────────────────────
# 입력 적재 — 원장이 권위다
# ──────────────────────────────────────────────────────────────────────────────
def load_ledger(path: str) -> tuple[list[dict], list[dict]]:
    final: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception as exc:
                die(f"원장 JSONL 손상: {path}:{lineno}: {exc}")
            if row.get("phase", "final") != "final":
                continue
            idx = int(row.get("draw_index", -1))
            if idx < 0:
                die(f"원장 draw_index 가 음수다: line {lineno}")
            if idx in final:
                die(f"원장 final draw 가 중복됐다: {idx}")
            final[idx] = row
    if not final:
        die("원장에 final 행이 없다")
    idx = sorted(final)
    if idx != list(range(len(idx))):
        die(f"원장 final draw 가 0..N-1 연속이 아니다: first={idx[:4]} last={idx[-4:]}")
    # F4 (Codex `20260831_165147`) — **outcome 과 무관하게** final 전역에서 trial_uid 가
    # 유일해야 한다. retained 안에서만 검사하면 검열↔보존 충돌(예: censored draw 의 uid 를
    # 뒤 retained uid 와 같게 만든 원장)이 통과하고, uid→행 dict 에서 뒤 행이 앞 행을 덮어
    # 1:1 결속이 조용히 모호해진다. `fit_b_offset.py:149-161` 과 같은 규칙이다.
    all_uids: list[int] = []
    for i in idx:
        uid = final[i].get("trial_uid")
        if uid is None:
            die(f"원장 final draw {i} 에 trial_uid 가 없다")
        all_uids.append(int(uid))
    dup = sorted({u for u in all_uids if all_uids.count(u) > 1})
    if dup:
        die(f"원장 final trial_uid 가 중복됐다(검열·보존 통합): {dup[:5]} — "
            "uid 1:1 결속이 모호한 원장은 받지 않는다")
    retained = [final[i] for i in idx if final[i].get("outcome") == "retained"]
    if len(retained) != R120_N:
        die(f"원장 retained={len(retained)} != {R120_N} — R120 계약 세션이 아니다")
    return retained, [final[i] for i in idx]


def load_stats(paths: list[str]) -> list[dict]:
    """stats 행을 파일 순서대로 모은다. 검열 행이 섞여 있을 수 있다.

    v4 는 검열 draw 에 stats 행을 만들지 않았지만 다른 검열 사유(예: `user_discard`)는
    행을 남긴다. `fit_b_offset.py` 와 같이 **uid 로 결속**하고 검열 행은 통과시킨다.
    """
    rows: list[dict] = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in REQUIRED_STATS_COLS
                       if c not in (reader.fieldnames or [])]
            if missing:
                die(f"stats 에 필수 열이 없다: {missing}\n       파일: {path}")
            rows.extend(reader)
    if len(rows) < R120_N:
        die(f"stats 행 수 {len(rows)} < {R120_N} — retained 120행을 담을 수 없다")
    return rows


def load_frames(paths: list[str], p_uids: set[int]) -> dict[int, list[dict]]:
    """P uid 의 forward 수집 프레임만 모은다.

    `marker_frames.episode_id` 는 stats 의 `episode` 열이 아니라 **`trial_uid`** 다
    (`stationary_fsm.py` 의 `reset_for_new_episode(episode_id=self.node._trial_uid)`).
    전원차단으로 run 이 나뉘면 두 번호가 어긋나므로 uid 로만 조인한다.
    """
    forward: dict[int, list[dict]] = {}
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            missing = [c for c in REQUIRED_FRAME_COLS
                       if c not in (reader.fieldnames or [])]
            if missing:
                die(f"marker frame CSV 에 필수 열이 없다: {missing}\n       파일: {path}")
            for row in reader:
                try:
                    uid = int(row["episode_id"])
                except (TypeError, ValueError):
                    continue
                if uid not in p_uids:
                    continue                      # S/H 프레임은 읽지 않는다
                if row["phase"] != "forward":
                    continue
                row = dict(row, _src=path)
                forward.setdefault(uid, []).append(row)

    # F5 (Codex `20260831_165147`) — 여러 파일을 그냥 append 하면 recovered-only 행 하나를
    # 담은 추가 CSV 가 복구값을 바꾸고도 통과한다(정상 67행 재현은 그것을 못 본다).
    # forward 안에서 `frame_idx_in_phase` 는 **유일하고 0..n-1 로 연속**이어야 한다
    # (`start_collecting` 이 0 으로 리셋하고 프레임마다 1 증가한다. 미검출 프레임도
    # `note_missed_detection` 이 같은 카운터로 남기므로 used 필터 **전에** 검사한다).
    # init/between 은 한 trial 에 여러 블록이 생겨 같은 인덱스가 반복되므로 검사 대상이 아니다.
    for uid, rows in forward.items():
        try:
            idxs = [int(r["frame_idx_in_phase"]) for r in rows]
        except (TypeError, ValueError):
            die(f"uid={uid} 의 frame_idx_in_phase 를 읽을 수 없다")
        dup = sorted({i for i in idxs if idxs.count(i) > 1})
        if dup:
            srcs = sorted({r["_src"] for r in rows
                           if int(r["frame_idx_in_phase"]) in dup})
            die(f"uid={uid} forward frame_idx_in_phase 가 중복됐다: {dup[:5]} "
                f"(파일 {[os.path.basename(s) for s in srcs]}) — "
                "같은 프레임이 두 번 들어오면 평균이 조용히 바뀐다")
        if sorted(idxs) != list(range(len(idxs))):
            die(f"uid={uid} forward frame_idx_in_phase 가 0..n-1 연속이 아니다 "
                f"(n={len(idxs)}, min={min(idxs)}, max={max(idxs)}) — "
                "프레임이 빠졌거나 밖에서 추가됐다")

    out: dict[int, list[dict]] = {}
    for uid, rows in forward.items():
        kept = [r for r in sorted(rows, key=lambda r: int(r["frame_idx_in_phase"]))
                if str(r["marker_detected"]).strip() == "1"
                and str(r["used_in_average"]).strip() == "1"]
        if kept:
            out[uid] = kept
    return out


def out_path_is_safe(out: str, ledger: str, inputs: list[str]) -> bool:
    """산출물이 실험 원본 트리 안에 떨어지는 것을 막는다.

    세션 루트는 **원장이 있는 디렉터리**다(`censor_ledger.jsonl` 은 세션 루트에 있다).
    상위로 더 올라가며 금지하면 임시 디렉터리 전체를 막아 버려 규칙이 무의미해진다 —
    금지 범위는 세션 루트 트리와 각 입력 파일의 자기 디렉터리로 한정한다.
    """
    out_dir = os.path.realpath(os.path.dirname(os.path.abspath(out)) or ".")
    banned = {os.path.realpath(os.path.dirname(os.path.abspath(ledger)))}
    banned.update(os.path.realpath(os.path.dirname(os.path.abspath(src)))
                  for src in inputs)
    for root in banned:
        if out_dir == root or out_dir.startswith(root + os.sep):
            return False
    return True


# ──────────────────────────────────────────────────────────────────────────────
# 재구성
# ──────────────────────────────────────────────────────────────────────────────
def reconstruct(frames: list[dict], limit: float) -> dict:
    d = np.array([fnum(r["d_lateral_raw"]) for r in frames], dtype=np.float64)
    dist = np.array([fnum(r["distance_to_marker"]) for r in frames], dtype=np.float64)
    ok = np.isfinite(d)
    d, dist = d[ok], dist[ok]
    n = int(d.size)
    if n == 0:
        return {"n_frames": 0}
    over = np.abs(d) > limit
    run = best = 0
    for flag in over:
        run = run + 1 if flag else 0
        best = max(best, run)
    finite_dist = dist[np.isfinite(dist)]
    return {
        "n_frames": n,
        "bias": float(np.mean(d)),
        "rms": float(np.sqrt(np.mean(d ** 2))),
        "max_abs": float(np.max(np.abs(d))),
        "sd": float(np.std(d, ddof=1)) if n > 1 else None,
        "bias_under_limit": float(np.mean(d[~over])) if (~over).any() else None,
        "n_frames_under_limit": int((~over).sum()),
        "frames_over_limit": int(over.sum()),
        "max_consecutive_over_limit": int(best),
        "span_proxy_m": (float(finite_dist.max() - finite_dist.min())
                         if finite_dist.size else None),
        "d_lateral_min": float(np.min(d)),
        "d_lateral_max": float(np.max(d)),
        "d_lateral_last": float(d[-1]),
    }


def sensitivity(rows: list[dict]) -> dict:
    """CC / REC-all / REC-under 세 판의 y* 를 production 함수로 함께 낸다."""
    origin = (R120_N - 1) / 2.0
    scale = float(np.std(np.arange(R120_N)))
    for row in rows:
        row["_ct"] = (float(row["p_index"]) - origin) / scale

    def run(subset: list[dict], key: str) -> dict:
        fit = fit_b_response([r["offset_y"] for r in subset],
                             [r["offset_x"] for r in subset],
                             [r["mass"] for r in subset],
                             [r["_ct"] for r in subset],
                             [r[key] for r in subset])
        if not fit.available:
            return {"n": len(subset), "available": False, "reason": fit.reason}
        a, b, c = fit.quadratic_at_ref()
        best = b_minimizer(a, b, c)
        design = np.column_stack([
            np.ones(len(subset)), [r["offset_y"] for r in subset],
            [r["offset_y"] ** 2 for r in subset], [r["offset_x"] for r in subset],
            np.asarray([r["mass"] for r in subset]) - B_MASS_REF,
            [r["_ct"] for r in subset]])
        resid = np.asarray([r[key] for r in subset]) - design @ fit.coef
        dof = len(subset) - design.shape[1]
        return {
            "n": len(subset), "available": True, "rank": int(fit.rank),
            "coef": [float(v) for v in fit.coef],
            "quadratic_at_ref": {"a": a, "b": b, "c": c},
            "y_star_m": float(best["y"]), "kind": best["kind"],
            "abs_q_at_y_star": float(best["abs_q"]),
            "resid_sd_m": float(np.sqrt(resid @ resid / dof)) if dof > 0 else None,
        }

    complete = [r for r in rows if r["stats_bias_finite"]]
    all_rows = [dict(r, _y=r["bias_all"]) for r in rows]
    under_rows = [dict(r, _y=r["bias_under"]) for r in rows]
    for r in complete:
        r["_y_cc"] = r["stats_bias"]
    out = {
        "complete_case": run(complete, "_y_cc"),
        "recovered_all_frames": run(all_rows, "_y"),
        "recovered_under_limit": run(under_rows, "_y"),
    }
    ys = {k: v.get("y_star_m") for k, v in out.items() if v.get("available")}
    if len(ys) == 3:
        out["spread_mm"] = {
            "all_minus_complete": (ys["recovered_all_frames"]
                                   - ys["complete_case"]) * 1000.0,
            "under_minus_complete": (ys["recovered_under_limit"]
                                     - ys["complete_case"]) * 1000.0,
            # 08-31 Codex 정정: 이 직접 차이를 반드시 함께 낸다 (기준 혼용 방지)
            "all_minus_under": (ys["recovered_all_frames"]
                                - ys["recovered_under_limit"]) * 1000.0,
        }
    out["note"] = ("세 판을 함께 보고한다. 주 분석은 recovered_all_frames "
                   "(tail 제외는 안전 실패를 관측에서 지우는 낙관 방향).")
    return out


# ──────────────────────────────────────────────────────────────────────────────
MANIFEST_KEYS = ("ledger", "buffer", "meta")
MANIFEST_LIST_KEYS = ("stats", "frames")


def build_manifest(session_root: str) -> dict:
    """세션 자기 파일을 열거해 입력 manifest 를 만든다 (**의도적 1회 작업**).

    이 함수의 출력은 그대로 신뢰되지 않는다 — 사람이 내용을 검토하고 manifest 의 sha256 을
    `PINNED_INPUT_MANIFESTS` 또는 결정 기록에 고정한 뒤에야 복구에 쓸 수 있다.
    """
    def rel(path: str) -> str:
        return os.path.relpath(os.path.realpath(path), session_root)

    def entry(path: str) -> dict:
        return {"relpath": rel(path), "sha256": sha256(path),
                "bytes": os.path.getsize(path)}

    singles = {
        "ledger": os.path.join(session_root, "censor_ledger.jsonl"),
        "buffer": os.path.join(session_root, "buffer", "replay_buffer.npz"),
        "meta": os.path.join(session_root, "checkpoints", "meta.json"),
    }
    for name, path in singles.items():
        if not os.path.isfile(path):
            die(f"manifest 생성 실패 — {name} 가 없다: {path}")
    lists = {
        "stats": sorted(glob.glob(os.path.join(
            session_root, "*", "stats", "training_stats_*.csv"))),
        "frames": sorted(glob.glob(os.path.join(
            session_root, "*", "log", "marker_frames_*.csv"))),
    }
    for name, paths in lists.items():
        if not paths:
            die(f"manifest 생성 실패 — {name} 파일을 찾지 못했다")
    return {
        "schema": MANIFEST_SCHEMA,
        "session_id": os.path.basename(session_root.rstrip(os.sep)),
        "note": ("복구 도구의 정본 입력 목록. 상대경로는 session root 기준이고 hash 는 "
                 "절대 경로와 무관하게 검증된다. 이 파일의 sha256 을 도구 또는 결정 "
                 "기록에 고정한 뒤에만 정본 산출물을 만들 수 있다."),
        **{k: entry(v) for k, v in singles.items()},
        **{k: [entry(x) for x in v] for k, v in lists.items()},
    }


def resolve_manifest(session_root: str, manifest_path: str,
                     expect_sha: str | None) -> tuple[dict, str, dict]:
    """manifest 를 읽고 **자기 hash 를 pin 과 대조**한 뒤 각 입력의 hash 를 검증한다.

    세션 디렉터리 glob 은 pin 이 아니다 — 파일을 더 넣으면 그것이 곧 "세션 자기 파일" 이
    된다(Codex `20260831_170643`). 정본성은 열거가 아니라 **검토된 목록 + hash** 로만 정해진다.
    """
    manifest_sha = sha256(manifest_path)
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except Exception as exc:
        die(f"manifest 를 읽을 수 없다: {manifest_path}: {exc}")
    if not isinstance(manifest, dict):
        die("manifest 가 JSON object 가 아니다")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        die(f"manifest schema 가 다르다: {manifest.get('schema')!r} "
            f"(기대 {MANIFEST_SCHEMA!r})")
    session_id = str(manifest.get("session_id", ""))
    actual_id = os.path.basename(session_root.rstrip(os.sep))
    if session_id != actual_id:
        die(f"manifest session_id 가 --session-root 와 다르다: "
            f"{session_id!r} vs {actual_id!r}")

    pinned = PINNED_INPUT_MANIFESTS.get(session_id)
    if pinned is not None:
        # 알려진 정본 세션 — 내장 pin 이 권위다. CLI 로 덮을 수 없다.
        if manifest_sha != pinned:
            die(f"manifest sha256 이 내장 pin 과 다르다.\n"
                f"       session={session_id}\n"
                f"       pin={pinned}\n"
                f"       실제={manifest_sha}\n"
                "       정본 입력 목록이 바뀌었다 — 검토 없이 진행하지 않는다")
        if expect_sha is not None and expect_sha != pinned:
            die("--expect-manifest-sha256 가 내장 pin 과 다르다. 내장 pin 이 권위다")
    else:
        if not expect_sha:
            die(f"session={session_id!r} 에 내장 pin 이 없다. manifest 내용을 검토한 뒤 "
                f"--expect-manifest-sha256 {manifest_sha} 로 명시하거나 "
                "PINNED_INPUT_MANIFESTS 에 등록할 것")
        if expect_sha.strip().lower() != manifest_sha:
            die(f"manifest sha256 이 --expect-manifest-sha256 와 다르다: "
                f"{manifest_sha} != {expect_sha}")

    resolved: dict = {}
    checked: list[dict] = []

    def take(entry: dict, label: str) -> str:
        if not isinstance(entry, dict):
            die(f"manifest {label} 항목이 object 가 아니다")
        relpath = str(entry.get("relpath", ""))
        want = str(entry.get("sha256", "")).lower()
        if not relpath or len(want) != 64:
            die(f"manifest {label} 항목에 relpath/sha256 이 없다: {entry}")
        if os.path.isabs(relpath) or ".." in Path(relpath).parts:
            die(f"manifest {label} relpath 가 session root 상대경로가 아니다: {relpath}")
        path = os.path.join(session_root, relpath)
        if not os.path.isfile(path):
            die(f"manifest 가 가리키는 {label} 파일이 없다: {path}")
        got = sha256(path)
        if got != want:
            die(f"{label} 파일 hash 가 manifest 와 다르다: {relpath}\n"
                f"       manifest={want}\n       실제={got}")
        checked.append({"role": label, "relpath": relpath, "sha256": got})
        return path

    for key in MANIFEST_KEYS:
        resolved[key] = take(manifest.get(key), key)
    for key in MANIFEST_LIST_KEYS:
        items = manifest.get(key)
        if not isinstance(items, list) or not items:
            die(f"manifest {key} 목록이 비었다")
        resolved[key] = [take(item, f"{key}[{i}]") for i, item in enumerate(items)]
        if len(set(resolved[key])) != len(resolved[key]):
            die(f"manifest {key} 에 같은 파일이 두 번 들어 있다")

    return manifest, manifest_sha, {"resolved": resolved, "checked": checked}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-root", required=True,
                    help="실험 세션 디렉터리 (censor_ledger.jsonl 이 있는 곳)")
    ap.add_argument("--manifest",
                    help="검토·고정된 입력 manifest JSON. 복구에는 필수")
    ap.add_argument("--expect-manifest-sha256",
                    help="내장 pin 이 없는 세션에서 manifest hash 를 명시한다")
    ap.add_argument("--write-manifest",
                    help="세션 자기 파일을 열거해 manifest 를 이 경로에 쓰고 종료한다 "
                         "(검토·고정용. 복구는 하지 않는다)")
    ap.add_argument("--out", help="sidecar 산출 경로. 복구에는 필수")
    args = ap.parse_args()

    session_root = os.path.realpath(os.path.abspath(args.session_root))
    if not os.path.isdir(session_root):
        die(f"--session-root 가 디렉터리가 아니다: {session_root}")

    if args.write_manifest:
        if args.out:
            die("--write-manifest 와 --out 을 함께 쓸 수 없다 — 생성과 복구를 분리한다")
        manifest = build_manifest(session_root)
        target = os.path.abspath(args.write_manifest)
        # 세션 루트 트리 안에 쓰는 것만 막는다. `out_path_is_safe` 는 원장 파일 경로에서
        # 세션 루트를 뽑으므로 디렉터리 자체가 아니라 그 안의 파일을 넘긴다.
        ledger_in_session = os.path.join(session_root, "censor_ledger.jsonl")
        if not out_path_is_safe(target, ledger_in_session, [ledger_in_session]):
            die(f"manifest 를 실험 원본 트리 안에 쓸 수 없다: {target}")
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        tmp = target + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        print(f"manifest 작성: {target}")
        print(f"  session_id: {manifest['session_id']}")
        print(f"  stats {len(manifest['stats'])}개, frames {len(manifest['frames'])}개")
        print(f"  sha256: {sha256(target)}")
        print("  → 내용을 검토한 뒤 이 sha256 을 PINNED_INPUT_MANIFESTS 또는 결정 기록에 "
              "고정할 것")
        return 0

    if not args.manifest or not args.out:
        die("복구에는 --manifest 와 --out 이 모두 필요하다 "
            "(manifest 는 --write-manifest 로 만들고 검토·고정한다)")

    manifest, manifest_sha, resolved = resolve_manifest(
        session_root, args.manifest, args.expect_manifest_sha256)
    paths = resolved["resolved"]
    inputs = [paths["ledger"], paths["buffer"], paths["meta"]] \
        + paths["stats"] + paths["frames"]
    if not out_path_is_safe(args.out, paths["ledger"], inputs):
        die(f"--out 이 실험 원본 트리 안이다: {args.out}\n"
            "       원본 불가침 — sidecar 는 저장소의 results/ 아래에 쓴다")

    with open(paths["meta"], encoding="utf-8") as fh:
        meta = json.load(fh)
    # 실제 checkpoint meta 는 계약을 `contract` 아래에 둔다. 최상위도 허용한다.
    contract = meta.get("contract") if isinstance(meta.get("contract"), dict) else {}
    raw_limit = contract.get("max_d_lateral_m", meta.get("max_d_lateral_m"))
    limit = fnum(raw_limit)
    if not math.isfinite(limit) or limit <= 0:
        die(f"meta.json 에 유효한 max_d_lateral_m 이 없다: {raw_limit!r} "
            "(contract.max_d_lateral_m 또는 최상위 키)")

    retained, ledger_all = load_ledger(paths["ledger"])
    led_uid = [int(r["trial_uid"]) for r in retained]

    with np.load(paths["buffer"], allow_pickle=False) as data:
        buffer = {k: np.asarray(data[k]).copy() for k in data.files}
    err = assert_r120_buffer(buffer, R120_N)
    if err:
        die(f"R120 buffer 계약 실패: {err}")
    led_actions = np.asarray([r["commanded"] for r in retained], dtype=np.float32)
    if not np.array_equal(np.asarray(buffer["actions"], dtype=np.float32), led_actions):
        die("원장 retained commanded 와 buffer action 이 다르다 — 순서나 자료가 어긋난다")

    stats_all = load_stats(paths["stats"])
    stats_uid_all = [int(r["trial_uid"]) for r in stats_all]
    if len(set(stats_uid_all)) != len(stats_uid_all):
        die("stats trial_uid 가 중복됐다")
    by_uid = {uid: row for uid, row in zip(stats_uid_all, stats_all)}
    missing_uid = [u for u in led_uid if u not in by_uid]
    if missing_uid:
        die(f"stats 에 원장 retained uid 행이 없다: {missing_uid[:5]}")
    # 검열 행이 섞여 있으면 원장에서도 non-retained 여야 한다.
    retained_set = set(led_uid)
    extra = [u for u in stats_uid_all if u not in retained_set]
    if extra:
        censored_uids = {int(r["trial_uid"]) for r in ledger_all
                         if r.get("outcome") != "retained"}
        rogue = [u for u in extra if u not in censored_uids]
        if rogue:
            die(f"stats 에 원장에 없는 trial_uid 가 있다: {rogue[:5]}")
    # 보존행끼리의 **순서** 는 원장과 같아야 한다 (재시작으로 파일이 갈라져도 유지된다).
    retained_order = [u for u in stats_uid_all if u in retained_set]
    if retained_order != led_uid:
        die("stats 의 retained trial_uid 순서가 원장 retained 순서와 다르다")
    stats = [by_uid[u] for u in led_uid]

    # ── F2: 3-way 결속. buffer↔원장만 비교하면 stats 의 설명변수 변조를 못 잡는다.
    # 응답(bias) 재현 검사는 raw frame 만 보므로 offset/mass 변조를 통과시킨다
    # (Codex `20260831_163652` F2). `fit_b_offset.py` 와 같은 3-way 검사를 적용하고,
    # 회귀에는 **원장 commanded** 를 쓴다. R120 은 trial 마다 (0,0,8) reset 이므로
    # `offset_x·offset_y·mass−8` 이 곧 그 trial 의 행동이다.
    tol = np.array([OFFSET_TOL, OFFSET_TOL, MASS_TOL])
    led_commanded: list[np.ndarray] = []
    for i, row in enumerate(retained):
        source = row.get("commanded", row.get("requested"))
        cmd = np.asarray(source, dtype=np.float64)
        if cmd.shape != (3,):
            die(f"원장 draw {row.get('draw_index')} 의 행동이 (3,) 가 아니다: {cmd.shape}")
        led_commanded.append(cmd)
        st = stats[i]
        try:
            st_act = np.array([float(st["offset_x"]), float(st["offset_y"]),
                               float(st["mass"]) - B_MASS_REF], dtype=np.float64)
        except (TypeError, ValueError):
            die(f"uid={led_uid[i]} stats offset/mass 를 읽을 수 없다")
        if not np.all(np.isfinite(st_act)):
            die(f"uid={led_uid[i]} stats offset/mass 에 비유한 값이 있다")
        buf_act = np.asarray(buffer["actions"][i], dtype=np.float64)
        for ref, what in ((cmd, "원장 commanded"), (buf_act, "buffer 행동")):
            if not np.all(np.abs(st_act - ref) <= tol):
                die(f"uid={led_uid[i]} 의 stats offset/mass 가 {what} 과 다르다: "
                    f"{st_act.tolist()} vs {ref.tolist()} (허용 {tol.tolist()})")

    split = time_ordered_split(R120_N)
    p_pos = [int(i) for i in split.P]
    p_uid = [led_uid[i] for i in p_pos]
    frames = load_frames(paths["frames"], set(p_uid))

    rows: list[dict] = []
    for pos, uid in zip(p_pos, p_uid):
        st = stats[pos]
        rec = reconstruct(frames.get(uid, []), limit)
        if rec["n_frames"] < MIN_FRAMES:
            die(f"uid={uid} 의 forward 수집 프레임이 {rec['n_frames']}개다 "
                f"(최소 {MIN_FRAMES}) — 평균을 만들지 않는다")
        stats_bias = fnum(st["d_lat_bias"])
        stats_rms = fnum(st["d_lat_rms"])
        cmd = led_commanded[pos]
        rows.append({
            "p_index": pos, "trial_uid": uid, "reason": str(st["reason"]).strip(),
            # 설명변수는 **원장 commanded** 다 (stats 사본이 아니다).
            "offset_x": float(cmd[0]), "offset_y": float(cmd[1]),
            "mass": float(cmd[2]) + B_MASS_REF,
            "action_source": "ledger_commanded",
            "stats_bias": stats_bias, "stats_rms": stats_rms,
            "stats_bias_finite": bool(math.isfinite(stats_bias)),
            "bias_all": rec["bias"],
            "bias_under": (rec["bias_under_limit"] if rec["bias_under_limit"] is not None
                           else rec["bias"]),
            "recon": rec,
        })

    # ── 재현 계약: 정상행 전부가 4자리까지 일치해야 한다 ──────────────────────
    verified, mismatches = [], []
    for row in rows:
        if not row["stats_bias_finite"]:
            continue
        checks = {
            "bias": (row["recon"]["bias"], row["stats_bias"]),
            "rms": (row["recon"]["rms"], row["stats_rms"]),
        }
        for name, (got, want) in checks.items():
            if not math.isfinite(want):
                continue
            if round(got, STATS_DECIMALS) != round(want, STATS_DECIMALS):
                mismatches.append({"trial_uid": row["trial_uid"], "metric": name,
                                   "reconstructed": got, "stats": want,
                                   "abs_err": abs(got - want)})
        verified.append(row)
    if not verified:
        die("재현을 검증할 정상행이 없다 — 복구값을 신뢰할 근거가 없다")
    if mismatches:
        head = mismatches[:5]
        die("정상행 재현이 깨졌다 (추출 규칙이 바뀌었을 수 있다). "
            f"불일치 {len(mismatches)}건: {head}")

    errs = [abs(r["recon"]["bias"] - r["stats_bias"]) for r in verified]
    rms_errs = [abs(r["recon"]["rms"] - r["stats_rms"]) for r in verified
                if math.isfinite(r["stats_rms"])]
    recovered = [r for r in rows if not r["stats_bias_finite"]]
    # ── F3: 결측이면 무조건 truncated 라고 적으면 provenance 를 조작할 수 있다.
    # 허용 사유 + 원장 outcome + **프레임 종단 서명**(마지막 프레임이 한계 초과)을 결속하고,
    # 하나라도 어긋나면 거부한다 (Codex `20260831_163652` F3).
    ledger_by_uid = {int(r["trial_uid"]): r for r in ledger_all}
    for row in recovered:
        uid = row["trial_uid"]
        reason = row["reason"]
        if reason not in RECOVERABLE_REASONS:
            die(f"uid={uid} 의 결측 사유가 복구 허용 목록에 없다: reason={reason!r} "
                f"(허용 {list(RECOVERABLE_REASONS)}). 사유를 늘리려면 계약을 먼저 고칠 것 — "
                "결측이라는 사실만으로 truncated 를 붙이지 않는다")
        led_row = ledger_by_uid.get(uid, {})
        if led_row.get("outcome") != "retained":
            die(f"uid={uid} 의 원장 outcome 이 retained 가 아니다: "
                f"{led_row.get('outcome')!r} — 보존행이 아니면 복구 대상이 아니다")
        rec = row["recon"]
        d_max = rec["max_abs"]
        last_over = abs(rec["d_lateral_last"]) > limit
        if not (last_over and rec["max_consecutive_over_limit"] >= 1
                and d_max > limit):
            die(f"uid={uid} 의 프레임이 live 한계초과 종단 서명과 맞지 않다: "
                f"last={rec['d_lateral_last']:+.4f} max_abs={d_max:.4f} "
                f"max_run={rec['max_consecutive_over_limit']} limit={limit} — "
                f"reason={reason!r} 과 프레임이 모순이므로 복구하지 않는다")
    if not recovered:
        print("복구할 결측행이 없다 — 재현 검증만 수행했다.")

    sens = sensitivity([dict(r) for r in rows])

    report = {
        "tool": TOOL_VERSION,
        "tool_source_sha256": sha256(os.path.abspath(__file__)),
        "analysis_dependency_sha256": {
            rel: sha256(os.path.join(ROOT, rel)) for rel in ANALYSIS_DEPENDENCIES
        },
        "runtime": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "executable": sys.executable,
        },
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "decision_record": (".agents/decisions/20260831_161800_"
                            "user_authorized_b_recovery_3arms_and_c_seed11.md"),
        "definition": {
            "formula": "bias = mean(d_lateral_raw)",
            "frame_filter": ("phase=forward AND marker_detected=1 AND "
                             "used_in_average=1"),
            "join_key": "marker_frames.episode_id == stats.trial_uid",
            "runtime_equivalent": ("MarkerTracker.get_forward_phase_metrics().bias "
                                   "— 3-sigma MAD rejection 없음"),
            "max_d_lateral_m": limit,
            "stats_decimals": STATS_DECIMALS,
        },
        "provenance": {
            "session_root": session_root,
            "session_id": manifest.get("session_id"),
            "input_manifest": {
                "path": os.path.abspath(args.manifest),
                "sha256": manifest_sha,
                "pin_source": ("builtin PINNED_INPUT_MANIFESTS"
                               if manifest.get("session_id") in PINNED_INPUT_MANIFESTS
                               else "--expect-manifest-sha256"),
                "files": resolved["checked"],
            },
            # 기록한 명령은 **그대로 다시 돌아가야** 한다. 내장 pin 이 없는 세션은
            # `--expect-manifest-sha256` 이 필수이므로 명령에 함께 남긴다
            # (Codex `20260831_210720` C1).
            "reproduce_command": " ".join(
                [sys.executable, os.path.join("tools", "recover_p_bias.py"),
                 "--session-root", session_root,
                 "--manifest", os.path.abspath(args.manifest),
                 "--out", args.out]
                + ([] if manifest.get("session_id") in PINNED_INPUT_MANIFESTS
                   else ["--expect-manifest-sha256", manifest_sha])),
        },
        "verification": {
            "p_rows": len(rows),
            "rows_with_finite_stats_bias": len(verified),
            "round4_equal_bias": len(verified),
            "round4_equal_rms": len(rms_errs),
            "max_abs_err_bias_m": max(errs),
            "median_abs_err_bias_m": float(np.median(errs)),
            "max_abs_err_rms_m": max(rms_errs) if rms_errs else None,
            "rounding_bound_m": ROUND_BOUND,
            "mismatches": [],
        },
        "recovered_rows": [
            {
                "trial_uid": r["trial_uid"], "p_index": r["p_index"],
                "reason": r["reason"], "source": SOURCE_TAG,
                "ledger_outcome": ledger_by_uid.get(r["trial_uid"], {}).get("outcome"),
                "ledger_note": ledger_by_uid.get(r["trial_uid"], {}).get("note"),
                "truncated": True,
                "truncation_basis": (
                    f"reason={r['reason']} + 원장 retained + 종단 서명 "
                    f"(last={r['recon']['d_lateral_last']:+.4f} m, "
                    f"max_abs={r['recon']['max_abs']:.4f} m > limit {limit}, "
                    f"연속 초과 {r['recon']['max_consecutive_over_limit']}) "
                    "→ live abort 로 forward 수집이 조기 종료됐고 settle 프레임이 없다"),
                "offset_x": r["offset_x"], "offset_y": r["offset_y"],
                "mass": r["mass"], "action_source": r["action_source"],
                "bias": r["recon"]["bias"],
                "bias_under_limit": r["recon"]["bias_under_limit"],
                "rms": r["recon"]["rms"], "max_abs": r["recon"]["max_abs"],
                "sd": r["recon"]["sd"],
                "n_frames": r["recon"]["n_frames"],
                "n_frames_under_limit": r["recon"]["n_frames_under_limit"],
                "frames_over_limit": r["recon"]["frames_over_limit"],
                "max_consecutive_over_limit": r["recon"]["max_consecutive_over_limit"],
                "span_proxy_m": r["recon"]["span_proxy_m"],
                "d_lateral_min": r["recon"]["d_lateral_min"],
                "d_lateral_max": r["recon"]["d_lateral_max"],
            }
            for r in recovered
        ],
        "normal_row_span_proxy_m": {
            "n": len(verified),
            "mean": float(np.mean([r["recon"]["span_proxy_m"] for r in verified])),
            "min": float(np.min([r["recon"]["span_proxy_m"] for r in verified])),
            "max": float(np.max([r["recon"]["span_proxy_m"] for r in verified])),
        },
        "sensitivity": sens,
        "constraints": [
            "원본 stats/buffer/ledger 는 수정하지 않는다",
            "복구행은 truncated=true 표시 없이 정상행과 같은 마커로 그리지 않는다",
            "민감도 3종을 항상 함께 보고한다",
            "S/H response 는 읽지 않았다 (S/H stats 는 uid 순서 검사에만 사용)",
            "회귀 설명변수는 원장 commanded 다 (stats offset/mass 는 3-way 결속 검사에만 사용)",
            f"복구 허용 사유는 {list(RECOVERABLE_REASONS)} 뿐이고 프레임 종단 서명을 요구한다",
        ],
    }

    # 원자적 publish — 중단되면 부분 JSON 이 남아 "있는데 깨진 sidecar" 가 된다.
    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
    tmp = out_abs + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, sort_keys=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out_abs)

    print(f"P 72행 중 정상 {len(verified)}행 재현 검증: bias·rms 모두 "
          f"round({STATS_DECIMALS}) 일치")
    print(f"  최대오차 bias={max(errs):.6e} m, rms="
          f"{(max(rms_errs) if rms_errs else float('nan')):.6e} m "
          f"(반올림 상한 {ROUND_BOUND:.1e})")
    print(f"복구행 {len(recovered)}건:")
    for row in report["recovered_rows"]:
        print(f"  uid {row['trial_uid']:3d}  bias={row['bias']:+.7f} m  "
              f"n={row['n_frames']:3d}  span≈{row['span_proxy_m']:.4f} m  "
              f"over={row['frames_over_limit']}/{row['n_frames']} "
              f"(연속 {row['max_consecutive_over_limit']})  truncated=True")
    print("민감도 y* (mm):")
    for key in ("complete_case", "recovered_all_frames", "recovered_under_limit"):
        block = sens[key]
        if block.get("available"):
            print(f"  {key:22s} n={block['n']:3d}  y*={block['y_star_m']*1000:+8.3f} mm  "
                  f"resid_sd={block['resid_sd_m']*100:.3f} cm")
        else:
            print(f"  {key:22s} 사용 불가 — {block.get('reason')}")
    if "spread_mm" in sens:
        s = sens["spread_mm"]
        print(f"  차이: all−complete {s['all_minus_complete']:+.3f} mm, "
              f"under−complete {s['under_minus_complete']:+.3f} mm, "
              f"all−under {s['all_minus_under']:+.3f} mm")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
