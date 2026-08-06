#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
payload_rl/filter_buffer.py — Stationary buffer 의 false d_lateral_limit 제거.

CSV 기반 모드 (폐기됨. 아래 가정이 틀려 학습 결과가 오히려 나빠졌다):
  is_false_csv = (reason == "d_lateral_limit"
                  and abs(d_lat_mean - d_lat_max) < 1e-4)
  -> stationary_fsm 구조상 d_mean=d_max 는 모든 d_lat_limit 의 시그니처라서 구분이 안 됨.

marker_frames 기반 모드:
  marker_frames_*.csv 의 phase=forward 블록 행 수로 forward duration 을 잰다.
  10Hz logging 기준 1프레임은 약 0.1s.

  1f_warmup    : forward_rows == 1, warmup 포함 (1프레임 즉사는 물리적으로 false 뿐)
  1f_nowarmup  : forward_rows == 1, episode>=64 (warmup 보존, 보수적)
  1s_nowarmup  : forward_rows <= 10, episode>=64 (정밀 필터, 1초 임계)

사용:
  python3 -m payload_rl.filter_buffer --mode csv          # strict + relaxed (legacy)
  python3 -m payload_rl.filter_buffer --mode 1f_warmup    # marker 기반 1프레임
  python3 -m payload_rl.filter_buffer --mode 1f_nowarmup
  python3 -m payload_rl.filter_buffer --mode 1s_nowarmup
  python3 -m payload_rl.filter_buffer --mode all_marker   # 3개 모두

Buffer index 매핑:
  stats CSV 의 buffer_size 컬럼이 1-based transition index.
  → buffer.npz 의 0-based index = buffer_size - 1

forward block ↔ training_stats 매핑:
  같은 base name (YYYYMMDD_HHMMSS) 의 두 CSV 를 페어링한다.
  marker_frames 의 forward block (frame_idx_in_phase==0 이 새 block 시작) 을 시간순 정렬해
  training_stats row 순서와 1:1 매핑. 개수가 1~2 어긋나면 min(rows, blocks) 까지만 쓴다.
"""

import argparse
import csv
import glob
import hashlib
import io
import json
import os
from datetime import datetime
from typing import List, Tuple

import numpy as np


FILTER_RULE_VERSION = "2026-04-24.v1"
MARKER_FILTER_RULE_VERSION = "2026-04-27.v1"
D_LAT_DIFF_EPS = 1e-4
RELAXED_D_LAT_CUTOFF = 0.60
WARMUP_THRESHOLD = 64  # sac_stationary_config.yaml warmup_steps
D_LAT_LIMIT_M = 0.5    # sac_stationary_config.yaml max_d_lateral_m

MARKER_MODES = {
    # mode_name: (max_frames_to_limit, preserve_warmup)
    # frame_idx 는 0-based. 10Hz logging 이라 idx 0=즉시, idx<=9 약 1s, idx<=29 약 3s
    "1f_warmup":   (0,  False),  # frame_idx==0 (1프레임 즉사) = 물리적으로 false 뿐
    "1f_nowarmup": (0,  True),
    "1s_nowarmup": (9,  True),
    "2s_nowarmup": (19, True),
    "3s_nowarmup": (29, True),
}


def sha256_of(path: str, chunk: int = 1 << 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def scan_false_d_lat_limit(stats_root: str
                           ) -> List[Tuple[int, float, float, str]]:
    """모든 training_stats CSV 를 뒤져 false d_lat_limit 을 찾고
    [(buffer_idx, d_mean, d_max, source_csv)] 로 반환.

    buggy_ref 로 격리된 디렉토리는 이미 buffer 에서 분리됐으므로 제외.
    """
    pattern = os.path.join(stats_root, "20260*/stats/training_stats_*.csv")
    csv_files = sorted(glob.glob(pattern))
    # buggy_ref 디렉토리는 뺀다
    csv_files = [p for p in csv_files if "buggy_ref" not in p]

    hits: List[Tuple[int, float, float, str]] = []
    for path in csv_files:
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("reason") != "d_lateral_limit":
                    continue
                try:
                    d_mean = float(row["d_lat_mean"])
                    d_max = float(row["d_lat_max"])
                    buf_size = int(row["buffer_size"])
                except (KeyError, ValueError):
                    continue
                if abs(d_mean - d_max) < D_LAT_DIFF_EPS:
                    # buffer_size 는 1-based, index 는 0-based 이므로 -1
                    hits.append((buf_size - 1, d_mean, d_max,
                                 os.path.basename(path)))
    return hits


def apply_filter(buffer_path: str, out_dir: str, stats_root: str,
                 dry_run: bool = False) -> dict:
    """buffer 를 strict / relaxed 두 버전으로 필터링해 저장."""
    os.makedirs(out_dir, exist_ok=True)

    data = np.load(buffer_path)
    n = int(len(data["rewards"]))
    print(f"[load] {buffer_path} (n={n})")

    hits = scan_false_d_lat_limit(stats_root)
    # 여러 CSV 에 같은 transition 이 중복 로깅됐을 수 있어 index 중복 제거
    seen = {}
    for idx, dm, dmax, src in hits:
        if 0 <= idx < n and idx not in seen:
            seen[idx] = (dm, dmax, src)

    strict_exclude = sorted(seen.keys())
    relaxed_exclude = sorted(i for i, (dm, _, _) in seen.items()
                             if dm < RELAXED_D_LAT_CUTOFF)

    print(f"[scan] false d_lat_limit 감지: {len(strict_exclude)}건")
    for idx in strict_exclude:
        dm, dmax, src = seen[idx]
        tag = "   " if idx in relaxed_exclude else " *"  # * 표시는 relaxed 에선 보존됨
        print(f"  {tag} idx={idx:3d} (ep={idx+1})  d_mean={dm:.4f}  d_max={dmax:.4f}  src={src}")
    print(f"  (* = relaxed 필터에선 보존, d_mean >= {RELAXED_D_LAT_CUTOFF})")

    if dry_run:
        print("[dry-run] 파일 저장 생략")
        return {"strict": strict_exclude, "relaxed": relaxed_exclude}

    source_sha = sha256_of(buffer_path)
    source_meta = {
        "source_buffer": os.path.abspath(buffer_path),
        "source_sha256": source_sha,
        "source_size": n,
        "filter_rule_version": FILTER_RULE_VERSION,
        "filter_rule": (
            "reason=='d_lateral_limit' AND "
            f"abs(d_lat_mean - d_lat_max) < {D_LAT_DIFF_EPS}"
        ),
        "d_lat_diff_eps": D_LAT_DIFF_EPS,
        "relaxed_cutoff": RELAXED_D_LAT_CUTOFF,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stats_root": os.path.abspath(stats_root),
    }

    out_paths = {}
    for name, exclude_idx in [
        ("strict", strict_exclude),
        ("relaxed", relaxed_exclude),
    ]:
        keep_mask = np.ones(n, dtype=bool)
        keep_mask[exclude_idx] = False
        m = int(keep_mask.sum())

        npz_path = os.path.join(out_dir, f"buffer_filtered_{name}.npz")
        json_path = os.path.join(out_dir, f"buffer_filtered_{name}.json")

        filtered = {k: data[k][keep_mask] for k in data.files}
        np.savez_compressed(npz_path, **filtered)

        meta = dict(source_meta)
        meta.update({
            "variant": name,
            "filtered_size": m,
            "excluded_count": int(len(exclude_idx)),
            "excluded_indices": [int(i) for i in exclude_idx],
            "excluded_episodes": [int(i + 1) for i in exclude_idx],
            "excluded_details": [
                {"idx": int(i),
                 "episode": int(i + 1),
                 "d_lat_mean": float(seen[i][0]),
                 "d_lat_max": float(seen[i][1]),
                 "source_csv": seen[i][2]}
                for i in exclude_idx
            ],
        })
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        print(f"[save] {npz_path}  (n={m}, 제외 {len(exclude_idx)}건)")
        print(f"[save] {json_path}")
        out_paths[name] = npz_path

    return out_paths


def extract_forward_blocks(marker_path: str) -> List[dict]:
    """marker_frames CSV 를 시간순 forward block 리스트로 변환.

    각 block 은 한 stationary trial 의 forward phase 다. 새 block 의 시작은
    phase=forward AND frame_idx_in_phase==0. marker_logger 가 trial 종료를
    못 잡아 forward 가 길게 늘어지므로, block 의 실제 길이는 d_lat_raw 가
    처음 임계(0.5m)에 닿은 frame_idx 로 추정한다.

    Returns: [{start_ts, n_rows, duration, frames_to_limit, max_d_lat,
               limit_jump_rate, limit_prev_dlat, limit_dlat}, ...]
      frames_to_limit: abs(d_lat_raw)>0.5 가 처음 발생한 frame_idx_in_phase.
                       끝까지 안 닿으면 None (success 또는 marker_lost).
      limit_jump_rate: 그 프레임의 **횡방향 변화 속도** |Δd_lat|/Δt (m/s).
                       직전 검출 프레임이 없으면 None.
                       AprilTag pose ambiguity flip 은 한 프레임 만에 d_lat 이
                       1m 넘게 튀므로 이 값이 진짜 drift 와 자릿수로 갈린다.
    """
    blocks: List[dict] = []
    cur: List[Tuple[float, int, float]] = []

    def finalize(rows):
        if not rows:
            return None
        ftl = None
        max_dlat = 0.0
        jump_rate = prev_dlat = limit_dlat = None
        prev = None                      # 직전 *검출* 프레임 (ts, dlat)
        for ts, fidx, dlat in rows:
            if dlat is None:
                continue                 # 미검출 행은 이웃 관계에서 건너뛴다
            ad = abs(dlat)
            if ad > max_dlat:
                max_dlat = ad
            if ftl is None and ad > D_LAT_LIMIT_M:
                ftl = fidx
                limit_dlat = dlat
                if prev is not None:
                    dt = ts - prev[0]
                    if dt > 0:
                        jump_rate = abs(dlat - prev[1]) / dt
                        prev_dlat = prev[1]
            prev = (ts, dlat)
        return {
            "start_ts": rows[0][0],
            "n_rows": len(rows),
            "duration": rows[-1][0] - rows[0][0],
            "frames_to_limit": ftl,
            "max_d_lat": max_dlat,
            "limit_jump_rate": jump_rate,
            "limit_prev_dlat": prev_dlat,
            "limit_dlat": limit_dlat,
        }

    # marker_frames CSV 일부 파일에 NUL byte 가 섞여 있다 (logging fsync 이슈)
    with open(marker_path, "r", errors="ignore") as f:
        text = f.read().replace("\x00", "")
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        if row.get("phase") != "forward":
            if cur:
                b = finalize(cur)
                if b is not None:
                    blocks.append(b)
                cur = []
            continue
        try:
            ts = float(row["timestamp"])
            fidx = int(row["frame_idx_in_phase"])
            dlat_str = row.get("d_lateral_raw", "")
            dlat = float(dlat_str) if dlat_str else None
        except (KeyError, ValueError):
            continue
        if fidx == 0 and cur:
            b = finalize(cur)
            if b is not None:
                blocks.append(b)
            cur = []
        cur.append((ts, fidx, dlat))
    if cur:
        b = finalize(cur)
        if b is not None:
            blocks.append(b)

    blocks.sort(key=lambda b: b["start_ts"])
    return blocks


def scan_short_forward(stats_root: str, max_frames: int,
                       preserve_warmup: bool,
                       warmup_threshold: int = WARMUP_THRESHOLD
                       ) -> Tuple[list, list, list]:
    """marker_frames 기반으로 false d_lateral_limit 후보를 수집.

    Returns:
      hits: 제외 대상 [(buf_idx, d_mean, d_max, n_frames, duration, episode, src), ...]
      preserved_warmup: warmup 이라 보존한 false 후보 (분석용)
      session_summary: [(base, n_rows, n_blocks, mismatch), ...]
    """
    pattern = os.path.join(stats_root, "20260*/stats/training_stats_*.csv")
    csv_files = sorted(glob.glob(pattern))
    csv_files = [p for p in csv_files if "buggy_ref" not in p]

    hits = []
    preserved = []
    summary = []

    for stats_path in csv_files:
        base = os.path.basename(stats_path)
        base = base.replace("training_stats_", "").replace(".csv", "")
        date_dir = os.path.dirname(os.path.dirname(stats_path))
        marker_path = os.path.join(date_dir, "log",
                                   f"marker_frames_{base}.csv")
        if not os.path.isfile(marker_path):
            summary.append((base, -1, -1, "marker_frames missing"))
            continue

        blocks = extract_forward_blocks(marker_path)
        with open(stats_path, "r") as f:
            rows = list(csv.DictReader(f))

        n_rows = len(rows)
        n_blocks = len(blocks)
        mismatch = "" if n_rows == n_blocks else f"diff={n_rows - n_blocks}"
        summary.append((base, n_rows, n_blocks, mismatch))

        n_pair = min(n_rows, n_blocks)
        for i in range(n_pair):
            row = rows[i]
            block = blocks[i]
            if row.get("reason") != "d_lateral_limit":
                continue
            try:
                d_mean = float(row["d_lat_mean"])
                d_max = float(row["d_lat_max"])
                buf_size = int(row["buffer_size"])
                episode = int(row["episode"])
            except (KeyError, ValueError):
                continue

            ftl = block["frames_to_limit"]
            duration = block["duration"]

            # ftl is None: marker_frames 안에서 d_lat>0.5 에 안 닿았는데
            # training_stats 는 d_lat_limit. 매핑이 어긋났을 수 있어 안전하게 보존.
            if ftl is None:
                continue
            # ftl > max_frames: 진짜 drift 라 false 아님
            if ftl > max_frames:
                continue

            entry = (buf_size - 1, d_mean, d_max, ftl, duration,
                     episode, base)
            if preserve_warmup and episode < warmup_threshold:
                preserved.append(entry)
            else:
                hits.append(entry)

    return hits, preserved, summary


def apply_marker_filter(buffer_path: str, out_dir: str, stats_root: str,
                        mode: str, dry_run: bool = False) -> dict:
    """marker_frames 기반 단일 모드 필터를 적용하고 buffer 저장."""
    if mode not in MARKER_MODES:
        raise ValueError(f"unknown mode: {mode} (need {list(MARKER_MODES)})")
    max_frames, preserve = MARKER_MODES[mode]

    os.makedirs(out_dir, exist_ok=True)
    data = np.load(buffer_path)
    n = int(len(data["rewards"]))
    print(f"\n[mode={mode}] load {buffer_path} (n={n}) "
          f"max_frames={max_frames} preserve_warmup={preserve}")

    hits, preserved, summary = scan_short_forward(
        stats_root, max_frames=max_frames, preserve_warmup=preserve)

    print(f"[scan] mismatch (n_rows vs n_blocks) per session:")
    for base, nr, nb, msg in summary:
        if msg:
            print(f"   - {base}: rows={nr} blocks={nb} ({msg})")

    seen = {}
    for h in hits:
        idx = h[0]
        if 0 <= idx < n and idx not in seen:
            seen[idx] = h

    exclude_idx = sorted(seen.keys())
    print(f"[scan] 제외 {len(exclude_idx)}건"
          f" (warmup 보존 {len(preserved)}건)")
    for idx in exclude_idx:
        _, dm, dmax, ftl, dur, ep, src = seen[idx]
        print(f"   idx={idx:3d} ep={ep:3d} d_max={dmax:.3f} "
              f"frames_to_limit={ftl} src={src}")

    if dry_run:
        return {"exclude": exclude_idx,
                "preserved_warmup": [p[0] for p in preserved]}

    keep_mask = np.ones(n, dtype=bool)
    keep_mask[exclude_idx] = False
    m = int(keep_mask.sum())

    npz_path = os.path.join(out_dir, f"buffer_filtered_{mode}.npz")
    json_path = os.path.join(out_dir, f"buffer_filtered_{mode}.json")
    filtered = {k: data[k][keep_mask] for k in data.files}
    np.savez_compressed(npz_path, **filtered)

    meta = {
        "source_buffer": os.path.abspath(buffer_path),
        "source_sha256": sha256_of(buffer_path),
        "source_size": n,
        "filter_rule_version": MARKER_FILTER_RULE_VERSION,
        "mode": mode,
        "max_forward_frames": max_frames,
        "preserve_warmup": preserve,
        "warmup_threshold": WARMUP_THRESHOLD,
        "filtered_size": m,
        "excluded_count": len(exclude_idx),
        "preserved_warmup_count": len(preserved),
        "stats_root": os.path.abspath(stats_root),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "session_mismatch": [
            {"base": b, "n_rows": nr, "n_blocks": nb, "msg": m}
            for b, nr, nb, m in summary if m
        ],
        "excluded_details": [
            {"idx": int(i),
             "episode": int(seen[i][5]),
             "d_lat_mean": float(seen[i][1]),
             "d_lat_max": float(seen[i][2]),
             "frames_to_limit": int(seen[i][3]),
             "forward_block_duration_sec": float(seen[i][4]),
             "source_session": seen[i][6]}
            for i in exclude_idx
        ],
        "preserved_warmup_details": [
            {"idx": int(p[0]),
             "episode": int(p[5]),
             "d_lat_mean": float(p[1]),
             "frames_to_limit": int(p[3]),
             "source_session": p[6]}
            for p in preserved
        ],
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"[save] {npz_path} (n={m}, 제외 {len(exclude_idx)})")
    print(f"[save] {json_path}")
    return {"npz": npz_path, "json": json_path,
            "exclude": exclude_idx, "preserved": preserved}


POSE_FLIP_RULE_VERSION = "2026-08-06.v1"
# 횡방향 변화 속도 임계 (m/s). 이보다 빠르면 로봇이 움직인 게 아니라 pose 추정이 튄 것.
# 근거: 전진 명령이 0.3 m/s 이고 횡방향은 그 부산물이라 더 느리다. 08-05 세션 실측에서
# 진짜 한계 초과 20건의 점프율은 0.1~0.68 m/s 였고, pose flip 1건은 5.51 m/s 였다.
# 2.0 은 진짜쪽 최대의 약 3배, flip 의 약 1/3 로 두 무리 사이의 넓은 빈 구간에 있다.
DEFAULT_MAX_JUMP_RATE = 2.0


def resolve_latest_session(stats_root: str) -> str:
    """stats_root 아래 가장 최근 세션 폴더 이름(YYYYMMDD)."""
    days = [d for d in os.listdir(stats_root)
            if re.fullmatch(r"\d{8}", d)
            and os.path.isdir(os.path.join(stats_root, d, "stats"))]
    if not days:
        raise FileNotFoundError(f"세션 폴더가 없다: {stats_root}/YYYYMMDD/stats/")
    return max(days)


def scan_pose_flip(stats_root: str, max_jump_rate: float, session: str
                   ) -> Tuple[list, list]:
    """단일 프레임 pose flip 으로 잘못 종료된 d_lateral_limit trial 을 찾는다.

    `scan_short_forward` 와 다른 것을 본다. 저쪽은 "전진이 너무 짧았나"(프레임 수)를
    보는데, 그건 진짜 한계 초과와 구분이 안 된다 — 어느 쪽이든 한계에 닿는 순간
    trial 이 끝나서 초과 프레임은 항상 1개다. 여기서는 **그 값이 물리적으로 가능한
    변화였는지**(직전 검출 대비 횡방향 속도)를 본다.

    Returns:
      hits: [(buf_idx, episode, jump_rate, prev_dlat, dlat, src), ...]
      inspected: 판정에 쓴 모든 d_lateral_limit trial (분석·근거용, 같은 형식)

    **한 세션만 훑는다.** 버퍼 인덱스는 `buffer_size - 1` 로 얻는데 그 번호는 그
    버퍼를 만든 세션 안에서만 의미가 있다. 여러 세션을 한꺼번에 훑으면 예전 세션의
    번호가 지금 버퍼의 다른 표본을 가리켜 **엉뚱한 표본이 조용히 지워진다**
    (실제로 04-23 세션의 idx=63 이 08-05 버퍼의 63번으로 잡혔다).
    """
    pattern = os.path.join(stats_root, session, "stats/training_stats_*.csv")
    csv_files = [p for p in sorted(glob.glob(pattern)) if "buggy_ref" not in p]

    hits, inspected = [], []
    for stats_path in csv_files:
        base = os.path.basename(stats_path).replace(
            "training_stats_", "").replace(".csv", "")
        date_dir = os.path.dirname(os.path.dirname(stats_path))
        marker_path = os.path.join(date_dir, "log", f"marker_frames_{base}.csv")
        if not os.path.isfile(marker_path):
            continue
        blocks = extract_forward_blocks(marker_path)
        with open(stats_path, "r") as f:
            rows = list(csv.DictReader(f))
        for i in range(min(len(rows), len(blocks))):
            row, block = rows[i], blocks[i]
            if row.get("reason") != "d_lateral_limit":
                continue
            try:
                buf_idx = int(row["buffer_size"]) - 1
                episode = int(row["episode"])
            except (KeyError, ValueError):
                continue
            rate = block.get("limit_jump_rate")
            entry = (buf_idx, episode, rate, block.get("limit_prev_dlat"),
                     block.get("limit_dlat"), base)
            inspected.append(entry)
            # rate None = 직전 검출이 없어 판정 불가 → 보존한다 (의심만으로 안 버린다)
            if rate is not None and rate > max_jump_rate:
                hits.append(entry)
    return hits, inspected


def apply_pose_flip_filter(buffer_path: str, out_dir: str, stats_root: str,
                           max_jump_rate: float = DEFAULT_MAX_JUMP_RATE,
                           session: str = "",
                           dry_run: bool = False) -> dict:
    """pose flip 으로 판정된 transition 을 제외하고 buffer 저장."""
    os.makedirs(out_dir, exist_ok=True)
    data = np.load(buffer_path)
    n = int(len(data["rewards"]))
    session = session or resolve_latest_session(stats_root)
    print(f"\n[mode=pose_flip] load {buffer_path} (n={n}) "
          f"max_jump_rate={max_jump_rate} m/s")
    print(f"[scan] 세션 {session} 만 훑는다 "
          f"(버퍼 인덱스는 세션 안에서만 유효)")

    hits, inspected = scan_pose_flip(stats_root, max_jump_rate, session)
    rates = [e[2] for e in inspected if e[2] is not None]
    print(f"[scan] d_lateral_limit trial {len(inspected)}건 검사 "
          f"(점프율 산출 가능 {len(rates)}건)")
    if rates:
        rs = sorted(rates)
        print(f"       점프율 m/s: 최소 {rs[0]:.2f}  중앙 {rs[len(rs)//2]:.2f}  "
              f"최대 {rs[-1]:.2f}")

    seen = {}
    for h in hits:
        if 0 <= h[0] < n and h[0] not in seen:
            seen[h[0]] = h
    exclude_idx = sorted(seen)
    print(f"[scan] 제외 {len(exclude_idx)}건")
    for idx in exclude_idx:
        _, ep, rate, prev, dlat, src = seen[idx]
        print(f"   idx={idx:3d} ep={ep:3d} d_lat {prev:+.3f} → {dlat:+.3f} "
              f"({rate:.2f} m/s) src={src}")

    if dry_run:
        return {"exclude": exclude_idx, "inspected": len(inspected)}

    keep = np.ones(n, dtype=bool)
    keep[exclude_idx] = False
    m = int(keep.sum())
    npz_path = os.path.join(out_dir, "buffer_filtered_pose_flip.npz")
    json_path = os.path.join(out_dir, "buffer_filtered_pose_flip.json")
    np.savez_compressed(npz_path, **{k: data[k][keep] for k in data.files})
    meta = {
        "source_buffer": os.path.abspath(buffer_path),
        "source_sha256": sha256_of(buffer_path),
        "source_size": n,
        "filter_rule_version": POSE_FLIP_RULE_VERSION,
        "mode": "pose_flip",
        "session": session,
        "max_jump_rate_m_s": max_jump_rate,
        "filtered_size": m,
        "excluded_count": len(exclude_idx),
        "stats_root": os.path.abspath(stats_root),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        # 제외한 것뿐 아니라 **검사한 전부**를 남긴다. 임계를 바꿔야 할 때
        # 원 데이터를 다시 훑지 않고 이 파일만 보면 된다.
        "inspected": [
            {"idx": int(e[0]), "episode": int(e[1]),
             "jump_rate_m_s": (None if e[2] is None else float(e[2])),
             "prev_d_lat": (None if e[3] is None else float(e[3])),
             "d_lat": (None if e[4] is None else float(e[4])),
             "source_session": e[5],
             "excluded": e[0] in seen}
            for e in inspected
        ],
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[save] {npz_path} (n={m}, 제외 {len(exclude_idx)})")
    print(f"[save] {json_path}")
    return {"npz": npz_path, "json": json_path, "exclude": exclude_idx}


import re

MARKER_LOST_SNAP_RE = re.compile(
    r"last_valid\[d_lat=([-+0-9.]+)m dist=([0-9.]+)m")
MARKER_LOST_RULE_VERSION = "2026-06-12.v1"


def scan_marker_lost_snapshots(stats_root: str) -> List[Tuple[float, float]]:
    """모든 sac_*.csv 의 SS_ABORT_FORWARD marker_lost 행을 timestamp 순으로 모아
    [(last_valid_d_lat, last_valid_dist)] 로 반환. npz 의 marker_lost transition 과
    시간순으로 1:1 대응한다 (둘 다 같은 _abort_forward_with_penalty 호출에서 기록되므로).
    """
    pattern = os.path.join(stats_root, "20260*/log/sac_*.csv")
    rows = []
    for path in sorted(glob.glob(pattern)):
        if "buggy_ref" in path:
            continue
        with open(path, newline="") as f:
            # 중단된 런의 CSV 에 NUL 바이트가 섞일 수 있어 떼어낸다
            for r in csv.DictReader(line.replace("\0", "") for line in f):
                if (r.get("event") == "SS_ABORT_FORWARD"
                        and "marker_lost" in r.get("detail", "")):
                    m = MARKER_LOST_SNAP_RE.search(r["detail"])
                    if m:
                        rows.append((r["timestamp"],
                                     float(m.group(1)), float(m.group(2))))
    rows.sort(key=lambda x: x[0])
    return [(d, dist) for _ts, d, dist in rows]


def apply_marker_lost_filter(buffer_path: str, out_dir: str, stats_root: str,
                             drift_dlat: float = 0.25, near_dist: float = 2.0,
                             dry_run: bool = False) -> dict:
    """legacy buffer 의 marker_lost transition 을 재분류한다.

    구 FSM 은 marker_lost 를 무조건 max 횡편차(d_lat==D_LAT_LIMIT_M) 페널티로 push 했다.
    마지막 유효 검출 스냅샷으로 (a)진짜 drift(|d_lat|>drift_dlat AND dist>=near_dist)
    만 보존하고, (b)근거리 검출한계·(c)일시 노이즈는 buffer 에서 뺀다.
    """
    os.makedirs(out_dir, exist_ok=True)
    data = np.load(buffer_path)
    n = int(len(data["rewards"]))
    dl = data["d_laterals"]

    # npz 의 marker_lost 는 저장된 d_lat 이 정확히 max 인 행 (NaN→max 치환 시그니처)
    ml_idx = sorted(i for i in range(n)
                    if abs(float(dl[i]) - D_LAT_LIMIT_M) < D_LAT_DIFF_EPS)
    snaps = scan_marker_lost_snapshots(stats_root)
    print(f"[load] {buffer_path} (n={n})")
    print(f"[scan] npz marker_lost(d_lat=={D_LAT_LIMIT_M}): {len(ml_idx)}건, "
          f"sac 스냅샷: {len(snaps)}건")
    if len(ml_idx) != len(snaps):
        print(f"[WARN] 개수 불일치 → 순서 매핑 신뢰 불가. "
              f"min({len(ml_idx)},{len(snaps)}) 까지만 매핑.")

    exclude, kept_drift, details = [], [], []
    for idx, (lv_d, lv_dist) in zip(ml_idx, snaps):
        is_drift = abs(lv_d) > drift_dlat and lv_dist >= near_dist
        rec = {"idx": int(idx), "episode": int(idx + 1),
               "lv_d_lateral": lv_d, "lv_distance": lv_dist,
               "verdict": "keep_drift" if is_drift else "drop"}
        details.append(rec)
        (kept_drift if is_drift else exclude).append(idx)
        tag = "KEEP drift" if is_drift else "DROP"
        print(f"   idx={idx:3d} (ep={idx+1:3d})  "
              f"lv_d_lat={lv_d:+.3f}  lv_dist={lv_dist:.2f}  -> {tag}")
    print(f"[result] KEEP(drift) {len(kept_drift)}건, DROP {len(exclude)}건  "
          f"→ buffer {n} → {n - len(exclude)}")

    if dry_run:
        print("[dry-run] 파일 저장 생략")
        return {"exclude": exclude, "keep_drift": kept_drift}

    keep_mask = np.ones(n, dtype=bool)
    keep_mask[exclude] = False
    filtered = {k: data[k][keep_mask] for k in data.files}
    npz_path = os.path.join(out_dir, "buffer_filtered_marker_lost.npz")
    json_path = os.path.join(out_dir, "buffer_filtered_marker_lost.json")
    np.savez_compressed(npz_path, **filtered)
    meta = {
        "source_buffer": os.path.abspath(buffer_path),
        "source_sha256": sha256_of(buffer_path),
        "source_size": n,
        "filtered_size": int(keep_mask.sum()),
        "filter_rule_version": MARKER_LOST_RULE_VERSION,
        "filter_rule": (f"marker_lost & NOT(|lv_d_lat|>{drift_dlat} "
                        f"AND lv_dist>={near_dist}) → exclude"),
        "drift_dlat": drift_dlat,
        "near_dist": near_dist,
        "excluded_indices": [int(i) for i in exclude],
        "kept_drift_indices": [int(i) for i in kept_drift],
        "details": details,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stats_root": os.path.abspath(stats_root),
    }
    with open(json_path, "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[save] {npz_path}  (n={meta['filtered_size']})")
    print(f"[save] {json_path}")
    return {"npz": npz_path, "exclude": exclude, "keep_drift": kept_drift}


def main():
    p = argparse.ArgumentParser()
    base = os.path.expanduser("~/chamdog_ws/results/payload_rl_stationary")
    p.add_argument("--buffer", default=f"{base}/buffer/replay_buffer.npz")
    p.add_argument("--stats-root", default=base,
                   help="20260XXX/stats/ 디렉토리들을 포함하는 루트")
    p.add_argument("--out-dir", default=f"{base}/buffer",
                   help="필터된 buffer 저장 위치")
    p.add_argument("--mode", default="csv",
                   choices=(["csv"] + list(MARKER_MODES.keys())
                            + ["all_marker", "marker_lost", "pose_flip"]),
                   help="csv=legacy strict+relaxed, all_marker=marker 모드 모두, "
                        "marker_lost=marker_lost 재분류(drift만 보존), "
                        "pose_flip=단일 프레임 pose 튐으로 인한 false limit 제거")
    p.add_argument("--drift-dlat", type=float, default=0.25,
                   help="marker_lost drift 판정 횡편차 임계")
    p.add_argument("--near-dist", type=float, default=2.0,
                   help="marker_lost 근거리 제외 거리 임계")
    p.add_argument("--max-jump-rate", type=float, default=DEFAULT_MAX_JUMP_RATE,
                   help="pose_flip 판정 횡방향 변화 속도 임계 (m/s)")
    p.add_argument("--session", default="",
                   help="pose_flip 이 훑을 세션 폴더 (YYYYMMDD). 생략하면 최신.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.mode == "csv":
        apply_filter(args.buffer, args.out_dir, args.stats_root,
                     dry_run=args.dry_run)
    elif args.mode == "pose_flip":
        apply_pose_flip_filter(args.buffer, args.out_dir, args.stats_root,
                               max_jump_rate=args.max_jump_rate,
                               session=args.session,
                               dry_run=args.dry_run)
    elif args.mode == "marker_lost":
        apply_marker_lost_filter(args.buffer, args.out_dir, args.stats_root,
                                 drift_dlat=args.drift_dlat,
                                 near_dist=args.near_dist,
                                 dry_run=args.dry_run)
    elif args.mode == "all_marker":
        for m in MARKER_MODES:
            apply_marker_filter(args.buffer, args.out_dir, args.stats_root,
                                mode=m, dry_run=args.dry_run)
    else:
        apply_marker_filter(args.buffer, args.out_dir, args.stats_root,
                            mode=args.mode, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
