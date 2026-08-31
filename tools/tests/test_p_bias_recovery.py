#!/usr/bin/env python3
"""`tools/recover_p_bias.py` 계약 검증 — raw frame 에서 P 결측 bias 복구 (sidecar 전용).

정본 결정: `.agents/decisions/20260831_161800_user_authorized_b_recovery_3arms_and_c_seed11.md`

검사 항목
  1. 정상 — 결측행 복구, 정상행 `round(·,4)` 재현, sidecar provenance/truncated/민감도 3종
  2. **재현 계약** — 정상행 하나라도 4자리에서 어긋나면 거부 (추출 규칙 변경 감지)
  3. **원본 불가침** — `--out` 이 실험 트리 안이면 거부
  4. **조인 키** — frame 의 `episode_id` 는 stats `episode` 가 아니라 `trial_uid` 다.
     둘이 어긋난 세션에서도 값이 맞아야 한다 (전원차단 resume 세션의 실제 형태)
  5. **S/H 격리** — S/H 프레임·bias 를 오염시켜도 P 결과가 흔들리지 않는다
  6. 적대 — uid 순서 불일치 / buffer 행동 불일치 / 프레임 부족 / limit 없음
  7. 민감도는 항상 3종이 함께 나오고 `all−under` 직접 차이를 포함한다
     (08-31 Codex 정정: 기준 혼용 금지)
  8. **F2** — stats 설명변수(offset/mass) 변조 거부, 회귀는 원장 commanded 를 쓴다
  9. **F3** — 결측 사유가 허용 목록 밖이거나 프레임 종단 서명이 없으면 거부
 10. 원자적 publish(임시 파일 잔존 없음) + `--allow-unsafe-out` 우회로 제거
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PROJ, "payload_rl"))

from payload_rl.collection_integrity import CensorLedger, OUTCOME_RETAINED  # noqa: E402
from payload_rl.offline_selection import B_MASS_REF, R120_N  # noqa: E402

TOOL = os.path.join(PROJ, "tools", "recover_p_bias.py")
PY_BIN = sys.executable
LIMIT = 0.5
MISSING_P_INDICES = (10, 20, 30, 40, 50)      # P(0..71) 안의 결측 5행
STATS_COLS = ["episode", "trial_uid", "reason", "offset_x", "offset_y", "mass",
              "d_lat_bias", "d_lat_rms"]
FRAME_COLS = ["timestamp", "episode_id", "phase", "step_idx", "frame_idx_in_phase",
              "marker_detected", "d_lateral_raw", "distance_to_marker",
              "used_in_average"]


def _frames_for(uid: int, d_values, dists, phase="forward", used="1", detected="1",
                start_idx=0):
    """`frame_idx_in_phase` 는 phase 안에서 0..n-1 로 연속이어야 한다 (런타임과 동일).

    미검출·평균 미사용 프레임도 같은 카운터를 쓰므로 forward 블록 전체가 이어져야 한다.
    """
    rows = []
    for k, (d, dist) in enumerate(zip(d_values, dists)):
        rows.append({"timestamp": f"{1787890000 + uid * 100 + start_idx + k:.6f}",
                     "episode_id": uid, "phase": phase, "step_idx": 0,
                     "frame_idx_in_phase": start_idx + k,
                     "marker_detected": detected,
                     "d_lateral_raw": f"{d:.6f}", "distance_to_marker": f"{dist:.6f}",
                     "used_in_average": used})
    return rows


def build_session(td, *, uid_offset=0, episode_offset=0, seed=11,
                  n_censor=0, poison_sh=False, few_frames_uid=None,
                  break_reproduction=False, split_frames=False):
    """원장·stats·buffer·marker frame 을 일관되게 만든다.

    `episode_offset` 이 0 이 아니면 stats `episode` 와 `trial_uid` 가 어긋난다
    (전원차단 후 resume 세션의 실제 형태) — 조인 키 회귀 검사용.
    """
    rng = np.random.default_rng(seed)
    led_path = os.path.join(td, "censor_ledger.jsonl")
    led = CensorLedger(jsonl_path=led_path)
    stats_rows, actions, frame_rows, uids = [], [], [], []
    draw = 0
    uid = 200 + uid_offset
    for i in range(R120_N):
        if n_censor and i and i % 60 == 0:
            act_c = rng.uniform([-0.04, -0.06, -2.0], [0.04, 0.06, 2.0])
            led.record_pending(draw, i, "C", act_c, trial_uid=uid)
            led.record(draw, i, "C", act_c, "low_frames_forward", trial_uid=uid)
            stats_rows.append({"episode": i + episode_offset, "trial_uid": uid,
                               "reason": "low_frames_forward",
                               "offset_x": act_c[0], "offset_y": act_c[1],
                               "mass": B_MASS_REF + act_c[2],
                               "d_lat_bias": "", "d_lat_rms": ""})
            draw += 1
            uid += 1
        yv = float(rng.uniform(-0.055, 0.058))
        xv = float(rng.uniform(-0.04, 0.04))
        mv = float(B_MASS_REF + rng.uniform(-2, 2))
        act = np.array([xv, yv, mv - B_MASS_REF])
        is_p = i < 72
        missing = is_p and (i in MISSING_P_INDICES)

        # 프레임열: 선형 드리프트 + 잡음. 결측행은 마지막 3프레임이 한계를 넘는다.
        n_fr = 26 if not (few_frames_uid == uid) else 2
        base = -3.2 * yv
        d_vals = [base + 0.004 * k + float(rng.normal(0, 0.004)) for k in range(n_fr)]
        if missing and n_fr >= 6:
            for k in range(3):
                d_vals[-(k + 1)] = -(LIMIT + 0.05 + 0.01 * k)
        dists = [4.1 - 0.1 * k for k in range(n_fr)]
        # 무시돼야 하는 프레임들: 다른 phase(별도 카운터) / 평균 미사용 / 미검출.
        # 뒤 둘은 forward 블록의 일부이므로 **연속 번호를 이어받는다**.
        noise = (_frames_for(uid, [9.9], [4.0], phase="between")
                 + _frames_for(uid, [9.9], [4.0], used="0", start_idx=n_fr)
                 + _frames_for(uid, [9.9], [4.0], detected="0", start_idx=n_fr + 1))
        frame_rows.extend(_frames_for(uid, d_vals, dists) + noise)

        # stats: frame CSV 의 6자리 값으로 만든 평균을 4자리로 적는다 (실제 파이프라인과 동일)
        d_written = [float(f"{v:.6f}") for v in d_vals]
        bias = float(np.mean(d_written))
        rms = float(np.sqrt(np.mean(np.asarray(d_written) ** 2)))
        if break_reproduction and is_p and i == 3:
            bias += 0.01                       # 4자리에서 확실히 어긋난다
        led.record_pending(draw, i, "C", act, trial_uid=uid)
        led.record(draw, i, "C", act, OUTCOME_RETAINED, commanded=act, apply_ok=True,
                   trial_uid=uid)
        stats_rows.append({
            "episode": i + episode_offset, "trial_uid": uid,
            "reason": "d_lateral_limit" if missing else "success",
            "offset_x": xv, "offset_y": yv, "mass": mv,
            "d_lat_bias": "" if missing else f"{bias:.4f}",
            "d_lat_rms": "" if missing else f"{rms:.4f}",
        })
        actions.append(act)
        uids.append(uid)
        draw += 1
        uid += 1

    if poison_sh:
        # S/H(uid 인덱스 72..) 프레임과 bias 를 말도 안 되는 값으로 오염시킨다.
        for pos in range(72, R120_N):
            frame_rows.extend(_frames_for(uids[pos], [50.0] * 5, [4.0] * 5,
                                          start_idx=500))
            stats_rows[pos]["d_lat_bias"] = "-99.0000"
            stats_rows[pos]["d_lat_rms"] = "99.0000"

    stats_dir = os.path.join(td, "20260828", "stats")
    log_dir = os.path.join(td, "20260828", "log")
    os.makedirs(stats_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    stats_paths = [os.path.join(stats_dir, "training_stats_a.csv")]
    with open(stats_paths[0], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STATS_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(stats_rows)

    frame_paths = []
    if split_frames:
        half = len(frame_rows) // 2
        chunks = [frame_rows[:half], frame_rows[half:]]
    else:
        chunks = [frame_rows]
    for k, chunk in enumerate(chunks):
        path = os.path.join(log_dir, f"marker_frames_{k}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FRAME_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(chunk)
        frame_paths.append(path)

    A = np.asarray(actions, dtype=float)
    buf_dir = os.path.join(td, "buffer")
    os.makedirs(buf_dir, exist_ok=True)
    buf = os.path.join(buf_dir, "replay_buffer.npz")
    np.savez(buf, states=rng.normal(size=(R120_N, 35)), actions=A,
             rewards=rng.normal(size=R120_N),
             d_laterals=np.abs(rng.normal(0.1, 0.02, R120_N)))
    meta_dir = os.path.join(td, "checkpoints")
    os.makedirs(meta_dir, exist_ok=True)
    meta = os.path.join(meta_dir, "meta.json")
    with open(meta, "w") as fh:
        json.dump({"total_episodes": R120_N, "total_steps": R120_N,
                   "contract": {"max_d_lateral_m": LIMIT}}, fh)
    return {"ledger": led_path, "buffer": buf, "stats": stats_paths,
            "frames": frame_paths, "meta": meta, "uids": uids, "actions": A,
            "root": td}


def tamper_stats(sess, uid, **fields):
    """stats CSV 의 한 행을 사후에 바꾼다 (적대 입력 생성용)."""
    rows = list(csv.DictReader(open(sess["stats"][0], newline="")))
    hit = 0
    for row in rows:
        if int(row["trial_uid"]) == uid:
            row.update({k: v for k, v in fields.items()})
            hit += 1
    assert hit == 1, f"uid={uid} 행을 찾지 못했다"
    with open(sess["stats"][0], "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STATS_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def strip_over_limit_tail(sess, uid):
    """한 uid 의 frame 에서 한계 초과 프레임을 한계 이하로 낮춘다 (종단 서명 제거)."""
    for path in sess["frames"]:
        rows = list(csv.DictReader(open(path, newline="")))
        changed = False
        for row in rows:
            if (int(row["episode_id"]) == uid and row["phase"] == "forward"
                    and row["used_in_average"] == "1"
                    and abs(float(row["d_lateral_raw"])) > LIMIT):
                row["d_lateral_raw"] = f"{-0.30:.6f}"
                changed = True
        if changed:
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=FRAME_COLS, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_manifest(sess, path):
    """세션에서 입력 manifest 를 만들고 (경로, sha256) 을 돌려준다."""
    r = subprocess.run([PY_BIN, TOOL, "--session-root", sess["root"],
                        "--write-manifest", path],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return path, sha256_of(path)


def run(sess, out, *extra, manifest=None, expect=None, remake_manifest=True):
    """복구 실행. 기본적으로 현재 세션 상태로 manifest 를 만들고 그 hash 를 명시한다.

    픽스처 세션은 `PINNED_INPUT_MANIFESTS` 에 없으므로 `--expect-manifest-sha256` 이
    필수다 — 정본 세션은 내장 pin 이 권위이고 CLI 로 덮을 수 없다.
    """
    if manifest is None and remake_manifest:
        # manifest 는 세션 트리 밖에 둔다 (도구가 원본 트리 쓰기를 거부한다)
        man_dir = os.path.join(os.path.dirname(os.path.abspath(sess["root"])),
                               "manifests")
        os.makedirs(man_dir, exist_ok=True)
        manifest, sha = make_manifest(
            sess, os.path.join(man_dir, f"manifest_{len(os.listdir(man_dir))}.json"))
        if expect is None:
            expect = sha
    cmd = [PY_BIN, TOOL, "--session-root", sess["root"], "--out", out]
    if manifest:
        cmd += ["--manifest", manifest]
    if expect:
        cmd += ["--expect-manifest-sha256", expect]
    cmd += list(extra)
    return subprocess.run(cmd, capture_output=True, text=True)


# ──────────────────────────────────────────────────────────────────────── 1
def test_recovers_missing_rows_and_verifies_normal_rows():
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out = os.path.join(td, "sidecar", "p_bias_recovered.json")
        r = run(sess, out)
        assert r.returncode == 0, r.stdout + r.stderr
        rep = json.load(open(out))

        assert rep["verification"]["p_rows"] == 72
        assert rep["verification"]["rows_with_finite_stats_bias"] == 72 - len(MISSING_P_INDICES)
        assert rep["verification"]["round4_equal_bias"] == 67
        assert rep["verification"]["round4_equal_rms"] == 67
        assert rep["verification"]["max_abs_err_bias_m"] <= rep["verification"]["rounding_bound_m"]
        assert rep["verification"]["mismatches"] == []

        rows = rep["recovered_rows"]
        assert len(rows) == len(MISSING_P_INDICES)
        expected_uids = {sess["uids"][i] for i in MISSING_P_INDICES}
        assert {row["trial_uid"] for row in rows} == expected_uids
        for row in rows:
            assert row["truncated"] is True
            assert row["source"] == "marker_frames_raw"
            assert row["n_frames"] == 26
            assert row["frames_over_limit"] == 3
            assert row["max_consecutive_over_limit"] == 3
            assert row["span_proxy_m"] > 0
            assert np.isfinite(row["bias"]) and row["bias"] != 0.0
            # 한계 초과 tail 을 뺀 판도 함께 남는다
            assert row["bias_under_limit"] is not None
            assert row["n_frames_under_limit"] == 23

        prov = rep["provenance"]
        files = prov["input_manifest"]["files"]
        roles = [f["role"] for f in files]
        assert {"ledger", "buffer", "meta"} <= set(roles)
        assert all(len(f["sha256"]) == 64 for f in files)
        assert len([r for r in roles if r.startswith("stats")]) == len(sess["stats"])
        assert len([r for r in roles if r.startswith("frames")]) == len(sess["frames"])
        assert len(prov["input_manifest"]["sha256"]) == 64
        assert prov["session_id"] == os.path.basename(sess["root"])
        assert "recover_p_bias.py" in prov["reproduce_command"]
        assert rep["definition"]["max_d_lateral_m"] == LIMIT


# ──────────────────────────────────────────────────────────────────────── 2
def test_reproduction_failure_is_fail_closed():
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"), break_reproduction=True)
        out = os.path.join(td, "sidecar", "x.json")
        r = run(sess, out)
        assert r.returncode != 0, "정상행 재현이 깨졌는데 통과했다"
        assert "재현이 깨졌다" in (r.stdout + r.stderr)
        assert not os.path.exists(out), "실패했는데 sidecar 를 썼다"


# ──────────────────────────────────────────────────────────────────────── 3
def test_refuses_to_write_inside_experiment_tree():
    with tempfile.TemporaryDirectory() as td:
        root = os.path.join(td, "exp")
        sess = build_session(root)
        for bad in (os.path.join(root, "p_bias.json"),
                    os.path.join(root, "20260828", "stats", "p_bias.json"),
                    os.path.join(root, "buffer", "p_bias.json")):
            r = run(sess, bad)
            assert r.returncode != 0, f"원본 트리 안에 썼다: {bad}"
            assert "원본 불가침" in (r.stdout + r.stderr)
            assert not os.path.exists(bad)


# ──────────────────────────────────────────────────────────────────────── 4
def test_joins_frames_by_trial_uid_not_stats_episode():
    """전원차단 resume 세션은 stats `episode` 와 `trial_uid` 가 어긋난다.

    frame 을 episode 번호로 조인하면 조용히 다른 trial 을 읽는다. uid 조인이어야 한다.
    """
    with tempfile.TemporaryDirectory() as td:
        # episode 를 uid 와 40 만큼 어긋나게 만든다
        shifted = build_session(os.path.join(td, "shifted"), episode_offset=-40)
        aligned = build_session(os.path.join(td, "aligned"), episode_offset=0)
        out_s = os.path.join(td, "out_s.json")
        out_a = os.path.join(td, "out_a.json")
        assert run(shifted, out_s).returncode == 0
        assert run(aligned, out_a).returncode == 0
        rs = {r["trial_uid"]: r["bias"] for r in json.load(open(out_s))["recovered_rows"]}
        ra = {r["trial_uid"]: r["bias"] for r in json.load(open(out_a))["recovered_rows"]}
        assert rs == ra, "episode 오프셋이 복구값을 바꿨다 — episode 로 조인하고 있다"


# ──────────────────────────────────────────────────────────────────────── 5
def test_sh_rows_and_frames_cannot_contaminate_p():
    with tempfile.TemporaryDirectory() as td:
        clean = build_session(os.path.join(td, "clean"))
        dirty = build_session(os.path.join(td, "dirty"), poison_sh=True)
        out_c = os.path.join(td, "c.json")
        out_d = os.path.join(td, "d.json")
        assert run(clean, out_c).returncode == 0
        r = run(dirty, out_d)
        assert r.returncode == 0, r.stdout + r.stderr
        rc = json.load(open(out_c))
        rd = json.load(open(out_d))
        assert ([row["bias"] for row in rc["recovered_rows"]]
                == [row["bias"] for row in rd["recovered_rows"]]), \
            "S/H 오염이 P 복구값을 바꿨다"
        assert (rc["sensitivity"]["recovered_all_frames"]["y_star_m"]
                == rd["sensitivity"]["recovered_all_frames"]["y_star_m"]), \
            "S/H 오염이 민감도를 바꿨다"
        assert "-99.0000" not in (r.stdout + r.stderr)


# ──────────────────────────────────────────────────────────────────────── 6
def test_adversarial_inputs_are_refused():
    with tempfile.TemporaryDirectory() as td:
        # (a) uid 순서 불일치
        sess = build_session(os.path.join(td, "a"))
        rows = list(csv.DictReader(open(sess["stats"][0], newline="")))
        rows[0], rows[1] = rows[1], rows[0]
        with open(sess["stats"][0], "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=STATS_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        r = run(sess, os.path.join(td, "a.json"))
        assert r.returncode != 0 and "순서" in (r.stdout + r.stderr)

    with tempfile.TemporaryDirectory() as td:
        # (b) buffer 행동 불일치
        sess = build_session(os.path.join(td, "b"))
        with np.load(sess["buffer"], allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k]).copy() for k in data.files}
        arrays["actions"][5, 1] += 0.01
        np.savez(sess["buffer"], **arrays)
        r = run(sess, os.path.join(td, "b.json"))
        assert r.returncode != 0 and "buffer action" in (r.stdout + r.stderr)

    with tempfile.TemporaryDirectory() as td:
        # (c) 프레임 부족 → 조용한 평균 금지
        root = os.path.join(td, "c")
        probe = build_session(os.path.join(td, "probe"))
        target_uid = probe["uids"][MISSING_P_INDICES[0]]
        sess = build_session(root, few_frames_uid=target_uid)
        r = run(sess, os.path.join(td, "c.json"))
        assert r.returncode != 0 and "최소" in (r.stdout + r.stderr)

    with tempfile.TemporaryDirectory() as td:
        # (d) limit 없음
        sess = build_session(os.path.join(td, "d"))
        # manifest 가 meta 경로를 정하므로, 세션의 meta.json 자체에서 limit 을 뺀다
        json.dump({"total_episodes": R120_N},
                  open(os.path.join(sess["root"], "checkpoints", "meta.json"), "w"))
        r = run(sess, os.path.join(td, "out", "d.json"))
        assert r.returncode != 0 and "max_d_lateral_m" in (r.stdout + r.stderr)


# ──────────────────────────────────────────────────────────────────────── 7
def test_sensitivity_always_reports_three_variants_and_direct_spread():
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"), split_frames=True, n_censor=2)
        out = os.path.join(td, "s.json")
        r = run(sess, out)
        assert r.returncode == 0, r.stdout + r.stderr
        sens = json.load(open(out))["sensitivity"]
        for key in ("complete_case", "recovered_all_frames", "recovered_under_limit"):
            assert key in sens and sens[key]["available"] is True, key
            assert sens[key]["rank"] == 6
        assert sens["complete_case"]["n"] == 67
        assert sens["recovered_all_frames"]["n"] == 72
        assert sens["recovered_under_limit"]["n"] == 72
        spread = sens["spread_mm"]
        # 08-31 정정: 기준 혼용을 막기 위해 직접 차이를 반드시 낸다
        for key in ("all_minus_complete", "under_minus_complete", "all_minus_under"):
            assert key in spread
        assert abs(spread["all_minus_under"]
                   - (spread["all_minus_complete"] - spread["under_minus_complete"])) < 1e-6


# ──────────────────────────────────────────────────────────── 8 (F2)
def test_tampered_stats_action_is_refused():
    """F2 (Codex `20260831_163652`) — 응답 재현 검사는 raw frame 만 보므로 **설명변수**
    변조를 잡지 못한다. buffer↔원장 비교만으로는 stats 의 offset/mass 변조가 통과하고
    y* 가 조용히 움직인다. 3-way 결속이 필요하다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out_ok = os.path.join(td, "ok.json")
        assert run(sess, out_ok).returncode == 0
        tamper_stats(sess, sess["uids"][0], offset_y="0.4999")
        out = os.path.join(td, "bad.json")
        r = run(sess, out)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "stats offset 변조가 통과했다"
        assert "stats offset/mass" in msg and "다르다" in msg
        assert not os.path.exists(out)


def test_regression_uses_ledger_action_not_stats_copy():
    """설명변수는 원장 commanded 다 — 허용오차 안의 stats 흔들림은 y* 를 바꾸지 않는다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out_a = os.path.join(td, "a.json")
        assert run(sess, out_a).returncode == 0
        base = json.load(open(out_a))
        assert all(row["action_source"] == "ledger_commanded"
                   for row in base["recovered_rows"])

        # 허용오차(2e-4) 안에서 stats 사본만 흔든다 → 결속은 통과하고 회귀는 불변이어야 한다
        uid = sess["uids"][0]
        rows = list(csv.DictReader(open(sess["stats"][0], newline="")))
        original = next(float(r["offset_y"]) for r in rows
                        if int(r["trial_uid"]) == uid)
        tamper_stats(sess, uid, offset_y=f"{original + 1.5e-4:.6f}")
        out_b = os.path.join(td, "b.json")
        assert run(sess, out_b).returncode == 0, "허용오차 안인데 거부됐다"
        after = json.load(open(out_b))
        for key in ("complete_case", "recovered_all_frames", "recovered_under_limit"):
            assert (base["sensitivity"][key]["y_star_m"]
                    == after["sensitivity"][key]["y_star_m"]), \
                f"{key}: stats 사본이 회귀에 들어가고 있다"


# ──────────────────────────────────────────────────────────── 9 (F3)
def test_missing_row_with_wrong_reason_is_refused():
    """F3 — 결측이라는 사실만으로 truncated 를 붙이면 provenance 를 조작할 수 있다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        target = sess["uids"][MISSING_P_INDICES[0]]
        tamper_stats(sess, target, reason="success")
        out = os.path.join(td, "bad.json")
        r = run(sess, out)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "결측 사유 변조가 통과했다"
        assert "복구 허용 목록에 없다" in msg
        assert not os.path.exists(out)


def test_missing_row_without_over_limit_signature_is_refused():
    """reason 이 맞아도 프레임에 한계초과 종단 서명이 없으면 거부한다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        target = sess["uids"][MISSING_P_INDICES[1]]
        strip_over_limit_tail(sess, target)
        out = os.path.join(td, "bad.json")
        r = run(sess, out)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "종단 서명 없는 행이 복구됐다"
        assert "종단 서명" in msg
        assert not os.path.exists(out)


# ──────────────────────────────────────────────────────────── 10 (강화)
def test_publish_is_atomic_and_unsafe_flag_is_gone():
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out = os.path.join(td, "sidecar", "p.json")
        assert run(sess, out).returncode == 0
        assert os.path.exists(out)
        leftovers = [f for f in os.listdir(os.path.dirname(out))
                     if f.endswith(".tmp")]
        assert leftovers == [], f"임시 파일이 남았다: {leftovers}"

        # 운영 CLI 에서 원본 트리 쓰기 우회 수단이 없어야 한다
        r = run(sess, os.path.join(sess["root"], "p.json"), "--allow-unsafe-out")
        assert r.returncode != 0
        assert "unrecognized arguments" in (r.stdout + r.stderr), \
            "--allow-unsafe-out 우회로가 아직 살아 있다"


# ──────────────────────────────────────────────────────────── 11 (F4)
def test_ledger_final_uid_collision_across_outcomes_is_refused():
    """F4 (Codex `20260831_165147`) — retained 안에서만 uid 유일성을 보면
    검열↔보존 충돌이 통과하고, uid→행 dict 에서 뒤 retained 행이 앞 censored 행을 덮어
    1:1 결속이 조용히 모호해진다. `fit_b_offset.py:149-161` 과 같은 규칙이어야 한다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"), n_censor=2)
        assert run(sess, os.path.join(td, "ok.json")).returncode == 0

        lines = [json.loads(x) for x in open(sess["ledger"]) if x.strip()]
        censored = [r for r in lines
                    if r.get("phase") == "final" and r.get("outcome") != "retained"]
        assert censored, "픽스처에 검열 draw 가 없다"
        victim = int(sess["uids"][-1])          # 뒤쪽 retained uid 와 충돌시킨다
        for row in lines:
            if (row.get("phase") == "final" and row.get("outcome") != "retained"
                    and int(row["trial_uid"]) == int(censored[0]["trial_uid"])):
                row["trial_uid"] = victim
        with open(sess["ledger"], "w") as fh:
            for row in lines:
                fh.write(json.dumps(row) + "\n")

        out = os.path.join(td, "bad.json")
        r = run(sess, out)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "검열↔보존 uid 충돌이 통과했다"
        assert "trial_uid 가 중복됐다" in msg
        assert not os.path.exists(out)


# ──────────────────────────────────────────────────────────── 12 (F5)
def test_duplicate_frame_row_is_refused():
    """F5 — 결측행에만 추가된 frame 은 정상 67행 재현이 잡지 못한다.
    forward `frame_idx_in_phase` 유일성으로 막는다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out_ok = os.path.join(td, "ok.json")
        assert run(sess, out_ok).returncode == 0
        target = sess["uids"][MISSING_P_INDICES[0]]

        # 세션 log 디렉터리 안에 세 번째 CSV 를 만들어 uid 의 마지막 초과 행을 복제한다
        rows = []
        for path in sess["frames"]:
            for row in csv.DictReader(open(path, newline="")):
                if (int(row["episode_id"]) == target and row["phase"] == "forward"
                        and row["used_in_average"] == "1"
                        and abs(float(row["d_lateral_raw"])) > LIMIT):
                    rows.append(row)
        assert rows, "복제할 초과 행이 없다"
        extra_path = os.path.join(os.path.dirname(sess["frames"][0]),
                                  "marker_frames_extra.csv")
        with open(extra_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FRAME_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows[-1:])
        sess["frames"].append(extra_path)

        out = os.path.join(td, "bad.json")
        r = run(sess, out)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "중복 frame 이 통과했다"
        assert "frame_idx_in_phase 가 중복됐다" in msg
        assert not os.path.exists(out)


# ──────────────────────────────────────────────────── 13 (F5 정본 pin, F6)
def test_unpinned_session_requires_explicit_manifest_hash():
    """정본성은 열거가 아니라 **검토된 목록 + hash** 로 정해진다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        man, sha = make_manifest(sess, os.path.join(td, "m.json"))
        r = subprocess.run([PY_BIN, TOOL, "--session-root", sess["root"],
                            "--manifest", man, "--out", os.path.join(td, "o.json")],
                           capture_output=True, text=True)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "pin 없이 통과했다"
        assert "내장 pin 이 없다" in msg and sha in msg
        assert not os.path.exists(os.path.join(td, "o.json"))


def test_input_file_change_without_repin_is_refused():
    """manifest 에 적힌 파일이 바뀌면 hash 불일치로 거부한다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        man, sha = make_manifest(sess, os.path.join(td, "m.json"))
        out = os.path.join(td, "o.json")
        assert run(sess, out, manifest=man, expect=sha,
                   remake_manifest=False).returncode == 0
        # 입력을 바꾸고 manifest 는 그대로 둔다 (파일 내용이 실제로 달라져야 한다)
        before = sha256_of(sess["stats"][0])
        tamper_stats(sess, sess["uids"][0], offset_y="0.4999")
        assert sha256_of(sess["stats"][0]) != before, "픽스처 변조가 무효다"
        r = run(sess, os.path.join(td, "bad.json"), manifest=man, expect=sha,
                remake_manifest=False)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "입력 변조가 통과했다"
        assert "파일 hash 가 manifest 와 다르다" in msg


def test_manifest_edited_to_point_at_alternate_meta_is_refused():
    """세션 안의 다른 meta 로 바꿔치기 — relpath 만 고치면 파일 hash 가 어긋난다.

    Codex `20260831_170643`: limit 0.50 → 0.55 인 `meta_alt.json` 을 넘기면 예전 판은
    "루트 안" 조건만 보고 통과했고 REC72-under y* 가 −29.601 → −28.909 mm 로 움직였다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        alt = os.path.join(sess["root"], "checkpoints", "meta_alt.json")
        json.dump({"total_episodes": R120_N, "total_steps": R120_N,
                   "contract": {"max_d_lateral_m": LIMIT + 0.05}}, open(alt, "w"))
        man, _sha = make_manifest(sess, os.path.join(td, "m.json"))
        doc = json.load(open(man))
        doc["meta"]["relpath"] = os.path.relpath(alt, sess["root"])   # sha 는 그대로
        json.dump(doc, open(man, "w"))
        r = run(sess, os.path.join(td, "bad.json"), manifest=man,
                expect=sha256_of(man), remake_manifest=False)
        msg = r.stdout + r.stderr
        assert r.returncode != 0, "alternate meta 가 통과했다"
        assert "meta 파일 hash 가 manifest 와 다르다" in msg

        # relpath 를 벗어나는 경로도 거부한다
        doc["meta"]["relpath"] = "/etc/passwd"
        json.dump(doc, open(man, "w"))
        r = run(sess, os.path.join(td, "bad2.json"), manifest=man,
                expect=sha256_of(man), remake_manifest=False)
        assert r.returncode != 0
        assert "session root 상대경로가 아니다" in (r.stdout + r.stderr)


def test_extra_session_file_outside_manifest_is_ignored():
    """F5 (Codex `20260831_170643`) — **다음 순번**을 붙인 추가 CSV.

    연속성·유일성 검사로는 구분되지 않는다. manifest 에 없으면 읽지 않는 것이 방어다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        man, sha = make_manifest(sess, os.path.join(td, "m.json"))
        out_a = os.path.join(td, "a.json")
        assert run(sess, out_a, manifest=man, expect=sha,
                   remake_manifest=False).returncode == 0
        before = json.load(open(out_a))

        target = sess["uids"][MISSING_P_INDICES[0]]
        rows = []
        for path in sess["frames"]:
            for row in csv.DictReader(open(path, newline="")):
                if (int(row["episode_id"]) == target and row["phase"] == "forward"
                        and row["used_in_average"] == "1"
                        and abs(float(row["d_lateral_raw"])) > LIMIT):
                    rows.append(row)
        assert rows
        injected = dict(rows[-1])
        # **중복이 아니라 정상 다음 번호**로 만든다 → 구조 검사로는 못 잡는다
        nxt = 1 + max(int(r["frame_idx_in_phase"]) for path in sess["frames"]
                      for r in csv.DictReader(open(path, newline=""))
                      if int(r["episode_id"]) == target and r["phase"] == "forward")
        injected["frame_idx_in_phase"] = nxt
        extra_path = os.path.join(os.path.dirname(sess["frames"][0]),
                                  "marker_frames_extra.csv")
        with open(extra_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FRAME_COLS, extrasaction="ignore")
            w.writeheader()
            w.writerows([injected])

        # manifest 를 그대로 쓰면 추가 파일은 입력이 아니다 → 값이 변하지 않는다
        out_b = os.path.join(td, "b.json")
        assert run(sess, out_b, manifest=man, expect=sha,
                   remake_manifest=False).returncode == 0
        after = json.load(open(out_b))
        assert ([r["bias"] for r in before["recovered_rows"]]
                == [r["bias"] for r in after["recovered_rows"]]), \
            "manifest 밖 추가 CSV 가 복구값을 바꿨다"
        assert (before["sensitivity"]["recovered_all_frames"]["y_star_m"]
                == after["sensitivity"]["recovered_all_frames"]["y_star_m"])
        assert len([f for f in after["provenance"]["input_manifest"]["files"]
                    if f["role"].startswith("frames")]) == len(sess["frames"])

        # manifest 를 다시 만들면 hash 가 바뀌므로 예전 pin 으로는 통과하지 못한다
        man2, sha2 = make_manifest(sess, os.path.join(td, "m2.json"))
        assert sha2 != sha
        r = run(sess, os.path.join(td, "c.json"), manifest=man2, expect=sha,
                remake_manifest=False)
        assert r.returncode != 0
        assert "manifest sha256" in (r.stdout + r.stderr)


def test_sidecar_records_tool_source_hash():
    """F6 — 같은 버전 표기로 다른 구현이 같은 산출물을 만들 수 없게 한다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out = os.path.join(td, "o.json")
        assert run(sess, out).returncode == 0
        rep = json.load(open(out))
        assert rep["tool_source_sha256"] == sha256_of(TOOL), \
            "sidecar 의 tool_source_sha256 이 실제 도구 파일 hash 와 다르다"
        assert rep["tool"].startswith("recover_p_bias/")
        assert rep["tool"] != "recover_p_bias/1.0.0", \
            "material 변경이 있었는데 버전이 그대로다"
        man = rep["provenance"]["input_manifest"]
        assert len(man["sha256"]) == 64 and man["files"]
        assert {f["role"] for f in man["files"]} >= {"ledger", "buffer", "meta"}


# ──────────────────────────────────────────────────── 15 (C1) 재현 명령 재실행
def test_recorded_reproduce_command_actually_reproduces():
    """C1 (Codex `20260831_210720`) — 기록한 명령은 그대로 다시 돌아가야 한다.

    내장 pin 이 없는 세션은 `--expect-manifest-sha256` 이 필수이므로, 명령에 그것이
    빠져 있으면 sidecar 가 약속한 재현 계약이 깨진다.
    """
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out = os.path.join(td, "first", "o.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        r = run(sess, out)
        assert r.returncode == 0, r.stdout + r.stderr
        first = json.load(open(out))

        cmd = first["provenance"]["reproduce_command"].split()
        assert "--expect-manifest-sha256" in cmd, \
            "pin 없는 세션인데 기록된 명령에 expect 인자가 없다"
        # 기록된 명령을 **그대로** 다시 실행한다 (out 만 새 경로로 바꾼다)
        second_out = os.path.join(td, "second", "o.json")
        os.makedirs(os.path.dirname(second_out), exist_ok=True)
        cmd[cmd.index("--out") + 1] = second_out
        r2 = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJ)
        assert r2.returncode == 0, r2.stdout + r2.stderr
        second = json.load(open(second_out))

        assert ([x["bias"] for x in first["recovered_rows"]]
                == [x["bias"] for x in second["recovered_rows"]])
        for key in ("complete_case", "recovered_all_frames", "recovered_under_limit"):
            assert (first["sensitivity"][key]["y_star_m"]
                    == second["sensitivity"][key]["y_star_m"])
        assert (first["provenance"]["input_manifest"]["sha256"]
                == second["provenance"]["input_manifest"]["sha256"])


# ──────────────────────────────────────────────── 16 (C2) 의존 모듈 provenance
def test_sidecar_records_analysis_dependency_and_runtime():
    """C2 — 도구 hash 가 같아도 `offline_selection.py` 가 바뀌면 결과가 바뀐다."""
    with tempfile.TemporaryDirectory() as td:
        sess = build_session(os.path.join(td, "exp"))
        out = os.path.join(td, "o.json")
        assert run(sess, out).returncode == 0
        rep = json.load(open(out))

        deps = rep["analysis_dependency_sha256"]
        assert deps, "분석 의존 모듈 hash 가 없다"
        rel = "payload_rl/payload_rl/offline_selection.py"
        assert rel in deps, f"{rel} hash 가 기록되지 않았다"
        assert deps[rel] == sha256_of(os.path.join(PROJ, rel)), \
            "기록된 의존 모듈 hash 가 실제 파일과 다르다"

        runtime = rep["runtime"]
        assert runtime["python"] and runtime["numpy"]
        assert runtime["python"].split(".")[0] == "3"


# ──────────────────────────────────────────────────────── 17 (C3) CLI 문서
def test_help_text_describes_the_current_cli_only():
    """C3 — `--help` 가 삭제된 인자를 계속 안내하면 안 된다."""
    r = subprocess.run([PY_BIN, TOOL, "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    text = r.stdout
    for gone in ("--ledger", "--buffer", "--stats", "--frames", "--meta",
                 "--allow-unsafe-out"):
        assert gone not in text, f"삭제된 인자가 도움말에 남아 있다: {gone}"
    for present in ("--session-root", "--manifest", "--write-manifest",
                    "--expect-manifest-sha256", "--out"):
        assert present in text, f"현재 인자가 도움말에 없다: {present}"


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))
