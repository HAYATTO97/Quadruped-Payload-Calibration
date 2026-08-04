#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""마커 d_lateral 의 스케일·선형성을 줄자 실측으로 검증한다 (횡 offset 계단 시험).

**왜 이게 필요한가 — 프레임 표준편차는 정확도가 아니다.**
10Hz 프레임을 모아 평균±표준편차를 내면 나오는 건 **정밀도**다. 프레임 간 오차가 독립이
아니어서(같은 태그 자세 모호성·같은 내부 파라미터·같은 조명·같은 태그 평면 기울기)
σ/√N 로 줄지 않고, **계통 오차는 표준편차에 아예 나타나지 않는다.** 태그 크기가 실제와
다르거나 초점거리가 어긋나 있으면 모든 프레임이 같은 비율로 틀리고, 표준편차는 작게 나온다.

**그래서 재야 할 양은 "마커까지 거리" 가 아니라 d_lateral 이다.**
d_lateral 은 기준선 대비 *차이*라서 공통 편향이 상쇄된다. 절대 거리 정확도는 결과 수치에
거의 들어가지 않는다. 대신 **스케일**이 결정적이다 — 스케일이 5% 틀리면 "8.30 → 4.64 cm,
−44%" 라는 개선폭 자체가 5% 잘못 스케일된다. 이 도구가 재는 것이 그 스케일이다.

**방법**: 로봇을 줄자로 잰 알려진 횡 offset 몇 곳(예: 0, ±5, ±10 cm)에 세우고 각 지점에서
프레임을 모아 d_lateral 을 낸 뒤, 줄자값에 대해 회귀한다. **기울기 ≈ 1** 이면 스케일이 맞고,
잔차가 작으면 선형성이 맞다.

**실제 계측 경로를 그대로 쓴다** — `payload_rl.marker_tracker.MarkerReferenceLineTracker` 를
직접 불러 `start_collecting`/`finalize_reference_line`/`get_step_stats` 로 돌린다. d_lateral 을
여기서 다시 구현하면 tracker 의 버그가 이 시험을 그냥 통과한다.

배치 규칙 (틀리면 재는 양이 달라진다)
─────────────────────────────────────
1. **station 0 이 기준선을 정한다.** 기준선은 station 0 의 위치에서 마커를 향하는 직선이고,
   d_lateral 은 그 직선으로부터의 수직거리다.
2. **station 0 을 마커 정면에 놓는다** (`s2_monitor.sh` 기준으로 |yaw| < 3°). 그러면 기준선이
   마커 벽면에 수직이 되어, **벽면과 평행하게 잰 줄자값 = d_lateral** 이 된다. yaw 가 3°
   어긋나도 cos(3°) = 0.9986 이라 0.14% 오차이므로 무시할 수 있다. 크게 틀어져 있으면
   두 양이 갈라지므로 여기서 먼저 맞출 것.
3. **횡 offset 은 벽면과 평행하게, 마커와의 거리는 유지한 채** 옮긴다.
4. **배치 거리(기본 4m)에서 한다.** 세션의 기준선이 4.13m 에서 잡히고 검출률·정밀도가
   거기서 가장 나쁘다. 근접에서 통과해도 4m 에서 떨어질 수 있다.
5. **부호를 정해 두고 일관되게 넣는다.** 부호가 반대면 기울기가 −1 로 나온다 — 이 도구는
   그걸 실패가 아니라 "부호 규약이 뒤집혔다" 로 진단해 준다. 조대 오류는 여기서 잡는 게
   가장 싸다.

사용 (ZED 가 떠 있어야 한다)
    # 계단을 미리 정해 두고 진행 (권장)
    ~/torch_env/bin/python tools/marker_lateral_accuracy.py --stations 0,5,-5,10,-10

    # 매번 줄자값을 직접 입력
    ~/torch_env/bin/python tools/marker_lateral_accuracy.py

    # 하드웨어 없이 계산 경로만 검증
    ~/torch_env/bin/python tools/marker_lateral_accuracy.py --selftest

출력: results/payload_rl/marker_lateral/<타임스탬프>/{frames.csv, stations.csv, summary.txt}
station 하나가 끝날 때마다 즉시 기록한다 — 이 도구는 `estimate_tag_pose` 를 쓰므로
간헐 크래시 경로에 노출돼 있고(근본 수정 없음), 죽어도 앞선 station 은 남아야 한다.
"""
import argparse
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

# sac_calibrator.py:118 과 같은 값 — SDK 가 만드는 rectified 이미지 기준이다
ZED2I = {(1920, 1080): (1133.28, 1133.28, 960.02, 541.67),
         (1280, 720): (551.14, 551.14, 638.00, 359.73)}


def load_tracker_class():
    """MarkerReferenceLineTracker 를 가져오고, 어느 사본을 썼는지 알려준다.

    세션이 실제로 돌리는 것은 install 사본이므로 그쪽을 먼저 시도한다. 소스 트리로
    떨어졌다는 것은 colcon build 를 안 했거나 환경을 source 하지 않았다는 뜻이고,
    그러면 이 시험 결과가 세션에 그대로 적용되지 않는다 — 조용히 넘기지 말고 출력한다.
    """
    try:
        from payload_rl.marker_tracker import MarkerReferenceLineTracker as T
        return T, getattr(sys.modules["payload_rl.marker_tracker"], "__file__", "?")
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(os.path.dirname(here), "payload_rl")
    if src not in sys.path:
        sys.path.insert(0, src)
    from payload_rl.marker_tracker import MarkerReferenceLineTracker as T
    return T, getattr(sys.modules["payload_rl.marker_tracker"], "__file__", "?")


def cam_params(w, h):
    if (w, h) in ZED2I:
        return ZED2I[(w, h)]
    fx, fy, _, _ = ZED2I[(1920, 1080)]
    return fx * w / 1920, fy * h / 1080, w / 2.0, h / 2.0


def to_gray(msg):
    """sensor_msgs/Image → 그레이. marker_probe.to_gray 와 같은 인코딩 지원."""
    import cv2
    enc = msg.encoding
    ch = {"mono8": 1, "bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4}.get(enc)
    if ch is None:
        return None
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    img = buf.reshape(msg.height, msg.step)[:, :msg.width * ch]
    img = img.reshape(msg.height, msg.width, ch)
    if ch == 1:
        return img.reshape(msg.height, msg.width)
    code = {"bgr8": cv2.COLOR_BGR2GRAY, "rgb8": cv2.COLOR_RGB2GRAY,
            "bgra8": cv2.COLOR_BGRA2GRAY, "rgba8": cv2.COLOR_RGBA2GRAY}[enc]
    return cv2.cvtColor(img, code)


# ════════════════════════════════════════════════════════════════
# 회귀 — 이 도구의 결론
# ════════════════════════════════════════════════════════════════

def fit_scale(tape_m, dlat_m):
    """d_lateral 을 줄자값에 대해 OLS 회귀. (slope, intercept_m, r2, resid_sd_m, resid)

    x 는 station 0 의 줄자값을 뺀 상대값이다 — 기준선이 station 0 에서 잡히므로
    d_lateral 도 거기서 0 이고, 두 축의 원점을 맞춰야 절편이 해석 가능해진다.
    """
    if not tape_m:
        return None
    x_all = np.asarray(tape_m, dtype=float) - float(tape_m[0])
    y_all = np.asarray([np.nan if v is None else v for v in dlat_m], dtype=float)
    ok = np.isfinite(x_all) & np.isfinite(y_all)
    x, y = x_all[ok], y_all[ok]
    if len(x) < 3 or np.ptp(x) < 1e-9:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    # 자유도 2 (기울기·절편) 를 뺀 잔차 표준편차
    dof = max(1, len(x) - 2)
    resid_sd = math.sqrt(ss_res / dof)
    return float(slope), float(intercept), r2, resid_sd, resid


def verdict_lines(stations, fit, tol_slope, tol_resid_cm):
    """판정문. 무엇이 통과이고 무엇이 통과가 아닌지 분명히 쓴다."""
    out = []
    if fit is None:
        out.append("[NO-GO] 유효 station 이 3개 미만이거나 줄자값이 전부 같다 — 회귀 불가.")
        return out
    slope, intercept, r2, resid_sd, _ = fit

    # 부호 — 조대 오류. 여기서 잡는 게 가장 싸다.
    if slope < 0:
        out.append(f"[부호] 기울기가 음수다 ({slope:+.4f}). 줄자 부호 규약이 d_lateral 과 "
                   "반대다. 실패가 아니라 규약 문제이므로 부호를 뒤집어 다시 넣거나 "
                   "분석에서 일관되게 뒤집을 것. 크기는 |기울기| 로 판정한다.")

    mag = abs(slope)
    err_pct = (mag - 1.0) * 100.0
    if abs(mag - 1.0) <= tol_slope:
        out.append(f"[GO] 스케일 — |기울기| = {mag:.4f} (오차 {err_pct:+.1f}%), "
                   f"허용 ±{tol_slope * 100:.0f}% 안.")
    else:
        out.append(f"[NO-GO] 스케일 — |기울기| = {mag:.4f} (오차 {err_pct:+.1f}%), "
                   f"허용 ±{tol_slope * 100:.0f}% 밖. 측정된 d_lateral 이 실제보다 "
                   f"{'크다' if mag > 1 else '작다'}. 태그 실측 크기(--marker-size)와 "
                   "카메라 내부 파라미터를 먼저 확인할 것 — 둘 다 스케일에 직접 들어간다.")

    rs_cm = resid_sd * 100.0
    if rs_cm <= tol_resid_cm:
        out.append(f"[GO] 선형성/잡음 — 잔차 sd = {rs_cm:.2f} cm ≤ {tol_resid_cm:.2f} cm, "
                   f"R² = {r2:.4f}.")
    else:
        out.append(f"[주의] 잔차 sd = {rs_cm:.2f} cm > {tol_resid_cm:.2f} cm (R² = {r2:.4f}). "
                   "가려야 할 조건 간 차이가 1~2 cm 급이라 계측 잡음이 신호와 같은 크기다. "
                   "station 별 잔차를 보고 특정 지점 때문인지(배치 오류) 전반적인지"
                   "(계측 한계) 가릴 것.")

    out.append(f"[참고] 절편 = {intercept * 100:+.2f} cm. **독립적인 검증이 아니다** — "
               "기준선이 station 0 에서 잡히므로 그 점은 (0, 0) 에 구조적으로 고정된다. "
               "다른 station 들의 정합에만 반응하는 약한 지표로 읽을 것.")

    # 프레임 sd vs 잔차 sd — 이 도구의 핵심 논지
    fsd = [s["dlat_frame_sd_m"] for s in stations
           if s["dlat_frame_sd_m"] is not None and math.isfinite(s["dlat_frame_sd_m"])]
    n_used = [s["n_used"] for s in stations if s["n_used"]]
    if fsd:
        med_cm = float(np.median(fsd)) * 100.0
        out.append(f"[핵심] station 내 프레임 sd 중앙값 = {med_cm:.2f} cm, "
                   f"station 간 잔차 sd = {rs_cm:.2f} cm.")
        # 프레임 오차가 독립이면 station 평균의 잡음은 프레임 sd/√n 로 줄어든다.
        # 실측과 비교하면 "평균이 실제로 먹혔는지" 가 바로 보인다.
        if n_used:
            n_med = float(np.median(n_used))
            expect_cm = med_cm / math.sqrt(n_med) if n_med > 0 else float("nan")
            out.append(f"  프레임 오차가 독립이라면 {n_med:.0f}프레임 평균의 잡음은 "
                       f"{expect_cm:.2f} cm (= {med_cm:.2f}/√{n_med:.0f}) 여야 한다.")
        if rs_cm > med_cm:
            out.append("  잔차가 프레임 sd 보다 크다 — station 간에 평균으로 지워지지 않는 "
                       "성분이 있다(배치 오차·자세 변화·태그 기울기 등). "
                       "**프레임 sd 를 오차로 보고하면 과소평가다.**")
        else:
            out.append("  잔차가 프레임 sd 보다 작다 — 프레임 오차가 대체로 독립이어서 "
                       "평균이 잡음을 실제로 깎았다. **프레임 sd 를 오차로 보고하면 "
                       "과대평가다.**")
        out.append("  어느 쪽이든 프레임 sd 는 **계통 오차를 못 본다** — 태그 크기나 "
                   "초점거리가 어긋나면 모든 프레임이 같은 비율로 틀리고 sd 는 작게 나온다. "
                   "보고에 쓸 값은 잔차 sd 이고, 스케일은 기울기가 본다.")
    return out


# ════════════════════════════════════════════════════════════════
# 기록
# ════════════════════════════════════════════════════════════════

def _fmt(v, spec, scale=1.0):
    if v is None or not math.isfinite(v):
        return ""
    return format(v * scale, spec)


def write_stations(path, stations):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station_idx", "tape_cm", "dlat_cm", "dlat_frame_sd_cm",
                    "n_attempt", "n_detect", "detect_rate", "n_used_in_avg",
                    "dist_to_marker_m", "forward_m", "is_reference"])
        for i, s in enumerate(stations):
            w.writerow([
                i, f"{s['tape_cm']:.2f}",
                _fmt(s["dlat_m"], ".3f", 100.0),
                _fmt(s["dlat_frame_sd_m"], ".3f", 100.0),
                s["n_attempt"], s["n_detect"],
                f"{s['n_detect'] / s['n_attempt']:.4f}" if s["n_attempt"] else "",
                s["n_used"],
                _fmt(s["dist_m"], ".3f"),
                _fmt(s["forward_m"], ".4f"),
                int(s["is_reference"]),
            ])


def ref_yaw_deg(h0):
    """기준 heading 의 마커 정면 대비 yaw(도). 수직축 회전이므로 x-z 성분만 쓴다.

    부호 규약이 아니라 **크기**가 중요하다 — |yaw| 가 작을 때만 "벽면과 평행하게 잰
    줄자값 = d_lateral" 이 성립한다. 2026-08-04 실측으로 확인한 좌표 규약은
    카메라가 마커 frame 의 z<0 에 있고 forward 가 +z 쪽이다(marker_tracker 주석 참고).
    """
    if h0 is None:
        return float("nan")
    return math.degrees(math.atan2(float(h0[0]), float(h0[2])))


def write_summary(path, stations, fit, a, tracker_src, note="", yaw_deg=None):
    L = []
    L.append("마커 d_lateral 스케일·선형성 검증 — 횡 offset 계단 시험")
    L.append("=" * 70)
    L.append(f"계측 경로: {tracker_src}")
    L.append(f"태그 한 변: {a.marker_size} m   샘플링: {a.hz} Hz   "
             f"station 당 {a.seconds}s   nthreads: {a.nthreads}")
    if yaw_deg is not None and math.isfinite(yaw_deg):
        cos_err = (1.0 - math.cos(math.radians(abs(yaw_deg)))) * 100.0
        flag = "" if abs(yaw_deg) <= 3.0 else "   ⚠ 3° 초과 — 줄자와 d_lateral 이 갈라진다"
        L.append(f"station 0 의 마커 정면 대비 yaw: {yaw_deg:+.2f}°  "
                 f"(줄자 대비 cos 오차 {cos_err:.3f}%){flag}")
    if note:
        L.append(f"비고: {note}")
    L.append("")
    L.append("station 별 결과 (tape = 줄자 실측, dlat = 마커가 낸 값)")
    L.append(f"{'#':>2} {'tape(cm)':>9} {'dlat(cm)':>10} {'프레임sd':>9} "
             f"{'검출률':>7} {'거리(m)':>8} {'잔차(cm)':>9}")

    resid_by_idx = {}
    if fit is not None:
        idx_ok = [i for i, s in enumerate(stations)
                  if s["dlat_m"] is not None and math.isfinite(s["dlat_m"])]
        for i, r in zip(idx_ok, fit[4]):
            resid_by_idx[i] = float(r)

    for i, s in enumerate(stations):
        dl = _fmt(s["dlat_m"], ">10.3f", 100.0) or "     미검출"
        fsd = _fmt(s["dlat_frame_sd_m"], ">9.3f", 100.0) or "        -"
        rate = (s["n_detect"] / s["n_attempt"] * 100.0) if s["n_attempt"] else float("nan")
        dist = _fmt(s["dist_m"], ">8.3f") or "       -"
        res = format(resid_by_idx[i] * 100, ">9.3f") if i in resid_by_idx else "        -"
        L.append(f"{i:>2} {s['tape_cm']:>9.2f} {dl} {fsd} {rate:>6.1f}% {dist} {res}"
                 + ("   ← 기준선" if s["is_reference"] else ""))
    L.append("")

    if fit is not None:
        slope, intercept, r2, resid_sd, _ = fit
        L.append("회귀 (x = 줄자 − 줄자[station 0], y = d_lateral)")
        L.append(f"  기울기   = {slope:+.4f}   (1.0 이면 스케일 정확)")
        L.append(f"  절편     = {intercept * 100:+.3f} cm")
        L.append(f"  R²       = {r2:.5f}")
        L.append(f"  잔차 sd  = {resid_sd * 100:.3f} cm   ← 보고에 쓸 오차 값")
        L.append("")

    L.append("판정")
    for line in verdict_lines(stations, fit, a.tol_slope, a.tol_resid_cm):
        L.append("  " + line)
    L.append("")
    L.append("허용값 근거")
    L.append(f"  기울기 ±{a.tol_slope * 100:.0f}% — 가려야 할 조건 간 차이가 ~4.5 cm(A−B) 급이라")
    L.append("    5% 스케일 오차는 0.2 cm 에 해당하고, 조건 내 잔차 sd(~1.45 cm)보다 작다.")
    L.append(f"  잔차 sd ≤ {a.tol_resid_cm:.2f} cm — B vs C 차이가 0.9~1.8 cm 급이므로 계측")
    L.append("    잡음이 1 cm 를 넘으면 신호와 같은 크기가 되어 검정력을 잡아먹는다.")
    txt = "\n".join(L) + "\n"
    with open(path, "w") as f:
        f.write(txt)
    return txt


# ════════════════════════════════════════════════════════════════
# selftest — 하드웨어 없이 계산 경로를 검증한다
# ════════════════════════════════════════════════════════════════

def synth_pose(x_lat, dist, noise_m=0.0, rng=None):
    """마커를 바라보는 카메라의 (R, t) 를 합성한다.

    좌표 규약은 marker_tracker 와 같다: point_cam = R @ point_marker + t,
    카메라 위치 p = -R.T @ t, 카메라 forward(마커 frame) = R[2, :].
    마커 frame: +x 수평, +y 상방.

    **카메라를 z = −dist 에 둔다** — 2026-08-04 실측이 그렇다 (4.25m 배치에서 기준점
    `(+0.004, +0.383, -4.239)`, forward `(-0.008, +0.014, +0.9999)`). 즉 +z 는 벽 안쪽을
    향하고 카메라는 z<0 에 있다. 예전에 z=+dist 로 두면 거울상이 되어 기울기 부호가
    실기와 반대로 나왔다 — 합성이 실측과 다른 세계를 모델링하면 selftest 가
    "실기에서 +1 이 나온다" 는 틀린 기대를 심는다.
    """
    p = np.array([float(x_lat), 0.0, -float(dist)])
    if noise_m and rng is not None:
        p = p + rng.normal(0.0, noise_m, 3)
    f = -p / np.linalg.norm(p)                    # 마커 원점을 향한다
    up = np.array([0.0, 1.0, 0.0])                # 마커 frame 상방
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)                            # 카메라 down
    R = np.stack([r, d, f], axis=0)               # 행 = 카메라 축들
    t = -R @ p
    return R, t


def _synth_run(T, a, tape_cm_list, dist, noise_m, rng, tape_sign=1.0):
    """합성 pose 로 station 계단을 한 번 돌린다. (stations, fit) 반환.

    tape_sign: 로봇의 **물리 위치** = tape_cm × tape_sign. −1 이면 "줄자 부호 규약이
    d_lateral 과 반대인" 상황을 만든다 — 기록되는 줄자값은 그대로인데 로봇이 반대편에
    서므로 기울기가 −1 로 나와야 한다. 목록만 뒤집으면 물리 위치도 같이 뒤집혀
    기울기가 +1 로 남고, 그건 부호 오류를 재현하지 못한다.
    """
    tr = T()
    tr.reset_for_new_episode(0)
    stations = []
    n_fr = max(3, int(a.hz * a.seconds))
    for i, tape_cm in enumerate(tape_cm_list):
        tr.start_collecting("init" if i == 0 else "step")
        per_frame = []
        for k in range(n_fr):
            R, t = synth_pose(tape_sign * tape_cm / 100.0, dist, noise_m, rng)
            tr.update(R, t, time.time() + k * 0.1)
            if tr.has_reference():
                v = tr.get_current_d_lateral()
                if math.isfinite(v):
                    per_frame.append(v)
        if i == 0:
            if not tr.finalize_reference_line():
                return None, None
            dl, fwd, dist_m, n_used = 0.0, 0.0, float("nan"), n_fr
        else:
            dl, fwd, dist_m, n_used = tr.get_step_stats()
        stations.append(dict(
            tape_cm=float(tape_cm), dlat_m=dl,
            dlat_frame_sd_m=(float(np.std(per_frame, ddof=1)) if len(per_frame) > 1 else None),
            n_attempt=n_fr, n_detect=n_fr, n_used=n_used,
            dist_m=dist_m, forward_m=fwd, is_reference=(i == 0)))
    fit = fit_scale([s["tape_cm"] / 100.0 for s in stations],
                    [s["dlat_m"] for s in stations])
    return stations, fit


def run_selftest(a):
    T, src = load_tracker_class()
    rng = np.random.default_rng(20260804)
    print(f"계측 경로: {src}")
    print("\n[selftest] 합성 pose 로 계산·회귀·판정 경로 검증")
    fails = []

    # 실측 규약(카메라가 마커 frame 의 z<0)에서는 줄자를 +x_marker 방향으로 잡으면
    # 기울기가 −1 로 나온다. **절대 부호는 조작자가 어느 쪽을 "+" 로 잡느냐의 규약이고,
    # 실기 1회로 확정된다.** 그래서 여기서 확인하는 것은 |기울기| = 1 과 부호가 줄자
    # 방향에 따라 뒤집히는지, 그리고 음수일 때 진단이 뜨는지다.
    cases = [
        # 이름, 줄자값(cm), 거리, 잡음, 줄자부호, 기대 기울기, 허용
        ("줄자 +x 방향 0,±5,±10cm @4m",   [0, 5, -5, 10, -10], 4.0, 0.0,   +1.0, -1.0, 1e-9),
        ("줄자 +x 방향 0,±5,±10cm @1.5m", [0, 5, -5, 10, -10], 1.5, 0.0,   +1.0, -1.0, 1e-9),
        ("줄자 +x 방향 단조 0..20cm @4m", [0, 5, 10, 15, 20],  4.0, 0.0,   +1.0, -1.0, 1e-9),
        ("줄자 +x 방향 잡음 3mm @4m",     [0, 5, -5, 10, -10], 4.0, 0.003, +1.0, -1.0, 0.05),
        ("줄자 −x 방향 (부호 뒤집기)",    [0, 5, -5, 10, -10], 4.0, 0.0,   -1.0, +1.0, 1e-9),
    ]
    by_name = {}
    for name, tape, dist, noise, tsign, expect, tol in cases:
        stations, fit = _synth_run(T, a, tape, dist, noise, rng, tape_sign=tsign)
        if fit is None:
            fails.append(f"{name}: 기준선/회귀 실패")
            continue
        slope, intercept, r2, resid_sd, _ = fit
        good = abs(slope - expect) <= tol and abs(abs(slope) - 1.0) <= max(tol, 1e-9)
        print(f"  {'OK  ' if good else 'FAIL'} {name}: 기울기={slope:+.6f} "
              f"(기대 {expect:+.1f}±{tol:g})  절편={intercept * 100:+.4f}cm  "
              f"잔차sd={resid_sd * 100:.4f}cm  R²={r2:.6f}")
        if not good:
            fails.append(f"{name}: 기울기 {slope:+.6f}")
        by_name[name] = (stations, fit)

    # 줄자 방향을 뒤집으면 부호가 뒤집혀야 한다 (규약 무관한 성질)
    a_ = by_name.get("줄자 +x 방향 0,±5,±10cm @4m")
    b_ = by_name.get("줄자 −x 방향 (부호 뒤집기)")
    if a_ and b_:
        if a_[1][0] * b_[1][0] < 0 and abs(abs(a_[1][0]) - abs(b_[1][0])) < 1e-9:
            print("  OK   줄자 방향을 뒤집으면 기울기 부호만 뒤집힌다 (크기 동일)")
        else:
            fails.append("줄자 방향 반전이 부호만 뒤집지 않았다")

    # 기울기가 음수인 쪽에서 부호 진단이 뜨고, 스케일은 |기울기| 로 GO 판정되는지
    neg = a_ if a_ and a_[1][0] < 0 else (b_ if b_ and b_[1][0] < 0 else None)
    if neg:
        v = verdict_lines(neg[0], neg[1], a.tol_slope, a.tol_resid_cm)
        if any("[부호]" in s for s in v):
            print("  OK   기울기 음수일 때 부호 진단 발동")
        else:
            fails.append("부호 진단이 안 나왔다")
        if any("[GO] 스케일" in s for s in v):
            print("  OK   부호가 음수여도 |기울기| 로 스케일은 GO 판정")
        else:
            fails.append("부호 음수 시 |기울기| 판정이 안 됐다")
    else:
        fails.append("음수 기울기 케이스가 없다 — 부호 진단을 시험하지 못했다")
    last = b_ and ("줄자 −x 방향 (부호 뒤집기)", b_[0], b_[1])

    # station 부족·전부 미검출 같은 퇴화 입력
    if fit_scale([0.0, 0.05], [0.0, 0.05]) is not None:
        fails.append("station 2개인데 회귀가 나왔다")
    if fit_scale([0.0, 0.05, 0.10], [0.0, None, float("nan")]) is not None:
        fails.append("유효점 1개인데 회귀가 나왔다")
    if fit_scale([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]) is not None:
        fails.append("줄자값이 전부 같은데 회귀가 나왔다")
    print("  OK   퇴화 입력(station<3, 전부 미검출, 줄자값 동일) 거부")

    # 기록 경로도 태워 본다 — 실기에서 처음 쓰다 죽으면 station 을 잃는다
    if last:
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            write_stations(os.path.join(td, "stations.csv"), last[1])
            txt = write_summary(os.path.join(td, "summary.txt"), last[1], last[2],
                                a, src, note="selftest")
        need = ["기울기", "잔차 sd", "판정", "허용값 근거"]
        if all(k in txt for k in need):
            print("  OK   stations.csv / summary.txt 생성")
        else:
            fails.append("summary 내용 누락")
        # 미검출 station 이 섞여도 기록이 깨지지 않아야 한다
        mixed = list(last[1])
        mixed.insert(2, dict(tape_cm=7.0, dlat_m=float("nan"), dlat_frame_sd_m=None,
                             n_attempt=40, n_detect=0, n_used=0,
                             dist_m=float("nan"), forward_m=float("nan"),
                             is_reference=False))
        fit_mixed = fit_scale([s["tape_cm"] / 100.0 for s in mixed],
                              [s["dlat_m"] for s in mixed])
        with tempfile.TemporaryDirectory() as td:
            write_stations(os.path.join(td, "stations.csv"), mixed)
            write_summary(os.path.join(td, "summary.txt"), mixed, fit_mixed, a, src)
        print("  OK   미검출 station 이 섞여도 기록·회귀 정상")

    print()
    if fails:
        print("selftest 실패:")
        for f_ in fails:
            print("  -", f_)
        return 1
    print("selftest 전부 통과 — d_lateral 계산 경로와 회귀·판정·기록 로직이 맞다.")
    print("(하드웨어 경로 — ZED 구독·AprilTag 검출 — 은 여전히 미검증이다.)")
    return 0


# ════════════════════════════════════════════════════════════════
# 실기
# ════════════════════════════════════════════════════════════════

def run_live(a):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image
    try:
        from pupil_apriltags import Detector as AprilTagDetector
    except ImportError:
        print("pupil_apriltags 가 없다. ~/torch_env 로 실행할 것.", file=sys.stderr)
        return 2

    T, tracker_src = load_tracker_class()
    print(f"계측 경로: {tracker_src}")

    class Sub(Node):
        def __init__(self):
            super().__init__("marker_lateral_accuracy")
            self.latest = None
            self.n_recv = 0
            self.enc_bad = None
            qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                             history=HistoryPolicy.KEEP_LAST, depth=2)
            self.create_subscription(Image, a.topic, self._cb, qos)

        def _cb(self, msg):
            self.n_recv += 1
            self.latest = msg

    rclpy.init()
    node = Sub()
    # 검출기 설정은 sac_calibrator 와 같게 맞춘다 — 다르면 이 판정이 세션에 적용되지 않는다.
    # nthreads 기본 1: 08-03 에 pose 경로 간헐 크래시를 확인했고 완화 목적이다.
    det = AprilTagDetector(families=a.family, nthreads=a.nthreads,
                           quad_decimate=a.quad_decimate,
                           quad_sigma=a.quad_sigma,
                           refine_edges=1,
                           decode_sharpening=a.decode_sharpening)

    print("ZED 이미지 대기...")
    t0 = time.time()
    while node.latest is None and time.time() - t0 < 15.0:
        rclpy.spin_once(node, timeout_sec=0.1)
    if node.latest is None:
        print(f"이미지가 안 온다: {a.topic}  (ZED 가 떠 있는지 확인)", file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 2
    w, h = node.latest.width, node.latest.height
    fx, fy, cx, cy = cam_params(w, h)
    print(f"이미지 {w}x{h}  fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f}")

    outdir = a.outdir or os.path.join(
        "results", "payload_rl", "marker_lateral",
        datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    frames_csv = os.path.join(outdir, "frames.csv")
    stations_csv = os.path.join(outdir, "stations.csv")
    summary_txt = os.path.join(outdir, "summary.txt")
    print(f"출력: {outdir}\n")

    tracker = T()
    tracker.reset_for_new_episode(0)
    stations = []
    ref_yaw = None
    planned = None
    if a.stations:
        planned = [float(s) for s in a.stations.split(",") if s.strip() != ""]

    def collect(tape_cm, is_ref):
        """한 station 에서 --seconds 동안 모은다. 미검출 프레임도 분모에 남긴다."""
        tracker.start_collecting("init" if is_ref else "step")
        n_attempt = n_detect = 0
        per_frame = []
        period = 1.0 / a.hz
        t_start = time.time()
        t_end = t_start + a.seconds
        t_next = t_start
        while time.time() < t_end:
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.time()
            if now < t_next:
                continue
            t_next = now + period
            msg = node.latest
            if msg is None:
                continue
            g = to_gray(msg)
            if g is None:
                node.enc_bad = msg.encoding
                continue
            n_attempt += 1
            dets = det.detect(g, estimate_tag_pose=True,
                              camera_params=(fx, fy, cx, cy),
                              tag_size=a.marker_size)
            d = None
            if dets:
                # 여러 개면 가장 가까운 것 — 세션도 단일 태그를 본다
                d = min(dets, key=lambda z: float(np.linalg.norm(z.pose_t)))
            if d is None or d.pose_R is None:
                tracker.note_missed_detection(now)
            else:
                n_detect += 1
                tracker.update(d.pose_R, d.pose_t, now)
                if tracker.has_reference():
                    v = tracker.get_current_d_lateral()
                    if math.isfinite(v):
                        per_frame.append(v)
            print(f"\r  수집 {now - t_start:4.1f}/{a.seconds:.1f}s  "
                  f"검출 {n_detect}/{n_attempt}", end="", flush=True)
        print()

        if is_ref:
            if not tracker.finalize_reference_line():
                return None, n_attempt, n_detect
            dl, fwd, dist_m, n_used = 0.0, 0.0, float("nan"), n_detect
        else:
            dl, fwd, dist_m, n_used = tracker.get_step_stats()
        return (dict(tape_cm=float(tape_cm), dlat_m=dl,
                     dlat_frame_sd_m=(float(np.std(per_frame, ddof=1))
                                      if len(per_frame) > 1 else None),
                     n_attempt=n_attempt, n_detect=n_detect, n_used=n_used,
                     dist_m=dist_m, forward_m=fwd, is_reference=is_ref),
                n_attempt, n_detect)

    try:
        idx = 0
        while True:
            role = "기준선" if idx == 0 else "측정"
            if planned is not None:
                if idx >= len(planned):
                    break
                tape_cm = planned[idx]
                ans = input(f"[station {idx}] {role} — 줄자 {tape_cm:+.1f} cm 위치에 "
                            f"세우고 Enter (q=종료): ").strip().lower()
                if ans == "q":
                    break
            else:
                ans = input(f"[station {idx}] {role} — 줄자 실측 횡 offset(cm, 부호 포함) "
                            f"입력 후 Enter (빈칸=종료): ").strip()
                if ans == "":
                    break
                try:
                    tape_cm = float(ans)
                except ValueError:
                    print("  숫자를 넣어라 (예: -5.0)")
                    continue

            st, n_att, n_det = collect(tape_cm, is_ref=(idx == 0))
            if st is None:
                print(f"  기준선 확정 실패 — 검출 {n_det}/{n_att}. 마커가 보이는지 확인하고 "
                      "이 station 을 다시 한다.")
                continue
            if idx == 0:
                _p0, _h0 = tracker.get_reference()
                yaw = ref_yaw = ref_yaw_deg(_h0)
                cos_err = (1.0 - math.cos(math.radians(abs(yaw)))) * 100.0
                print(f"  마커 정면 대비 yaw = {yaw:+.2f}°  "
                      f"(줄자 대비 cos 오차 {cos_err:.3f}%)")
                if abs(yaw) > 3.0:
                    print("  ⚠ |yaw| > 3° — 기준선이 벽면에 수직이 아니다. 벽면과 평행하게 "
                          "잰 줄자값이 d_lateral 과 갈라진다. station 0 자세를 먼저 맞출 것.")
            rate = n_det / n_att if n_att else 0.0
            if st["dlat_m"] is None or not math.isfinite(st["dlat_m"]):
                print(f"  d_lateral 산출 실패 (검출률 {rate * 100:.1f}%)")
            else:
                print(f"  tape {tape_cm:+.2f} cm → d_lateral {st['dlat_m'] * 100:+.3f} cm "
                      f"(검출률 {rate * 100:.1f}%, 거리 {st['dist_m']:.2f} m)")
            if rate < a.min_detect_rate:
                print(f"  ⚠ 검출률이 {a.min_detect_rate * 100:.0f}% 미만이다 — "
                      "이 station 값은 표본이 얇다.")
            stations.append(st)
            idx += 1

            # station 마다 즉시 기록 — pose 경로 크래시로 앞선 station 을 잃지 않는다
            tracker.flush_frame_log(frames_csv, append=True)
            write_stations(stations_csv, stations)
            write_summary(summary_txt, stations,
                          fit_scale([s["tape_cm"] / 100.0 for s in stations],
                                    [s["dlat_m"] for s in stations]),
                          a, tracker_src, note="진행 중 (station 마다 갱신)",
                          yaw_deg=ref_yaw)
    except (KeyboardInterrupt, EOFError):
        print("\n중단 — 여기까지 기록한다.")
    finally:
        tracker.flush_frame_log(frames_csv, append=True)
        node.destroy_node()
        rclpy.shutdown()

    if node.enc_bad:
        print(f"경고: 처리 못한 인코딩 {node.enc_bad}")

    fit = fit_scale([s["tape_cm"] / 100.0 for s in stations],
                    [s["dlat_m"] for s in stations])
    write_stations(stations_csv, stations)
    txt = write_summary(summary_txt, stations, fit, a, tracker_src, yaw_deg=ref_yaw)
    print()
    print(txt)
    print(f"저장: {outdir}")

    if fit is None:
        print(f"station {len(stations)}개 — 회귀에 유효 station 3개 이상이 필요하다.")
        return 1
    return 0 if abs(abs(fit[0]) - 1.0) <= a.tol_slope else 1


def main():
    ap = argparse.ArgumentParser(
        description="마커 d_lateral 스케일·선형성 검증 (횡 offset 계단 시험)")
    ap.add_argument("--stations", default=None,
                    help="줄자값(cm) 목록, 쉼표 구분. 첫 값이 기준선. 예: 0,5,-5,10,-10")
    ap.add_argument("--seconds", type=float, default=4.0,
                    help="station 당 수집 시간(s). 기본 4.0 = ss_ref_refresh_sec 와 같다")
    ap.add_argument("--hz", type=float, default=10.0,
                    help="샘플링 Hz. 기본 10 = marker_detect_hz")
    ap.add_argument("--topic", default="/zed/zed_node/rgb/image_rect_color")
    ap.add_argument("--marker-size", type=float, default=0.50,
                    help="태그 한 변(m). 스케일에 직접 들어가므로 줄자로 확인할 것")
    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--quad-sigma", type=float, default=0.8)
    ap.add_argument("--decode-sharpening", type=float, default=0.5)
    ap.add_argument("--quad-decimate", type=float, default=1.0)
    ap.add_argument("--nthreads", type=int, default=1,
                    help="AprilTag 스레드. 기본 1 (pose 경로 간헐 크래시 완화)")
    ap.add_argument("--tol-slope", type=float, default=0.05,
                    help="기울기 허용 오차 (0.05 = ±5%%)")
    ap.add_argument("--tol-resid-cm", type=float, default=1.0,
                    help="잔차 sd 허용 상한(cm)")
    ap.add_argument("--min-detect-rate", type=float, default=0.5,
                    help="station 별 검출률 경고 임계")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--selftest", action="store_true",
                    help="하드웨어 없이 계산·회귀·판정 경로만 검증")
    a = ap.parse_args()

    if a.selftest:
        return run_selftest(a)
    return run_live(a)


if __name__ == "__main__":
    sys.exit(main())
