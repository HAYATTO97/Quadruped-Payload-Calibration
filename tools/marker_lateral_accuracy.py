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

**거리도 같이 재면 스케일 검사가 더 예민해진다.** 태그 크기 오차는 횡과 거리를 같은
비율로 스케일하는데 레버가 4m 대 10cm 로 40배 길고, 거리는 원점이 실재해서 **station
하나로도 비(ratio)로 스케일이 나온다**(횡은 기울기를 재려면 레버가 필요하다).
5% 오차가 횡 10cm 에서는 0.5cm 지만 거리 4m 에서는 20cm 다. 줄자 거리를 하나도 안 넣으면
거리 섹션은 통째로 생략된다.

줄자 거리는 기본적으로 **수평(바닥) 거리**로 본다. 카메라가 마커 중심보다 높으면 3D 거리가
그만큼 길다(실측 예 0.38m 높이차 → 1.7cm, 0.4%). 직선으로 쟀으면 `--tape-dist-3d`.

사용 (ZED 가 떠 있어야 한다)
    # 매번 줄자값을 직접 입력 — 권장. 실제로 세운 위치를 그대로 넣는다
    ~/torch_env/bin/python tools/marker_lateral_accuracy.py
    #   프롬프트: '횡cm [거리m]'   예)  -5.0 4.26   /  거리 생략하면  -5.0

    # 계단을 미리 정해 두고 진행
    ~/torch_env/bin/python tools/marker_lateral_accuracy.py --stations 0:4.25,5:4.26,-5:4.26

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

def fit_linear(x_in, y_in):
    """y 를 x 에 OLS 회귀. (slope, intercept, r2, resid_sd, resid, mask) 또는 None.

    mask 는 유효점 위치 — 잔차를 원래 station 순서에 되돌려 붙이는 데 쓴다.
    """
    x_all = np.asarray([np.nan if v is None else v for v in x_in], dtype=float)
    y_all = np.asarray([np.nan if v is None else v for v in y_in], dtype=float)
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
    return float(slope), float(intercept), r2, resid_sd, resid, ok


def fit_scale(tape_m, dlat_m):
    """d_lateral 을 줄자 횡값에 대해 OLS 회귀. (slope, intercept_m, r2, resid_sd_m, resid)

    x 는 station 0 의 줄자값을 뺀 상대값이다 — 기준선이 station 0 에서 잡히므로
    d_lateral 도 거기서 0 이고, 두 축의 원점을 맞춰야 절편이 해석 가능해진다.
    """
    if not tape_m or tape_m[0] is None or not math.isfinite(float(tape_m[0])):
        return None
    base = float(tape_m[0])
    rel = [None if v is None or not math.isfinite(float(v)) else float(v) - base
           for v in tape_m]
    r = fit_linear(rel, dlat_m)
    return None if r is None else r[:5]


def slope_stderr(x_vals, resid_sd):
    """OLS 기울기의 표준오차 = resid_sd / sqrt(Σ(x-x̄)²).

    **레버가 짧으면 기울기를 못 잰다.** 예: 잔차 0.5cm 로 0,±5,±10cm 만 쓰면 SE ≈ 3.2% 라
    허용 ±5% 에 아깝게 걸치고, ±20 까지 넣으면 1.5% 로 떨어진다. 거리 채널은 모든 station 이
    같은 거리면 x 산포가 거의 0 이라 SE 가 폭발한다 — 그때 기울기는 잡음을 적합한 값이고
    비(ratio)만 유효하다. 이 값을 출력해야 그 구분이 보인다.
    """
    x = np.asarray([v for v in x_vals if v is not None and math.isfinite(v)], dtype=float)
    if len(x) < 3:
        return float("nan")
    sxx = float(np.sum((x - x.mean()) ** 2))
    if sxx < 1e-18:
        return float("inf")
    return float(resid_sd / math.sqrt(sxx))


def tape_lat_rel_cm(stations):
    """줄자 횡값을 station 0 기준 상대값으로 (cm). d_lateral 과 비교 가능한 양이다."""
    if not stations:
        return []
    base = stations[0]["tape_lat_cm"]
    return [s["tape_lat_cm"] - base for s in stations]


def horiz_dist_m(p0_full, h0_full, d_lat, fwd):
    """station 의 마커까지 **수평(x-z 평면) 거리**. get_step_stats 의 dist 는 3D 다.

    줄자를 바닥으로 재면 수평 거리를 재게 되는데, 카메라가 마커 중심보다 높이 있으면
    3D 거리가 그만큼 길다 (실측 예: 높이차 0.38m, 3D 4.256m vs 수평 4.239m → 1.7cm, 0.4%).
    5% 스케일 검사에서 0.4% 는 작지만 공짜로 지울 수 있는 항이라 분리해 둔다.

    d_lateral = cross2d(h0, v), forward = dot(h0, v) 이므로 v = fwd·h0 + d_lat·n,
    n = (-h0_z, h0_x) (cross2d(h0, n) = 1). p_xz = p0_xz + v.
    """
    if p0_full is None or h0_full is None:
        return float("nan")
    if not (math.isfinite(d_lat) and math.isfinite(fwd)):
        return float("nan")
    p0 = np.array([float(p0_full[0]), float(p0_full[2])])
    h0 = np.array([float(h0_full[0]), float(h0_full[2])])
    n = np.linalg.norm(h0)
    if n < 1e-9:
        return float("nan")
    h0 = h0 / n
    perp = np.array([-h0[1], h0[0]])
    p = p0 + fwd * h0 + d_lat * perp
    return float(np.linalg.norm(p))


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


def marker_dist_of(s, use_3d):
    """마커측 거리. 필드가 없으면 NaN — 기록 경로가 station 을 잃고 죽지 않게 한다."""
    v = s.get("dist_m") if use_3d else s.get("horiz_dist_m")
    return float("nan") if v is None else v


def distance_lines(stations, a):
    """거리 비교. 줄자 거리를 하나도 안 넣었으면 빈 리스트 — 섹션을 통째로 생략한다.

    **거리가 횡보다 예민한 스케일 검사다.** 태그 크기 오차는 횡과 거리를 같은 비율로
    스케일하는데, 거리는 4m 라 레버가 40배 길다 — 5% 오차가 횡 10cm 에서 0.5cm 인 반면
    거리 4m 에서는 20cm 다. 게다가 거리는 원점이 실재하므로 **단일 station 으로도
    비(ratio)로 스케일이 나온다** (횡은 기울기를 재려면 레버가 필요하다).
    """
    have = [s for s in stations
            if s.get("tape_dist_m") is not None
            and math.isfinite(s["tape_dist_m"]) and s["tape_dist_m"] > 1e-6
            and math.isfinite(marker_dist_of(s, a.tape_dist_3d))]
    if not have:
        return []

    which = "3D" if a.tape_dist_3d else "수평(x-z)"
    out = [f"거리 비교 (줄자 {len(have)}/{len(stations)} station 입력, 마커측은 {which} 거리)"]
    out.append(f"{'#':>2} {'줄자(m)':>9} {'마커(m)':>9} {'차이(cm)':>9} {'비':>8}")
    ratios = []
    for i, s in enumerate(stations):
        if s not in have:
            continue
        md = marker_dist_of(s, a.tape_dist_3d)
        td = s["tape_dist_m"]
        ratios.append(md / td)
        out.append(f"{i:>2} {td:>9.3f} {md:>9.3f} {(md - td) * 100:>9.2f} "
                   f"{md / td:>8.4f}")
    med = float(np.median(ratios))
    out.append("")
    out.append(f"  스케일 비 중앙값 = {med:.4f}  (오차 {(med - 1.0) * 100:+.2f}%)  "
               f"n = {len(ratios)}")
    if abs(med - 1.0) <= a.tol_slope:
        out.append(f"  [GO] 거리 스케일 — 허용 ±{a.tol_slope * 100:.0f}% 안.")
    else:
        implied = a.marker_size / med
        out.append(f"  [NO-GO] 거리 스케일 — 허용 ±{a.tol_slope * 100:.0f}% 밖. "
                   f"마커 거리가 줄자보다 {'멀다' if med > 1 else '가깝다'}. "
                   f"태그 크기가 {a.marker_size} m 가 아니라 {implied:.4f} m 라면 이 비가 "
                   f"설명된다 — 줄자로 태그 변을 다시 잴 것.")
    if len(ratios) >= 2:
        spread = (max(ratios) - min(ratios)) * 100
        out.append(f"  station 간 비 산포 = {spread:.2f}%p "
                   f"(거리에 따라 변하면 초점거리·왜곡 쪽, 일정하면 태그 크기 쪽이다)")

    # 거리 채널의 회귀도 낸다 (≥3 station). 비와 달리 절편을 분리해 준다.
    fit = fit_linear([s["tape_dist_m"] for s in stations],
                     [marker_dist_of(s, a.tape_dist_3d) for s in stations])
    if fit is None:
        out.append("  회귀는 유효 station 3개 이상 + 거리 변화가 있어야 나온다 "
                   "(같은 거리만 재면 비만 유효하다).")
        return out
    sl, ic, r2, rsd, _, ok = fit
    xs = [s["tape_dist_m"] for s, k in zip(stations, ok) if k]
    se = slope_stderr(xs, rsd)
    rng_m = (max(xs) - min(xs)) if xs else 0.0
    if math.isfinite(se) and se <= a.tol_slope:
        out.append(f"  회귀: 기울기 {sl:+.4f} ± {se:.4f}  절편 {ic * 100:+.2f} cm  "
                   f"R² {r2:.5f}  잔차 sd {rsd * 100:.2f} cm")
        out.append("    (절편은 기준점 정의 차이 — 줄자를 카메라 렌즈면이 아닌 곳에서 "
                   "재면 여기 상수로 나타난다. 스케일 판정은 기울기로 본다.)")
    else:
        out.append(f"  회귀는 생략한다 — 줄자 거리 범위가 {rng_m * 100:.1f} cm 뿐이라 "
                   f"기울기 표준오차가 {'무한' if not math.isfinite(se) else format(se * 100, '.0f') + '%'} 다. "
                   f"이 범위에서 나온 기울기·절편은 잡음을 적합한 값이므로 스케일 추정치로 "
                   f"읽으면 안 된다. **비(ratio) 가 유효한 추정치다.**")
        out.append(f"    거리 회귀까지 원하면 배치 거리를 크게 바꿔(예 1.5m / 3m / 4.5m) "
                   f"몇 점 더 재야 한다 — 그러면 스케일과 절편을 분리할 수 있다.")
    return out


# ════════════════════════════════════════════════════════════════
# 기록
# ════════════════════════════════════════════════════════════════

def _fmt(v, spec, scale=1.0):
    if v is None or not math.isfinite(v):
        return ""
    return format(v * scale, spec)


def write_stations(path, stations, fit=None, use_3d=False):
    """줄자 실측과 마커 계산값을 나란히 저장한다.

    lat_diff_cm 은 마커 − 줄자(상대) 이고, 부호 규약이 뒤집혀 있으면(기울기 음수)
    줄자 쪽에 부호를 맞춘 뒤 뺀다 — 그러지 않으면 차이가 2배로 보인다.
    어떤 부호를 썼는지 tape_sign_used 컬럼에 남긴다.
    """
    import csv
    sign = -1.0 if (fit is not None and fit[0] < 0) else 1.0
    rel = tape_lat_rel_cm(stations)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["station_idx",
                    "tape_lat_cm", "tape_lat_rel_cm", "marker_lat_cm", "lat_diff_cm",
                    "tape_sign_used",
                    "tape_dist_m", "marker_dist_3d_m", "marker_dist_horiz_m",
                    "dist_diff_cm", "dist_ratio",
                    "marker_lat_frame_sd_cm",
                    "n_attempt", "n_detect", "detect_rate", "n_used_in_avg",
                    "forward_m", "is_reference"])
        for i, s in enumerate(stations):
            ml = s["dlat_m"]
            lat_diff = ""
            if ml is not None and math.isfinite(ml):
                lat_diff = f"{ml * 100 - sign * rel[i]:.3f}"
            td = s.get("tape_dist_m")
            md = marker_dist_of(s, use_3d)
            dist_diff = dist_ratio = ""
            if td is not None and math.isfinite(td) and td > 1e-6 and math.isfinite(md):
                dist_diff = f"{(md - td) * 100:.2f}"
                dist_ratio = f"{md / td:.5f}"
            w.writerow([
                i,
                f"{s['tape_lat_cm']:.2f}", f"{rel[i]:.2f}",
                _fmt(ml, ".3f", 100.0), lat_diff,
                f"{sign:+.0f}",
                "" if td is None else f"{td:.3f}",
                _fmt(s["dist_m"], ".3f"), _fmt(s["horiz_dist_m"], ".3f"),
                dist_diff, dist_ratio,
                _fmt(s["dlat_frame_sd_m"], ".3f", 100.0),
                s["n_attempt"], s["n_detect"],
                f"{s['n_detect'] / s['n_attempt']:.4f}" if s["n_attempt"] else "",
                s["n_used"],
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
    sign = -1.0 if (fit is not None and fit[0] < 0) else 1.0
    rel = tape_lat_rel_cm(stations)
    L.append("횡 — 줄자 실측 vs 마커 계산 (station 0 기준 상대값으로 비교한다)")
    if sign < 0:
        L.append("  * 기울기가 음수라 줄자 부호를 뒤집어(×−1) 차이를 냈다 — "
                 "안 뒤집으면 차이가 2배로 보인다.")
    L.append(f"{'#':>2} {'줄자(cm)':>9} {'줄자상대':>9} {'마커(cm)':>10} "
             f"{'차이(cm)':>9} {'프레임sd':>9} {'검출률':>7} {'적합잔차':>9}")

    resid_by_idx = {}
    if fit is not None:
        idx_ok = [i for i, s in enumerate(stations)
                  if s["dlat_m"] is not None and math.isfinite(s["dlat_m"])]
        for i, r in zip(idx_ok, fit[4]):
            resid_by_idx[i] = float(r)

    for i, s in enumerate(stations):
        ml = s["dlat_m"]
        dl = _fmt(ml, ">10.3f", 100.0) or "     미검출"
        diff = ("        -" if ml is None or not math.isfinite(ml)
                else format(ml * 100 - sign * rel[i], ">9.3f"))
        fsd = _fmt(s["dlat_frame_sd_m"], ">9.3f", 100.0) or "        -"
        rate = (s["n_detect"] / s["n_attempt"] * 100.0) if s["n_attempt"] else float("nan")
        res = format(resid_by_idx[i] * 100, ">9.3f") if i in resid_by_idx else "        -"
        L.append(f"{i:>2} {s['tape_lat_cm']:>9.2f} {rel[i]:>9.2f} {dl} {diff} "
                 f"{fsd} {rate:>6.1f}% {res}"
                 + ("   ← 기준선" if s["is_reference"] else ""))
    L.append("")
    dl_lines = distance_lines(stations, a)
    if dl_lines:
        L.extend(dl_lines)
        L.append("")
    else:
        L.append("거리 비교: 줄자 거리를 입력하지 않아 생략했다.")
        L.append("  (거리는 횡보다 예민한 스케일 검사다 — 태그 크기 오차는 둘을 같은 비율로")
        L.append("   스케일하는데 레버가 4m 대 10cm 로 40배 길고, 원점이 실재해서 station")
        L.append("   하나로도 비(ratio)가 나온다. 다음 실행 때 넣으면 공짜로 얻는다.)")
        L.append("")

    if fit is not None:
        slope, intercept, r2, resid_sd, _ = fit
        rel_m = [None if not math.isfinite(v) else v / 100.0 for v in rel]
        se = slope_stderr([rm for rm, st_ in zip(rel_m, stations)
                           if st_["dlat_m"] is not None and math.isfinite(st_["dlat_m"])],
                          resid_sd)
        L.append("회귀 (x = 줄자 − 줄자[station 0], y = d_lateral)")
        L.append(f"  기울기   = {slope:+.4f} ± {se:.4f}   (1.0 이면 스케일 정확)")
        if math.isfinite(se):
            if se > a.tol_slope:
                L.append(f"    ⚠ 표준오차 {se * 100:.1f}% 가 허용 ±{a.tol_slope * 100:.0f}% "
                         f"보다 크다 — 이 데이터로는 스케일을 판정할 검정력이 없다. "
                         f"횡 offset 폭을 넓히거나 station 을 늘릴 것.")
            elif se > a.tol_slope / 2:
                L.append(f"    표준오차 {se * 100:.1f}% — 허용 폭의 절반을 넘는다. "
                         f"±20cm 까지 넣으면 눈에 띄게 좁아진다.")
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
    p0f = h0f = None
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
            p0f, h0f = tr.get_reference()
            # 기준 station 의 거리는 기준점 자체다 — get_step_stats 를 안 거치므로 직접 낸다
            dl, fwd, n_used = 0.0, 0.0, n_fr
            dist_m = float(np.linalg.norm(p0f))
            hd = float(np.linalg.norm([p0f[0], p0f[2]]))
        else:
            dl, fwd, dist_m, n_used = tr.get_step_stats()
            hd = horiz_dist_m(p0f, h0f, dl, fwd)
        # 합성에서는 y=0 이라 참 거리 = sqrt(x²+dist²). 줄자가 정확한 경우를 흉내낸다.
        true_d = math.sqrt((tape_sign * tape_cm / 100.0) ** 2 + dist ** 2)
        stations.append(dict(
            tape_lat_cm=float(tape_cm), tape_dist_m=true_d, dlat_m=dl,
            dlat_frame_sd_m=(float(np.std(per_frame, ddof=1)) if len(per_frame) > 1 else None),
            n_attempt=n_fr, n_detect=n_fr, n_used=n_used,
            dist_m=dist_m, horiz_dist_m=hd, forward_m=fwd, is_reference=(i == 0)))
    fit = fit_scale([s["tape_lat_cm"] / 100.0 for s in stations],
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
            write_stations(os.path.join(td, "stations.csv"), last[1], last[2], a.tape_dist_3d)
            txt = write_summary(os.path.join(td, "summary.txt"), last[1], last[2],
                                a, src, note="selftest")
        need = ["기울기", "잔차 sd", "판정", "허용값 근거"]
        if all(k in txt for k in need):
            print("  OK   stations.csv / summary.txt 생성")
        else:
            fails.append("summary 내용 누락")
        # 미검출 station 이 섞여도 기록이 깨지지 않아야 한다
        mixed = list(last[1])
        mixed.insert(2, dict(tape_lat_cm=7.0, tape_dist_m=None, dlat_m=float("nan"),
                             dlat_frame_sd_m=None,
                             n_attempt=40, n_detect=0, n_used=0,
                             dist_m=float("nan"), horiz_dist_m=float("nan"),
                             forward_m=float("nan"), is_reference=False))
        fit_mixed = fit_scale([s["tape_lat_cm"] / 100.0 for s in mixed],
                              [s["dlat_m"] for s in mixed])
        with tempfile.TemporaryDirectory() as td:
            write_stations(os.path.join(td, "stations.csv"), mixed, fit_mixed, a.tape_dist_3d)
            write_summary(os.path.join(td, "summary.txt"), mixed, fit_mixed, a, src)
        print("  OK   미검출 station 이 섞여도 기록·회귀 정상")

    # 거리 섹션: 넣으면 비 ≈ 1, 하나도 안 넣으면 통째로 생략돼야 한다
    if last:
        dl = distance_lines(last[1], a)
        if not dl:
            fails.append("줄자 거리를 넣었는데 거리 섹션이 안 나왔다")
        else:
            import re as _re
            m = _re.search(r"스케일 비 중앙값 = ([0-9.]+)", "\n".join(dl))
            if m and abs(float(m.group(1)) - 1.0) < 1e-4:
                print(f"  OK   거리 섹션 — 스케일 비 {m.group(1)} (합성 참값 대비)")
            else:
                fails.append(f"거리 스케일 비가 1 이 아니다: {dl}")
        none_dist = [dict(st, tape_dist_m=None) for st in last[1]]
        if distance_lines(none_dist, a):
            fails.append("줄자 거리가 없는데 거리 섹션이 나왔다")
        else:
            print("  OK   줄자 거리 미입력 시 거리 섹션 생략")
        # 요약에 두 값이 나란히 들어가는지
        import tempfile as _tf
        with _tf.TemporaryDirectory() as td2:
            t2 = write_summary(os.path.join(td2, "s.txt"), last[1], last[2], a, src)
        for key in ("줄자(cm)", "마커(cm)", "차이(cm)", "거리 비교"):
            if key not in t2:
                fails.append(f"요약에 '{key}' 컬럼이 없다")
        if all(k in t2 for k in ("줄자(cm)", "마커(cm)", "차이(cm)", "거리 비교")):
            print("  OK   요약에 줄자·마커·차이·거리 비교가 함께 들어간다")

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
    p0f = h0f = None
    planned = None
    if a.stations:
        # "횡[:거리]" 형식. 예: "0,5,-5"  또는  "0:4.25,5:4.26,-5:4.26"
        planned = []
        for tok in a.stations.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" in tok:
                lat_s, dist_s = tok.split(":", 1)
                planned.append((float(lat_s), float(dist_s)))
            else:
                planned.append((float(tok), None))

    def parse_station_input(ans):
        """'횡' 또는 '횡 거리' 를 받는다. 횡은 cm, 거리는 m. 거리는 생략 가능."""
        parts = ans.replace(",", " ").split()
        lat = float(parts[0])
        dist = None
        if len(parts) >= 2:
            dist = float(parts[1])
            if dist <= 0:
                raise ValueError("거리는 양수여야 한다")
        return lat, dist

    def collect(tape_cm, tape_dist, is_ref):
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

        nonlocal p0f, h0f
        if is_ref:
            if not tracker.finalize_reference_line():
                return None, n_attempt, n_detect
            p0f, h0f = tracker.get_reference()
            # 기준 station 의 거리는 기준점 자체다 — get_step_stats 를 안 거치므로 직접 낸다.
            # 예전에는 NaN 으로 뒀는데, 거리 스케일 검사에서 가장 쓸모 있는 점이 여기다.
            dl, fwd, n_used = 0.0, 0.0, n_detect
            dist_m = float(np.linalg.norm(p0f))
            hd = float(np.linalg.norm([p0f[0], p0f[2]]))
        else:
            dl, fwd, dist_m, n_used = tracker.get_step_stats()
            hd = horiz_dist_m(p0f, h0f, dl, fwd)
        return (dict(tape_lat_cm=float(tape_cm),
                     tape_dist_m=(None if tape_dist is None else float(tape_dist)),
                     dlat_m=dl,
                     dlat_frame_sd_m=(float(np.std(per_frame, ddof=1))
                                      if len(per_frame) > 1 else None),
                     n_attempt=n_attempt, n_detect=n_detect, n_used=n_used,
                     dist_m=dist_m, horiz_dist_m=hd, forward_m=fwd,
                     is_reference=is_ref),
                n_attempt, n_detect)

    try:
        idx = 0
        while True:
            role = "기준선" if idx == 0 else "측정"
            if planned is not None:
                if idx >= len(planned):
                    break
                tape_cm, tape_dist = planned[idx]
                dtxt = "" if tape_dist is None else f", 거리 {tape_dist:.2f} m"
                ans = input(f"[station {idx}] {role} — 줄자 {tape_cm:+.1f} cm{dtxt} "
                            f"위치에 세우고 Enter (q=종료): ").strip().lower()
                if ans == "q":
                    break
            else:
                ans = input(f"[station {idx}] {role} — '횡cm [거리m]' 입력 후 Enter "
                            f"(거리 생략 가능, 빈칸=종료): ").strip()
                if ans == "":
                    break
                try:
                    tape_cm, tape_dist = parse_station_input(ans)
                except (ValueError, IndexError):
                    print("  형식: 횡cm [거리m]   예) -5.0   /   -5.0 4.26")
                    continue

            st, n_att, n_det = collect(tape_cm, tape_dist, is_ref=(idx == 0))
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
                rel_now = tape_cm - stations[0]["tape_lat_cm"] if stations else 0.0
                print(f"  횡: 줄자 {tape_cm:+.2f} cm (상대 {rel_now:+.2f}) "
                      f"→ 마커 {st['dlat_m'] * 100:+.3f} cm    검출률 {rate * 100:.1f}%")
                md = marker_dist_of(st, a.tape_dist_3d)
                if st["tape_dist_m"] is not None and math.isfinite(md):
                    print(f"  거리: 줄자 {st['tape_dist_m']:.3f} m → 마커 {md:.3f} m "
                          f"(차이 {(md - st['tape_dist_m']) * 100:+.2f} cm, "
                          f"비 {md / st['tape_dist_m']:.4f})")
                else:
                    print(f"  거리: 마커 {st['dist_m']:.3f} m (3D) / "
                          f"{st['horiz_dist_m']:.3f} m (수평) — 줄자 미입력")
            if rate < a.min_detect_rate:
                print(f"  ⚠ 검출률이 {a.min_detect_rate * 100:.0f}% 미만이다 — "
                      "이 station 값은 표본이 얇다.")
            stations.append(st)
            idx += 1

            # station 마다 즉시 기록 — pose 경로 크래시로 앞선 station 을 잃지 않는다
            tracker.flush_frame_log(frames_csv, append=True)
            fit_now = fit_scale([s["tape_lat_cm"] / 100.0 for s in stations],
                                [s["dlat_m"] for s in stations])
            write_stations(stations_csv, stations, fit_now, a.tape_dist_3d)
            write_summary(summary_txt, stations, fit_now, a, tracker_src,
                          note="진행 중 (station 마다 갱신)", yaw_deg=ref_yaw)
    except (KeyboardInterrupt, EOFError):
        print("\n중단 — 여기까지 기록한다.")
    finally:
        tracker.flush_frame_log(frames_csv, append=True)
        node.destroy_node()
        rclpy.shutdown()

    if node.enc_bad:
        print(f"경고: 처리 못한 인코딩 {node.enc_bad}")

    fit = fit_scale([s["tape_lat_cm"] / 100.0 for s in stations],
                    [s["dlat_m"] for s in stations])
    write_stations(stations_csv, stations, fit, a.tape_dist_3d)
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
                    help="'횡cm[:거리m]' 목록, 쉼표 구분. 첫 값이 기준선. "
                         "예: 0,5,-5,10,-10  또는  0:4.25,5:4.26,-5:4.26")
    ap.add_argument("--tape-dist-3d", action="store_true",
                    help="줄자 거리를 카메라→마커 직선(3D)으로 쟀을 때. 기본은 수평(바닥) 거리")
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
