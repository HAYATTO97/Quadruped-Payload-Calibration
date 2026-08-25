#!/usr/bin/env python3
"""정해진 세 방향(정면·왼쪽·오른쪽)의 벽까지 거리와 각도를 재는 추정기.

`lidar_wall_pose.py` 와 목적은 같지만 접근이 반대다. 그쪽은 매 창 벽을 다시 찾는다
(Hough → 슬롯 → 병합 → 추적). 실측에서 나온 결함 4건이 전부 그 "다시 찾기" 에서
나왔고, 마지막까지 남은 yaw 이상치(유효창의 7.2%)도 같은 뿌리였다.

여기서는 **시작할 때 방향을 한 번 정하고 그 뒤로는 고정**한다. 찾을 게 없으니
정체가 넘어갈 일도, 조각이 슬롯을 먹을 일도 없다.

원리 — 섹터 안 점들에 **3D 평면**을 맞춘다. 그러면:
  · 원점에서 평면까지의 **수직 거리** = 벽까지 거리. 이 값은 좌표계를 어떻게 돌려도
    안 변하는 기하량이라 **라이다가 기울어져 있어도(roll/pitch) 그대로다.**
  · 평면 법선의 **수평 방위각** = 벽의 각도. 로봇이 ψ 돌면 ψ 만큼 같이 돈다(1차 반응).
    이쪽만 수평의 정의가 필요하므로 IMU 중력 벡터로 레벨링한다(~0.2° 급).
빔 거리를 그냥 쓰면 틀어진 각도 θ 에 대해 d/cosθ 로 오염된다(10° 에서 1.5m 벽에 2.3cm).
수직 거리는 그 항이 없다. 정렬을 못 맞춘다는 전제에서 이게 결정적이다.

**왜 2D 가 아닌가** — 처음에는 z 를 버리고 XY 로 투영해 직선을 맞췄다. 벽은 수직면이라
높이와 무관하다는 논리였는데, 그건 라이다가 **수평일 때만** 맞다. β 만큼 기울면 높이 z 의
벽 점이 `x = d·cosβ + z·sinβ` 로 찍혀 벽이 두꺼운 띠가 되고, 벽 점 평균 높이 1m 기준
**1° 기울기가 1.7cm 거리 오차**를 만든다(채택 기준 0.5cm). 일정한 기울기는 변화량
기준으로 상쇄되지만 **보행 중 몸통이 흔들리면 기울기가 계속 변해 가짜 횡 진동이 된다.**
3D 평면은 이 항이 원리적으로 없다 — `--selftest` 의 기울기 시험이 두 방식을 나란히 보여준다.
(비교용으로 옛 2D 경로를 `fit_line` 에 남겨 뒀다.)

좌표 규약 (unilidar_sdk2/README.md §2) — +X 는 **바닥 케이블 출구의 반대 방향**,
+Y 는 +X 를 반시계로 90° 돌린 방향, +Z 는 바닥면 수직. 즉 방위각 0°=정면,
+90°=왼쪽, -90°=오른쪽. 케이블이 로봇 뒤를 향하게 얹으면 +X 가 로봇 전진 방향이다.

사용:
    python3 tools/lidar_sector_fit.py --csv dump.csv --scan          # 방위각 스캔
    python3 tools/lidar_sector_fit.py --csv dump.csv --fit 0,90,270  # 세 방향 피팅
    python3 tools/lidar_sector_fit.py --csv dump.csv --selftest      # 정확도 시험
    python3 tools/lidar_sector_fit.py --csv dump.csv --plot out.png  # 그림
    python3 tools/lidar_sector_fit.py --csv dump.csv --accel -0.08,-0.13,9.94   # IMU 레벨링
"""
import argparse
import math
import sys

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


# ══════════════════════════════════════════════════════════════
# 좌표계 — 기울기 걸기와 레벨링
# ══════════════════════════════════════════════════════════════

def _rx(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0],
                     [0, math.cos(a), -math.sin(a)],
                     [0, math.sin(a), math.cos(a)]])


def _ry(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)],
                     [0, 1, 0],
                     [-math.sin(a), 0, math.cos(a)]])


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0],
                     [math.sin(a), math.cos(a), 0],
                     [0, 0, 1]])


def tilt_rot(roll_deg, pitch_deg):
    """센서를 roll·pitch 만큼 기울였을 때 **센서 프레임에서 본 점들**에 걸리는 회전.

    센서가 +φ 돌면 센서 프레임에서 점들은 -φ 돈다(같은 물체를 기운 눈으로 보는 것).
    시험에서 기울기를 합성으로 걸 때와, roll/pitch 로부터 중력 방향을 만들 때
    같은 함수를 쓴다 — 두 곳의 부호 규약이 갈리면 시험이 거짓 통과한다.
    """
    return _rx(-roll_deg) @ _ry(-pitch_deg)


def gravity_from_rp(roll_deg, pitch_deg):
    """roll/pitch 로 기운 센서가 보는 '위쪽' 방향(= 가속도계가 읽는 방향)."""
    return tilt_rot(roll_deg, pitch_deg) @ UP


def rp_from_gravity(g):
    """중력(위쪽) 벡터에서 roll·pitch 를 낸다. 표시·기록용."""
    g = np.asarray(g, float)
    return (math.degrees(math.atan2(g[1], g[2])),
            math.degrees(math.atan2(-g[0], math.hypot(g[1], g[2]))))


def level_rot(g):
    """중력 벡터 g 를 +Z 로 보내는 **최소 회전**. 점들에 곱해 수평 프레임으로 옮긴다.

    오일러 각으로 조립하지 않는 이유 — 순서 규약을 틀리기 쉽고, 무엇보다 오일러
    합성은 yaw 성분을 섞어 넣을 수 있다. 최소 회전(로드리게스)은 회전축이 수평이라
    **yaw 를 건드리지 않는다**. 우리가 재려는 게 yaw 이므로 이건 타협할 수 없다.
    """
    g = np.asarray(g, float)
    nrm = np.linalg.norm(g)
    if nrm < 1e-9:
        return np.eye(3)
    g = g / nrm
    v = np.cross(g, UP)
    s = float(np.linalg.norm(v))
    c = float(g @ UP)
    if s < 1e-12:                       # 이미 수평이거나 완전히 뒤집힘
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1.0 - c) / (s * s))


def apply_rot(P, R):
    """행 벡터로 쌓인 점들에 회전 R 을 건다."""
    return np.asarray(P, float) @ np.asarray(R, float).T


# ══════════════════════════════════════════════════════════════
# 추정기
# ══════════════════════════════════════════════════════════════

def load_xyz(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2))


def occlusion_profile(P, rnear=0.30, step=15.0):
    """방위각별 근접 가림 진단 — **"벽이 없다" 와 "너무 가까운 게 있다" 를 구분한다.**

    이 함수가 없어서 한 번 크게 틀렸다. `prep` 의 `rmin`(0.3m)이 근접 점을 지우고 나면
    그 방위각 구간은 점이 텅 비고, 방위각 스캔이 `—` 를 찍는다. 그걸 보고 "개구부(벽이
    없는 방향)" 라고 읽었는데 **실제로는 정반대 — 10cm 앞이 통째로 막혀 있었다.**
    (라이다 후면에 로봇암이 붙어 있다. 실측: 105~195° 구간 점의 100% 가 0.3m 안쪽,
    중앙 거리 0.10m, 최근접 0.02m.)

    두 상황은 대처가 정반대다. 벽이 없으면 다른 섹터를 고르면 되지만, 가려져 있으면
    그 방향은 **영구히 못 쓴다**(게다가 로봇암은 움직이므로 기준 시점과 측정 시점의
    점군이 달라진다). 그래서 진단을 분리해서 낸다.

    반환 (방위각 중심, 근접 점 비율, 전체 점수, 중앙 수평거리).
    """
    P = np.asarray(P, float)
    az = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360.0
    rxy = np.linalg.norm(P[:, :2], axis=1)
    edges = np.arange(0, 360 + step, step)
    idx = np.clip((az / step).astype(int), 0, len(edges) - 2)
    frac = np.zeros(len(edges) - 1)
    cnt = np.zeros(len(edges) - 1)
    med = np.full(len(edges) - 1, np.nan)
    for i in range(len(frac)):
        m = idx == i
        cnt[i] = m.sum()
        if m.sum():
            frac[i] = float((rxy[m] < rnear).mean())
            med[i] = float(np.median(rxy[m]))
    return edges[:-1] + step / 2, frac, cnt, med


def blocked_ranges(P, rnear=0.30, step=15.0, frac_thresh=0.9, margin=None,
                   min_cnt=50):
    """가림 비율이 임계를 넘는 연속 방위각 구간 — `--exclude` 에 넣을 값을 그대로 준다.

    `margin` 만큼 양쪽으로 넓혀서 낸다(기본 한 칸). 칸 경계에 걸친 부분 가림은
    비율이 임계를 못 넘어 빠지는데, **좁게 내는 쪽이 위험하다** — 그림자 가장자리가
    섹터에 남으면 벽 대신 구조물에 평면이 맞는다. 넓게 빼면 벽을 조금 잃을 뿐이다.
    (실측: 105~120° 가 63% 가림이라 임계에서 빠졌지만 실제로는 못 쓰는 방향이었다.)
    """
    step = float(step)
    margin = step if margin is None else float(margin)
    ang, frac, cnt, _ = occlusion_profile(P, rnear, step)
    # min_cnt — 점이 몇 개뿐인 칸은 판정하지 않는다. L2 는 스캔 패턴이 비반복이라
    # 짧은 누적 창은 방위각 커버가 성기고, 성긴 칸은 우연히 근접 점만 담겨
    # 멀쩡한 방향이 가림으로 오판된다 (실기에서 0.5s 창이 그랬다).
    bad = (frac >= frac_thresh) & (cnt >= min_cnt)
    out, run = [], None
    for i, b in enumerate(bad):
        if b and run is None:
            run = ang[i] - step / 2
        elif not b and run is not None:
            out.append((run - margin, ang[i] - step / 2 + margin))
            run = None
    if run is not None:
        out.append((run - margin, ang[-1] + step / 2 + margin))
    return out


def in_ranges(az_deg, ranges):
    """방위각이 [lo, hi] 구간들 중 하나에 드는지. 0°/360° 를 넘어가도 된다."""
    if not ranges:
        return np.zeros(np.shape(az_deg), dtype=bool)
    a = np.asarray(az_deg, float) % 360.0
    hit = np.zeros(a.shape, dtype=bool)
    for lo, hi in ranges:
        lo %= 360.0
        hi %= 360.0
        hit |= (a >= lo) & (a <= hi) if lo <= hi else ((a >= lo) | (a <= hi))
    return hit


def prep(P, max_elev=55.0, rmin=0.3, rmax=10.0, exclude=None):
    """천장·너무 가깝거나 먼 점을 뺀다. **z 는 버리지 않는다.**

    z 밴드로 자르지 않는 이유는 그대로다 — L2 는 위쪽 반구만 보므로(수직 FOV 0~+90°)
    수평 근처로 자르면 점이 1/50 로 준다(실측: ±2° 밴드 216 pts/s vs 전체 38,500 pts/s).
    투영해서 버리는 것도 아니다. 3D 평면 피팅은 높이 방향 퍼짐을 오히려 이득으로 쓴다
    (평면의 두 번째 방향이 넓어야 법선이 잘 정의된다).

    고도각·거리 판정은 **레벨링 후 프레임에서** 하는 것이 맞다. 그래야 필터가 방을
    기준으로 잘리고, 기울기가 바뀔 때마다 다른 점 집합이 뽑히는 일이 줄어든다.

    `exclude` — 통째로 버릴 방위각 구간들. 로봇암처럼 **라이다에 붙어 함께 움직이는
    구조물**은 거리 필터로 지우는 것만으로는 부족하다. 지워도 그 방향의 벽은 가려져
    안 보이므로, 남은 몇 점이 벽인 척 피팅에 들어가는 게 더 나쁘다. 아예 방향을 뺀다.
    """
    P = np.asarray(P, float)
    r3 = np.linalg.norm(P, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        elev = np.degrees(np.arcsin(np.clip(P[:, 2] / np.maximum(r3, 1e-9), -1, 1)))
    rxy = np.linalg.norm(P[:, :2], axis=1)
    keep = (elev < max_elev) & (rxy > rmin) & (rxy < rmax)
    if exclude:
        az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        keep &= ~in_ranges(az, exclude)
    return P[keep]


def axis_name(az_deg):
    """방위각을 **라이다 축 기준** 이름으로. 이름은 짓는 게 아니라 도출한다.

    라이다 +X 는 로봇 전진 방향·ZED2i 정면과 평행하게 맞춰 놓았다(마운트 규칙:
    케이블 출구가 로봇 뒤). 그러므로 '정면' 은 방위각 0° 라는 **물리적 사실**이고
    사람이 고를 수 있는 라벨이 아니다.

    이걸 함수로 못박는 이유 — 예전에는 섹터 이름을 `--fit` 인자 순서대로 붙였다.
    벽이 축 방향에 없는 방에서 337°/197°/222° 를 정면/왼쪽/오른쪽 슬롯에 넣자
    '정면' 과 '왼쪽' 이 서로 마주보는 벽이 되었고, 그 라벨을 믿은 자가진단이
    마주보지도 않는 두 벽의 합을 방 폭이라고 찍었다. **축은 센서가 정한다.**

    반환 (이름, 축에서 벗어난 각). 벗어난 각이 크면 그 섹터는 축 방향 벽이 아니다.
    """
    d = (az_deg + 180.0) % 360.0 - 180.0
    best = None
    for nm, c in (("정면", 0.0), ("왼쪽", 90.0), ("뒤", 180.0), ("오른쪽", -90.0)):
        off = (d - c + 180.0) % 360.0 - 180.0
        if best is None or abs(off) < abs(best[1]):
            best = (nm, off)
    return best


def label_of(az_deg, tol=5.0):
    """표시용 이름 — 축에서 벗어나 있으면 벗어난 각을 이름에 박아 둔다."""
    nm, off = axis_name(az_deg)
    return nm if abs(off) <= tol else f"{nm}{off:+.0f}°"


def name_sectors(azs):
    """섹터 중심 목록 → {표시이름: 방위각}. 이름이 겹치면 방위각을 덧붙여 구분한다."""
    out, seen = {}, {}
    for az in azs:
        lab = label_of(az)
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            lab = f"{lab}@{az:g}°"
        out[lab] = float(az)
    return out


def sector(Q, center_deg, half_width_deg):
    """방위각 [c-hw, c+hw] 안의 점만. 0°/360° 경계를 넘어가도 된다."""
    az = np.degrees(np.arctan2(Q[:, 1], Q[:, 0]))
    d = (az - center_deg + 180.0) % 360.0 - 180.0
    return Q[np.abs(d) <= half_width_deg]


def seed_by_range(S, bin_m=0.10, win_m=0.35, smooth=1):
    """섹터 안에서 '가장 많은 점이 몰린 거리대' 만 남긴다.

    절사(trim)만으로는 부족하다 — 절사는 평면에서 먼 점을 10%씩 걷어내는데, 섹터에
    벽 말고 다른 면이 30% 넘게 섞여 있으면 애초에 맞춘 평면 자체가 엉뚱한 곳에
    생긴다. 실측에서 이게 났다: 벽 1.46m + 잡동사니 0.44~0.53m 가 한 섹터에 들어가자
    피팅이 라이다를 지나는 면(거리 0.09m, 잔차 17cm)으로 나왔다. 점들이 벽을 따라서가
    아니라 **시선 방향으로** 길게 퍼져 있으니 '가장 안 퍼진 방향' 이 벽 법선이 아니게 된 것.

    벽은 섹터 안에서 수평거리가 거의 일정하다(±20° 폭에서 d~1.064d). 그러니 거리
    히스토그램의 봉우리를 잡아 그 근처만 남기면 다른 면이 통째로 빠진다.

    수평거리(rxy)를 쓰므로 기울기가 있으면 봉우리가 높이에 따라 번진다(β=5.7°, 높이 2m
    에서 ±0.20m). 창 폭 0.35m 가 그걸 덮고, 남은 번짐은 `fit_sector` 의 평면 기준
    재선별이 정리한다 — **여기는 대충 골라도 되는 단계**이고 정밀도는 뒤에서 나온다.
    """
    r = np.linalg.norm(S[:, :2], axis=1)
    if len(r) < 20:
        return S
    edges = np.arange(r.min(), r.max() + bin_m, bin_m)
    if len(edges) < 3:
        return S
    h, _ = np.histogram(r, bins=edges)
    if smooth and len(h) >= 3:
        h = np.convolve(h, np.ones(3) / 3.0, mode="same")
    peak = 0.5 * (edges[int(np.argmax(h))] + edges[int(np.argmax(h)) + 1])
    return S[np.abs(r - peak) <= win_m]


def _fit_trimmed(X, trim, iters):
    """X 에 (초)평면 하나를 절사 반복으로 맞춘다. 열이 2개든 3개든 같은 코드다.

    "가장 안 퍼진 방향" 을 찾는다 — 방향을 하나 잡고 점들을 그 방향의 자 위에
    그림자처럼 떨어뜨렸을 때 그림자가 가장 좁게 모이는 방향. 벽에 찍힌 점은 벽을
    따라서는 넓게(±20° 섹터에서 ~1m, 높이로는 그 이상) 퍼지고 가로질러서는 노이즈만큼만
    (~1cm) 퍼지므로, 그 방향이 곧 벽의 법선이다. 공분산의 최소 고유벡터가 답을 준다.

    z=ax+by+c 최소제곱을 안 쓰는 이유 — 그건 한 축의 오차만 줄이므로 벽이 그 축과
    나란해지면 계수가 무한대로 터진다. 정렬을 못 맞추는 전제에서 벽은 어느 각도로든 나타난다.

    trim — 평면에서 먼 점 상위 10% 를 빼고 다시 맞춘다. 벽 앞 물체가 피팅을 끌어당기는
    것을 막는다(실측에서 이게 yaw 를 최대 20° 틀어놓은 원인이었다).
    """
    R = np.asarray(X, float)
    n = c = None
    w = None
    for _ in range(max(0, iters) + 1):
        mu = R.mean(axis=0)
        C = np.atleast_2d(np.cov((R - mu).T))
        w, V = np.linalg.eigh(C)             # 오름차순
        n = V[:, 0]                          # 가장 안 퍼진 방향 = 법선
        c = float(n @ mu)
        if c < 0:                            # 법선이 라이다에서 벽을 향하도록
            n, c = -n, -c
        res = R @ n - c
        if trim <= 0 or len(R) < 40:
            break
        k = max(20, int(len(R) * (1.0 - trim)))
        R = R[np.argsort(np.abs(res))[:k]]
    return n, c, R, w


def _pack(n3, c, R3, w, mode):
    """피팅 결과를 공통 dict 로. 2D·3D 가 같은 키를 내야 나란히 비교할 수 있다."""
    res = R3 @ n3 - c
    rms = float(np.sqrt(np.mean(res ** 2)))
    nh = math.hypot(n3[0], n3[1])
    t = (np.array([-n3[1], n3[0], 0.0]) / nh) if nh > 1e-9 else np.array([0.0, 1.0, 0.0])
    v = np.cross(n3, t)                      # 평면 안의 나머지 방향(대체로 수직)
    spread = float(np.std(R3 @ t))           # 벽을 따라가는 수평 퍼짐 → yaw 정밀도를 지배
    spread_v = float(np.std(R3 @ v))
    return {
        "n": n3, "dist": c, "mode": mode,
        "ang": math.degrees(math.atan2(n3[1], n3[0])),      # 법선 수평 방위각
        "tilt": math.degrees(math.asin(min(1.0, abs(n3[2])))),  # 면이 수직에서 기운 각
        "rms": rms, "npts": len(R3),
        "spread": spread, "spread_v": spread_v,
        "sigma_ang": math.degrees(rms / max(spread, 1e-9) / math.sqrt(max(len(R3), 1))),
        "sigma_dist": rms / math.sqrt(max(len(R3), 1)),
        "eig": None if w is None else np.sqrt(np.maximum(w, 0.0)),
    }


def fit_plane(P, trim=0.10, iters=2):
    """3D 평면 하나. **이게 실사용 경로다.**

    dist 는 원점에서 평면까지의 수직 거리 — 좌표계 불변량이라 센서가 기울어도 안 변한다.
    """
    P = np.asarray(P, float)
    if len(P) < 12:
        return None
    n, c, R, w = _fit_trimmed(P, trim, iters)
    return _pack(n, c, R, w, "3d")


def fit_line(P, trim=0.10, iters=2):
    """옛 방식 — z 를 버리고 XY 투영해 직선. **비교·시험 전용이다.**

    기울기 오차를 눈으로 보여주기 위해 남겨 뒀다. 실사용에 쓰지 말 것.
    """
    P = np.asarray(P, float)
    if len(P) < 10:
        return None
    n2, c, R2, w = _fit_trimmed(P[:, :2], trim, iters)
    n3 = np.array([n2[0], n2[1], 0.0])
    R3 = np.column_stack([R2, np.zeros(len(R2))])
    return _pack(n3, c, R3, w, "2d")


def range_peaks(r, bin_m=0.10, smooth=1, min_frac=0.20, min_count=30):
    """섹터 안 수평거리 히스토그램의 봉우리들 — '같은 방향에 겹쳐 보이는 서로 다른 면'.

    한 방향에 가구(가까움)와 벽(멂)이 겹쳐 있으면 봉우리가 여러 개 선다.
    반환은 거리 오름차순. 어느 봉우리를 벽으로 삼을지는 호출자(`fit_sector` 의
    pick)가 정한다.
    """
    edges = np.arange(r.min(), r.max() + bin_m, bin_m)
    if len(edges) < 3:
        return [float(np.median(r))]
    h, _ = np.histogram(r, bins=edges)
    h = h.astype(float)
    if smooth and len(h) >= 3:
        h = np.convolve(h, np.ones(3) / 3.0, mode="same")
    cen = edges[:-1] + bin_m / 2
    thr = max(min_frac * float(h.max()), float(min_count))
    pk = [float(cen[i]) for i in range(len(h))
          if h[i] >= thr
          and h[i] >= (h[i - 1] if i > 0 else 0)
          and h[i] >= (h[i + 1] if i < len(h) - 1 else 0)]
    return pk or [float(cen[int(np.argmax(h))])]


def fit_sector(Q, center_deg, half_width_deg, refine_win=0.15, planar=True,
               pick="dense", far_min_pts=150, far_max_rms=0.025,
               seed_at=None, **kw):
    """섹터를 잘라 거리대 선별 → 평면 피팅 → **평면 기준 재선별 후 재피팅.**

    재선별이 하는 일: 거리대 선별은 수평거리 히스토그램으로 대충 골라서 기울기가
    있으면 위·아래 끝의 벽 점을 흘린다. 한 번 평면을 얻으면 그 평면에서 `refine_win`
    안쪽 점을 다시 모을 수 있고, 이건 기울기와 무관하게 벽 전체를 회수한다.

    다만 재선별은 벽면 15cm 안쪽 물체 점도 같이 데려올 수 있다. 그래서 **재피팅이
    나빠지면 되돌린다** — 구 도구에서 벽 조각 병합에 썼던 규율과 같다. 좋아질 때만 쓴다.

    pick — 한 방향에 여러 면이 겹칠 때 어느 것을 벽으로 삼는가:
      · "dense" (기본): 점이 가장 많이 몰린 면. 지금까지의 방식.
      · "far": **가장 바깥 면 = 공간의 경계.** 가구·장애물은 움직이지만 경계는
        구조물이라 안 움직인다는 발상 (사용자 제안 2026-07-31). 거리 봉우리를 먼
        것부터 피팅해 보고 벽 판정(`far_min_pts`·`far_max_rms`)을 처음 통과하는
        면을 쓴다. **그냥 최대 거리를 집으면 안 된다** — 노이즈·틈새로 샌 점이
        항상 더 멀리 있다. 판정을 못 넘으면 dense 로 후퇴한다.
        주의: 이건 기준 시점의 **선택 규칙**이다. 매 창 재선택하면 07-30 의 정체
        전환 결함이 돌아온다 — 실시간 노드는 선택 1회 후 추적으로 유지할 것.
    """
    fitter = fit_plane if planar else fit_line
    S = sector(Q, center_deg, half_width_deg)
    if len(S) < 20:
        return None

    def _refined(seed):
        if len(seed) < 20:
            return None
        f = fitter(seed, **kw)
        if f is None or refine_win <= 0:
            return f
        keep = np.abs(S @ f["n"] - f["dist"]) <= refine_win
        if int(keep.sum()) < max(20, f["npts"]):
            return f
        f2 = fitter(S[keep], **kw)
        if f2 is None or f2["rms"] > 1.5 * f["rms"]:
            return f
        return f2

    if seed_at is not None:
        # 추적 모드 — 직전 창에서 알던 거리 주변만 본다. 실패하면 None 을 돌려주고
        # 재선택(pick 규칙) 여부는 호출자가 정한다. 여기서 몰래 다시 고르면
        # 07-30 의 정체 전환 결함이 재현된다.
        r = np.linalg.norm(S[:, :2], axis=1)
        return _refined(S[np.abs(r - seed_at) <= 0.35])

    if pick == "far":
        r = np.linalg.norm(S[:, :2], axis=1)
        for pk_r in sorted(range_peaks(r), reverse=True):
            f = _refined(S[np.abs(r - pk_r) <= 0.35])
            if f and f["npts"] >= far_min_pts and f["rms"] <= far_max_rms:
                f["seed_range"] = pk_r
                return f
        # 벽 판정을 넘는 먼 면이 없다 → 밀도 방식으로 후퇴
    return _refined(seed_by_range(S))


def combine_yaw(devs, reject_deg=3.0):
    """방향별 yaw 추정을 하나로 — **중앙값을 중심으로 이상치를 버린 뒤 평균.**

    평균만 쓰면 안 된다. 셋 중 하나가 엉뚱한 면을 물었을 때 평균은 그 값을 1/3
    가중으로 그대로 받고, 그 오염된 yaw 로 섹터를 옮기면 **멀쩡했던 나머지 둘도 같이
    끌려간다**(고정점 반복이라 되돌아오지 못한다). 실측: 10° 회전 시험에서 한 섹터가
    +65.8° 를 내자 평균이 +16.8° 로 잡히고 그 지점으로 수렴, 최종 오차 -27°.

    중앙값은 셋 중 하나가 아무리 크게 틀려도 안 움직인다. 그 뒤 중앙값 근처만 남겨
    평균을 내면 정상 섹터들의 √N 이득은 유지된다.
    """
    vals = np.asarray(list(devs.values()), float)
    if len(vals) == 0:
        return 0.0, []
    med = float(np.median(vals))
    keep = [k for k, v in devs.items() if abs(v - med) <= reject_deg]
    if not keep:
        return med, []
    return float(np.mean([devs[k] for k in keep])), keep


def fit_all(Q, centers, hw, ref=None, iters=4, reject_deg=3.0, **kw):
    """세 방향을 한꺼번에. 섹터를 센서가 아니라 **방 기준으로** 고정한다.

    섹터를 센서 프레임에 못박아 두면 로봇이 돌 때 섹터가 벽면을 따라 미끄러져
    옆 면으로 넘어간다. 실측에서 10° 회전 시 오차가 0.05°→2.4° 로 터졌다
    (섹터 190±15° 가 185~215° 로 밀리며 205° 부근의 다른 면을 물었다).

    그래서 yaw 를 추정한 만큼 섹터를 되돌려 **같은 벽면 조각을 계속 보게** 한다.
    추정 → 섹터 이동 → 재추정을 반복하는 고정점 반복이다. 참값을 미리 넣지 않고
    0 에서 출발해 스스로 수렴해야 한다 — 안 그러면 시험이 아니라 동어반복이 된다.

    합산은 `combine_yaw` 로 한다(중앙값 기반). 고정점 반복은 한 번 잘못 간 곳에서
    돌아오지 않으므로 **합산 단계가 이상치에 강해야 한다.**

    각 결과에 `yaw_dev`(그 방향이 혼자 주장한 yaw)와 `used`(합산에 쓰였는지)를 달아
    둔다. 방향들이 서로 다른 말을 하고 있는지가 이 두 값으로 드러난다 — 실시간
    노드에서 창을 버릴지 판단하는 근거로 쓸 것.

    ref 가 None 이면 기준 시점(한 번만 재고 그 각도를 기준으로 삼는다).
    """
    yaw, out, keep = 0.0, None, []
    for _ in range(max(1, iters) if ref else 1):
        out = {k: fit_sector(Q, c + yaw, hw, **kw) for k, c in centers.items()}
        if ref is None:
            break
        devs = {k: (out[k]["ang"] - ref[k] + 180.0) % 360.0 - 180.0
                for k in centers if out.get(k) and k in ref}
        if not devs:
            break
        new, keep = combine_yaw(devs, reject_deg)
        for k, v in devs.items():
            out[k]["yaw_dev"] = v
            out[k]["used"] = k in keep
        if abs(new - yaw) < 1e-4:
            yaw = new
            break
        yaw = new
    return out, yaw


def solve_shift(fits, base, *, normal_frame="current"):
    """벽별 수직거리 변화로 2차원 변위 ``(dx, dy)`` 를 푼다.

    라이다가 v 만큼 움직이면 법선 n 인 평면까지의 거리는 -n·v 만큼 변한다. 벽마다
    한 개씩 이 식이 나오므로 법선이 서로 다른 벽 2면이면 v 가 결정된다(최소제곱).

    ``normal_frame="current"`` 는 기존 진단 동작으로, 현재 센서 프레임의 법선을
    쓴다. 로봇이 회전하면 누적 변위 축도 같이 돌아가므로 기준선 직진성 좌표로는
    쓰면 안 된다. ``"reference"`` 는 기준 시점 법선을 고정해 변위를 기준 센서
    프레임에서 복원한다. 직진성에는 이 결과를 방의 직교 X/Y 축으로 다시 투영한다.

    반환 dict(dx, dy, cond, n_walls, resid). `cond` 는 법선들이 얼마나 서로
    다른지 — 벽이 전부 평행하면 커지고(해가 한 방향으로 결정 불가) 직교하면 1 에
    가깝다. 이 값을 보고 결과를 믿을지 정한다.
    """
    if normal_frame not in ("current", "reference"):
        raise ValueError("normal_frame must be 'current' or 'reference'")

    A, b = [], []
    for k, f in fits.items():
        if f is None or base.get(k) is None:
            continue
        n = f["n"] if normal_frame == "current" else base[k]["n"]
        A.append(-np.asarray(n, dtype=float)[:2])
        b.append(f["dist"] - base[k]["dist"])
    if len(A) < 2:
        return None
    A = np.asarray(A, float)
    b = np.asarray(b, float)
    v, *_ = np.linalg.lstsq(A, b, rcond=None)
    s = np.linalg.svd(A, compute_uv=False)
    return {"dx": float(v[0]), "dy": float(v[1]), "n_walls": len(A),
            "cond": float(s[0] / max(s[-1], 1e-12)),
            "resid": float(np.sqrt(np.mean((A @ v - b) ** 2)))}


def solve_room_shift(fits, base, X, Y, *, max_condition=5.0):
    """기준 벽 법선으로 이동을 풀어 직교 방 좌표로 투영한다.

    ``X`` 는 첫 벽에서 방 안쪽으로 향하는 단위축, ``Y`` 는 ``Z x X`` 이다.
    반환하는 ``forward`` 는 첫 벽을 향한 이동(즉 ``-X`` 방향)이 양수이고,
    ``lateral`` 은 직교 ``Y`` 방향 변위다. 두 번째 벽이 정확히 90도가 아니어도
    그 거리 변화가 전진 성분과 횡방향 성분으로 분리되므로 가짜 횡변위가 생기지
    않는다. 법선 행렬 조건수가 한계를 넘으면 좌표가 결정되지 않는 것으로 보고
    ``None`` 을 반환한다.
    """
    sol = solve_shift(fits, base, normal_frame="reference")
    if sol is None or not np.isfinite(sol["cond"]) or sol["cond"] > max_condition:
        return None
    v = np.array([sol["dx"], sol["dy"]], dtype=float)
    x_axis = np.asarray(X, dtype=float)[:2]
    y_axis = np.asarray(Y, dtype=float)[:2]
    if (not np.all(np.isfinite(v)) or not np.all(np.isfinite(x_axis))
            or not np.all(np.isfinite(y_axis))):
        return None
    out = dict(sol)
    out["forward"] = float(v @ -x_axis)
    out["lateral"] = float(v @ y_axis)
    return out


def azimuth_profile(Q, step=2.0, pct=20.0):
    """방위각별 대표 거리 — 섹터를 사람이 눈으로 고르기 위한 스캔.

    평균이 아니라 하위 백분위를 쓴다. 벽 앞에 물체가 있으면 평균은 물체와 벽 사이
    어중간한 값이 되지만, 하위 백분위는 '가장 가까운 면' 을 집어 물체의 존재가
    그래프에 봉우리로 드러난다.
    """
    az = np.degrees(np.arctan2(Q[:, 1], Q[:, 0])) % 360.0
    r = np.linalg.norm(Q[:, :2], axis=1)
    edges = np.arange(0, 360 + step, step)
    out = np.full(len(edges) - 1, np.nan)
    cnt = np.zeros(len(edges) - 1)
    idx = np.clip((az / step).astype(int), 0, len(out) - 1)
    for i in range(len(out)):
        m = idx == i
        cnt[i] = m.sum()
        if m.sum() >= 5:
            out[i] = np.percentile(r[m], pct)
    return edges[:-1] + step / 2, out, cnt


# ══════════════════════════════════════════════════════════════
# 자기 시험 — 정답을 아는 변환을 걸고 되찾는지 본다
# ══════════════════════════════════════════════════════════════

def selftest(Q, centers, hw, angles=(0.5, 1, 2, 5, 10), shifts=(0.05, 0.10, 0.20), **kw):
    """점군에 **정확히 아는** 회전·이동을 소프트웨어로 걸고 되찾아본다.

    센서가 +θ 돌면 센서 프레임에서 점들은 -θ 돈다. 섹터는 방 기준으로 추적하므로
    회전 후에도 같은 벽면 조각을 본다 — 실제 운용과 같다.

    이것이 재는 것: 알고리즘 자체의 정확도. **재지 않는 것**: 보행 진동, 마운트 강성,
    회전하며 달라지는 가림(occlusion). 그래서 통과는 필요조건이지 충분조건이 아니다.
    여기서 떨어지면 현장에서는 볼 것도 없다.
    """
    base, _ = fit_all(Q, centers, hw, **kw)
    if any(v is None for v in base.values()):
        return None, None
    ref = {k: v["ang"] for k, v in base.items()}

    rot_rows = []
    for th in angles:
        Qr = apply_rot(Q, _rz(-th))
        row = {"truth": th}
        # 섹터 추적은 **0 에서 출발**한다. 참값을 넣으면 시험이 동어반복이 된다.
        fits, yaw = fit_all(Qr, centers, hw, ref=ref, **kw)
        for k in centers:
            f = fits.get(k)
            # 센서가 +θ 돌면 센서 프레임에서 벽 법선 방위각은 θ 만큼 준다
            row[k] = -((f["ang"] - ref[k] + 180.0) % 360.0 - 180.0) if f else np.nan
        row["mean"] = -yaw
        row["err"] = row["mean"] - th
        rot_rows.append(row)

    sh_rows = []
    for s in shifts:                      # 라이다가 +x 로 s 만큼 이동
        Qs = Q - np.array([s, 0.0, 0.0])
        row = {"truth": s * 100}
        fits, _ = fit_all(Qs, centers, hw, ref=ref, **kw)
        for k in centers:
            f = fits.get(k)
            # 거리 변화의 기댓값 = -n·v (기준 법선 기준)
            exp = -float(base[k]["n"] @ np.array([s, 0.0, 0.0]))
            row[k] = (f["dist"] - base[k]["dist"] - exp) * 100 if f else np.nan
        # 벽별 잔차가 아니라 **로봇 기준 변위 자체**를 되찾는다. 이게 최종 출력이다.
        sol = solve_shift(fits, base)
        row["sol"] = sol
        row["ex"] = (sol["dx"] - s) * 100 if sol else np.nan
        row["ey"] = (sol["dy"] - 0.0) * 100 if sol else np.nan
        sh_rows.append(row)
    return rot_rows, sh_rows


def selftest_tilt(P, centers, hw, max_elev=55.0, level_err=0.2,
                  tilts=((1, 0), (2, 0), (5, 0), (0, 2), (0, 5), (3, 3))):
    """기울기 시험 — 이 파일을 3D 로 고친 이유를 직접 재는 시험이다.

    센서를 roll/pitch 로 기울이면 벽까지의 **실제 거리는 하나도 안 변한다**(제자리에서
    눈만 기울인 것). 그러니 추정값이 변하면 그건 전부 방법의 오차다. 세 방식을 나란히 본다:

      · 2D(옛)      — XY 투영 직선. 기울기 항이 그대로 거리에 실린다(예측 ~1.7cm/°).
      · 3D 생        — 3D 평면, 레벨링 없음. 거리는 불변량이라 안 변해야 한다.
      · 3D+레벨링    — IMU 중력으로 수평 프레임으로 옮긴 뒤 피팅. yaw 까지 복구된다.
      · 3D+오차레벨링 — 중력 방향에 `level_err`(도)만큼 오차를 준 레벨링.

    마지막 열이 있어야 하는 이유 — 합성 기울기의 **정확한 역**을 걸면 점 집합이 원본과
    글자 그대로 같아져 오차가 0.00 으로 나온다. 그건 부호 규약이 맞다는 확인일 뿐
    실기 성능이 아니다(IMU 는 완벽하지 않다). 그래서 일부러 틀린 레벨링을 함께 돌린다.

    거리와 yaw 를 함께 본다. 거리는 3D 생에서도 살아야 하고(불변량이므로), yaw 는
    레벨링이 있어야 산다(수평의 정의가 필요하므로). 둘을 갈라 보면 어느 쪽이
    IMU 품질에 의존하는지가 드러난다.

    입력은 **필터 전 원본 점군**이다. 기울기가 고도각 필터를 통과하는 점 집합까지
    바꾸므로, 필터를 시험 안쪽에 두어야 그 효과도 함께 잡힌다.
    """
    Q0 = prep(P, max_elev)
    base3, _ = fit_all(Q0, centers, hw)
    base2, _ = fit_all(Q0, centers, hw, planar=False)
    if any(v is None for v in base3.values()) or any(v is None for v in base2.values()):
        return None
    ref3 = {k: v["ang"] for k, v in base3.items()}
    ref2 = {k: v["ang"] for k, v in base2.items()}

    rows = []
    for roll, pitch in tilts:
        R = tilt_rot(roll, pitch)
        Pt = apply_rot(P, R)
        g = R @ UP                              # 기운 센서가 읽는 '위쪽' = 가속도계 값
        L = level_rot(g)
        row = {"roll": roll, "pitch": pitch,
               "tilt": math.degrees(math.acos(min(1.0, abs(float(g @ UP)))))}

        # 오차 레벨링 — 중력 방향을 x 축으로 level_err 만큼 틀어 준다
        Le = level_rot(_rx(level_err) @ g)

        for tag, Qx, ref, base, planar in (
                ("2d", prep(Pt, max_elev), ref2, base2, False),
                ("3d", prep(Pt, max_elev), ref3, base3, True),
                ("3dlv", prep(apply_rot(Pt, L), max_elev), ref3, base3, True),
                ("3dle", prep(apply_rot(Pt, Le), max_elev), ref3, base3, True)):
            fits, yaw = fit_all(Qx, centers, hw, ref=ref, planar=planar)
            ok = [k for k in centers if fits.get(k)]
            de = [abs(fits[k]["dist"] - base[k]["dist"]) * 100 for k in ok]
            row[f"d_{tag}"] = max(de) if de else np.nan
            row[f"yaw_{tag}"] = -yaw if ok else np.nan
            row[f"nfail_{tag}"] = len(centers) - len(ok)
        rows.append(row)
    return rows


# ══════════════════════════════════════════════════════════════
# 출력
# ══════════════════════════════════════════════════════════════

def print_fit(Q, centers, hw, **kw):
    print(f"\n{'방향(축기준)':<14}{'섹터':>7}{'거리':>10}{'법선각':>10}{'축이탈':>8}"
          f"{'면기울기':>9}{'점수':>8}{'잔차':>9}{'벽폭(sd)':>11}{'각도 정밀도':>12}")
    print("─" * 100)
    res = {}
    for k, c in centers.items():
        f = fit_sector(Q, c, hw, **kw)
        res[k] = f
        if f is None:
            print(f"{k:<14}{c:6.0f}°{'— 점 부족 —':>12}")
            continue
        # 축이탈 = 벽 법선이 가장 가까운 라이다 축에서 벗어난 각.
        # 0 에 가까우면 그 벽은 진짜로 축 방향에 서 있다는 뜻이다.
        _, off = axis_name(f["ang"])
        print(f"{k:<14}{c:6.0f}°{f['dist']:9.4f}m{f['ang']:9.3f}°{off:+7.2f}°"
              f"{f['tilt']:8.2f}°{f['npts']:8d}{f['rms']*100:8.2f}cm"
              f"{f['spread']:10.3f}m{f['sigma_ang']:11.3f}°")
    print("  방향 이름은 **라이다 +X(=로봇 전진·ZED2i 정면)** 기준으로 방위각에서 도출된 것이다.")
    print("  축이탈 = 벽 법선이 라이다 축에서 벗어난 각. 면기울기 = 평면이 수직에서 기운 각"
          " (크면 천장·비스듬한 물체를 물었다).")
    ks = [k for k in res if res[k]]
    if len(ks) >= 2:
        print("\n방향 사이 각도 (방의 성질 — 로봇이 움직여도 안 변해야 한다):")
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                d = abs((res[ks[i]]["ang"] - res[ks[j]]["ang"] + 180) % 360 - 180)
                tag = "  ← 마주봄" if d > 175.0 else ("  ← 직교" if abs(d - 90) < 5 else "")
                print(f"  {ks[i]:<8}↔ {ks[j]:<8}{d:8.3f}°{tag}")

    # 마주보는 쌍의 거리 합 = 방의 치수. 로봇이 그 사이에서 어디로 움직여도 안 변하므로
    # 공짜 자가진단이 된다. **쌍을 이름이 아니라 법선으로 찾는다** — 이름은 사람이
    # 붙인 라벨일 뿐이고, 벽이 0/90/270° 에 없는 방에서는 아무 섹터나 '왼쪽' 슬롯에
    # 들어간다. 실제로 그렇게 쓴 실행에서 '좌+우' 가 마주보지도 않는 두 벽의 합을
    # 방 폭이라고 찍었다 — 자가진단이 조용히 거짓말을 하면 없는 것보다 나쁘다.
    pairs = [(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]
             if abs(abs((res[a]["ang"] - res[b]["ang"] + 180) % 360 - 180)) > 175.0]
    if pairs:
        print("\n마주보는 쌍의 거리 합 = 방의 치수 (로봇이 움직여도 안 변해야 한다):")
        for a, b in pairs:
            print(f"  {a} + {b} = {res[a]['dist'] + res[b]['dist']:.4f} m")
    else:
        print("\n마주보는 벽 쌍이 없다 — 방 치수 자가진단을 쓸 수 없다."
              "\n  (세 방향이 전부 서로 직교/사교면 불변량으로 쓸 합이 없다.)")

    # 변위를 풀 수 있는 조건인지 미리 알려 준다. cond 는 법선들이 서로 얼마나 다른지 —
    # 벽이 전부 평행하면 한 방향 변위가 결정 불가다.
    if len(ks) >= 2:
        A = np.array([-res[k]["n"][:2] for k in ks])
        s = np.linalg.svd(A, compute_uv=False)
        cond = s[0] / max(s[-1], 1e-12)
        if cond < 5.0:
            print(f"\n변위 해석 가능 — 법선 조건수 {cond:.2f} (1 에 가까울수록 좋다)."
                  f" 벽 {len(ks)}면으로 (전후, 좌우) 를 모두 결정할 수 있다.")
        else:
            print(f"\n[주의] 법선 조건수 {cond:.1f} — 벽들이 거의 평행하다."
                  " 한 방향 변위가 잘 결정되지 않는다. 다른 섹터를 하나 더 잡아라.")
    return res


def print_selftest(Q, centers, hw, **kw):
    rot, sh = selftest(Q, centers, hw, **kw)
    if rot is None:
        print("\n[자기시험] 기준 피팅 실패 — 섹터 방향을 다시 고르라")
        return
    print("\n[자기시험] 소프트웨어로 정확히 아는 회전을 걸고 되찾기")
    ks = list(centers)
    print(f"{'건 값':>8}" + "".join(f"{k:>12}" for k in ks)
          + f"{'합산':>9}{'오차':>9}   판정")
    print("─" * (34 + 12 * len(ks)))
    for r in rot:
        v = "통과" if abs(r["err"]) <= 0.5 else "실패"
        print(f"{r['truth']:7.1f}°" + "".join(f"{r[k]:11.3f}°" for k in ks)
              + f"{r['mean']:8.3f}°{r['err']:+8.3f}°   {v} (기준 ±0.5°)")

    # 이동은 벽별 잔차가 아니라 **로봇 기준 변위**로 판정한다. 라이다 +X 가 로봇 전진
    # 방향이므로 dx=전후, dy=좌우 이고, dy 가 곧 실험에서 쓰는 d_lat 이다.
    print("\n[자기시험] 정확히 아는 이동(+x 전진)을 걸고 로봇 기준 변위로 되찾기")
    print(f"{'건 값':>8}{'되찾은 전후':>14}{'되찾은 좌우':>14}"
          f"{'전후 오차':>12}{'좌우 오차':>12}{'벽수':>7}{'조건수':>9}   판정")
    print("─" * 92)
    for r in sh:
        s = r["sol"]
        if s is None:
            print(f"{r['truth']:6.0f}cm   — 벽 2면 미달, 변위를 풀 수 없다 —")
            continue
        e = max(abs(r["ex"]), abs(r["ey"]))
        v = "통과" if e <= 1.0 else "실패"
        print(f"{r['truth']:6.0f}cm{s['dx']*100:12.3f}cm{s['dy']*100:12.3f}cm"
              f"{r['ex']:+11.3f}cm{r['ey']:+11.3f}cm{s['n_walls']:7d}"
              f"{s['cond']:9.2f}   {v} (기준 ±1cm)")
    print("  참값은 전후 = 건 값, 좌우 = 0.  조건수는 법선들이 서로 얼마나 다른지"
          " (1 에 가까울수록 두 방향이 잘 분리된다).")


def print_tilt(P, centers, hw, max_elev, level_err=0.2):
    rows = selftest_tilt(P, centers, hw, max_elev, level_err)
    if rows is None:
        print("\n[기울기 시험] 기준 피팅 실패 — 섹터 방향을 다시 고르라")
        return
    print("\n[기울기 시험] 센서만 기울인다 — 벽까지 실제 거리는 안 변하므로 "
          "변한 값은 전부 방법의 오차다")
    print(f"{'roll':>6}{'pitch':>7}│{'2D 거리':>10}{'2D yaw':>9}│"
          f"{'3D 거리':>10}{'3D yaw':>9}│{'+lv 거리':>10}{'+lv yaw':>9}│"
          f"{'+lv오차 거리':>13}{'+lv오차 yaw':>12}   판정")
    print("─" * 112)
    worst_d = worst_y = 0.0
    for r in rows:
        worst_d = max(worst_d, 0.0 if np.isnan(r["d_3dle"]) else r["d_3dle"])
        worst_y = max(worst_y, 0.0 if np.isnan(r["yaw_3dle"]) else abs(r["yaw_3dle"]))
        v = "통과" if (r["d_3dle"] <= 0.5 and abs(r["yaw_3dle"]) <= 0.5) else "실패"
        print(f"{r['roll']:5.1f}°{r['pitch']:6.1f}°│{r['d_2d']:9.2f}cm"
              f"{r['yaw_2d']:+8.2f}°│{r['d_3d']:9.2f}cm{r['yaw_3d']:+8.2f}°│"
              f"{r['d_3dlv']:9.2f}cm{r['yaw_3dlv']:+8.2f}°│"
              f"{r['d_3dle']:12.2f}cm{r['yaw_3dle']:+11.2f}°   {v}")
    print("  거리 = 세 방향 중 최악의 |변화|. 기준: 거리 ≤0.5cm, yaw ≤0.5°.")
    print("  2D 열이 기울기에 비례해 커지는 것이 이 파일을 3D 로 고친 이유다.")
    print(f"  '+lv' 은 합성 기울기의 정확한 역을 건 것이라 0.00 이 나온다 — 부호 규약 확인용."
          f"\n  판정은 중력 방향을 {level_err:.1f}° 틀어 준 '+lv오차' 열로 한다"
          f" (실기에서 IMU 는 완벽하지 않다).")
    print(f"  → 최악 거리 {worst_d:.2f}cm / 최악 가짜 yaw {worst_y:.2f}°")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="x,y,z 헤더의 점군 덤프")
    ap.add_argument("--fit", default="0,90,270",
                    help="섹터 중심 방위각 3개 (정면,왼쪽,오른쪽)")
    ap.add_argument("--hw", type=float, default=20.0, help="섹터 반폭(도)")
    ap.add_argument("--scan", action="store_true", help="방위각 스캔을 글자로 그린다")
    ap.add_argument("--selftest", action="store_true", help="회전·이동 시험")
    ap.add_argument("--tilt-test", action="store_true",
                    help="기울기 시험 (2D 옛 방식과 나란히 비교)")
    ap.add_argument("--level-err", type=float, default=0.2,
                    help="기울기 시험에서 레벨링에 일부러 넣는 오차(도)")
    ap.add_argument("--plot", default=None, help="그림 저장 경로(.png)")
    ap.add_argument("--max-elev", type=float, default=55.0)
    ap.add_argument("--exclude", default=None,
                    help="버릴 방위각 구간 'lo:hi,lo:hi' (예: 로봇암 '100:200'). "
                         "'auto' 면 근접 가림 진단으로 자동 검출한다.")
    ap.add_argument("--rnear", type=float, default=0.30,
                    help="이 거리보다 가까운 점은 가림으로 본다")
    ap.add_argument("--pick", choices=["dense", "far"], default="dense",
                    help="한 방향에 여러 면이 겹칠 때: dense=점 최다 면(기본), far=가장 바깥 면(공간의 경계)")
    ap.add_argument("--accel", default=None,
                    help="IMU 가속도 ax,ay,az — 이걸로 수평 프레임으로 레벨링한다")
    ap.add_argument("--level", default=None,
                    help="roll,pitch (도) 로 직접 레벨링 지정 (--accel 대신)")
    a = ap.parse_args()

    P = load_xyz(a.csv)

    g = None
    if a.accel:
        g = np.array([float(v) for v in a.accel.split(",")])
    elif a.level:
        r, p = (float(v) for v in a.level.split(","))
        g = gravity_from_rp(r, p)
    if g is not None:
        roll, pitch = rp_from_gravity(g)
        P = apply_rot(P, level_rot(g))
        print(f"레벨링 적용: roll {roll:+.2f}° pitch {pitch:+.2f}° "
              f"(중력 {g[0]:+.3f},{g[1]:+.3f},{g[2]:+.3f})")

    # 근접 가림 진단은 **거리 필터 전 원본**으로 해야 한다. 필터를 통과한 점만 보면
    # 가려진 방향은 그냥 텅 빈 방향처럼 보인다 — 실제로 그걸 '개구부' 로 오독했다.
    oang, ofrac, ocnt, omed = occlusion_profile(P, a.rnear)
    auto_blocked = blocked_ranges(P, a.rnear)
    exclude = []
    if a.exclude == "auto":
        exclude = auto_blocked
        print(f"[--exclude auto] 가림 구간 자동 검출: "
              + (", ".join(f"{lo:g}~{hi:g}°" for lo, hi in exclude) or "없음"))
    elif a.exclude:
        exclude = [tuple(float(x) for x in seg.split(":"))
                   for seg in a.exclude.split(",")]
        print(f"[--exclude] 제외 구간: "
              + ", ".join(f"{lo:g}~{hi:g}°" for lo, hi in exclude))
    if auto_blocked and not exclude:
        print("[주의] 근접 가림 구간이 검출됐는데 제외하지 않았다: "
              + ", ".join(f"{lo:g}~{hi:g}°" for lo, hi in auto_blocked)
              + "\n       그 방향의 벽은 안 보인다. --exclude auto 를 쓰거나 섹터를 피하라.")

    Q = prep(P, a.max_elev, exclude=exclude)
    print(f"점 {len(P):,} → 천장·거리·제외 필터 후 {len(Q):,} ({100*len(Q)/len(P):.1f}%)")

    if a.scan:
        print(f"\n근접 가림 진단 (원본 기준, {a.rnear*100:.0f}cm 안쪽 점 비율)"
              " — 로봇암처럼 라이다에 붙은 구조물을 찾는다")
        print(f"{'방위각':>7}{'점수':>8}{'가림':>7}{'중앙거리':>10}  그래프")
        for i in range(len(oang)):
            if ocnt[i] == 0:
                print(f"{oang[i]:6.0f}°{0:8d}{'—':>7}")
                continue
            bar = "█" * int(round(40 * ofrac[i]))
            tag = "  ← 통째로 가림" if ofrac[i] >= 0.9 else ""
            print(f"{oang[i]:6.0f}°{int(ocnt[i]):8d}{ofrac[i]*100:6.0f}%"
                  f"{omed[i]:9.3f}m  {bar}{tag}")

        ang, rr, cnt = azimuth_profile(Q)
        print("\n방위각 스캔 — 평평하게 이어지는 구간이 벽이다")
        print(f"{'방위각':>7}{'거리':>9}{'점수':>8}  그래프")
        vmax = np.nanmax(rr) if np.any(~np.isnan(rr)) else 1.0
        for i in range(0, len(ang), 2):
            if np.isnan(rr[i]):
                # 왜 비었는지를 반드시 구분해서 찍는다. 이 한 줄이 없어서 오독했다.
                why = "가림" if in_ranges(ang[i], auto_blocked) else (
                    "제외" if in_ranges(ang[i], exclude) else "점 없음")
                print(f"{ang[i]:6.0f}°{why:>9}{int(cnt[i]):8d}")
                continue
            bar = "█" * int(round(46 * rr[i] / vmax))
            mark = ""
            for c0 in [float(v) for v in a.fit.split(",")]:
                if abs((ang[i] - c0 + 180) % 360 - 180) <= a.hw:
                    mark = f"  ←{label_of(c0)}"
            print(f"{ang[i]:6.0f}°{rr[i]:8.2f}m{int(cnt[i]):8d}  {bar}{mark}")

    # 이름은 방위각에서 도출한다 — 인자 순서로 '정면' 을 임의 지정할 수 없다.
    # 라이다 +X 가 로봇 전진·ZED2i 정면과 평행하게 맞춰져 있으므로 축은 물리적 사실이다.
    centers = name_sectors([float(v) for v in a.fit.split(",")])
    for lab, c0 in centers.items():
        if in_ranges(c0, auto_blocked):
            print(f"[주의] 섹터 {lab}({c0:g}°) 가 가림 구간 안에 있다 — 벽이 아니라"
                  " 붙어 있는 구조물을 물게 된다.")
    print_fit(Q, centers, a.hw, pick=a.pick)

    if a.selftest:
        print_selftest(Q, centers, a.hw, pick=a.pick)
    if a.tilt_test:
        print_tilt(P, centers, a.hw, a.max_elev, a.level_err)

    if a.plot:
        make_plot(P, Q, centers, a.hw, a.plot, a.max_elev, a.level_err)
    return 0


def make_plot(P, Q, centers, hw, path, max_elev=55.0, level_err=0.2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Okabe-Ito — 색각이상에서도 구분되는 조합. 이름이 방위각에서 도출되므로
    # 색도 이름에 못박지 않고 순서대로 준다.
    PAL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
    COL = {k: PAL[i % len(PAL)] for i, k in enumerate(centers)}
    INK, MUT, GRID = "#1a1a1a", "#666666", "#dddddd"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUT,
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUT, "ytick.color": MUT,
                         "axes.unicode_minus": False,
                         "font.family": ["Noto Sans CJK JP", "DejaVu Sans"]})

    fig, ax = plt.subplots(2, 3, figsize=(19, 10.5))
    fits, _ = fit_all(Q, centers, hw)

    # ── (1) 위에서 본 점군 + 섹터 + 맞춘 평면 ────────────────
    A = ax[0, 0]
    s = Q[np.random.default_rng(0).choice(len(Q), min(25000, len(Q)), replace=False)]
    A.scatter(s[:, 0], s[:, 1], s=0.7, c=GRID, lw=0, label="all points")
    for k, c0 in centers.items():
        S = sector(Q, c0, hw)
        A.scatter(S[:, 0], S[:, 1], s=1.4, c=COL[k], lw=0)
        f = fits[k]
        if f is None:
            continue
        n, d = f["n"][:2], f["dist"]
        nh = np.linalg.norm(n)
        if nh < 1e-9:
            continue
        n = n / nh
        t = np.array([-n[1], n[0]])
        mid = n * (d / nh)
        L = 2.6 * f["spread"]
        p = np.vstack([mid - t * L, mid + t * L])
        A.plot(p[:, 0], p[:, 1], c=COL[k], lw=2.0, solid_capstyle="round")
        A.plot([0, mid[0]], [0, mid[1]], c=COL[k], lw=1.0, ls=(0, (3, 3)))
        A.annotate(f"{k}\n{d:.3f} m\n{f['ang']:+.2f}°", xy=mid,
                   xytext=(mid[0] * 1.22, mid[1] * 1.22), color=COL[k],
                   fontsize=9, fontweight="bold", ha="center", va="center")
    # 센서 축을 그려 둔다. 방향 이름이 어디서 오는지가 그림에서 바로 보여야 한다 —
    # 라이다 +X 는 로봇 전진 방향·ZED2i 정면과 평행하게 맞춰져 있다.
    L0 = 0.22 * max(np.abs(Q[:, :2]).max(), 1.0)
    for vec, txt in (((1, 0), "+X  라이다·로봇 정면"), ((0, 1), "+Y  왼쪽"),
                     ((-1, 0), "뒤 (로봇암)"), ((0, -1), "오른쪽")):
        A.annotate("", xy=(vec[0] * L0, vec[1] * L0), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3,
                                   shrinkA=0, shrinkB=0))
        A.annotate(txt, xy=(vec[0] * L0, vec[1] * L0), xytext=(4 * vec[0], 4 * vec[1]),
                   textcoords="offset points", fontsize=8, color=INK,
                   fontweight="bold",
                   ha="left" if vec[0] > 0 else ("right" if vec[0] < 0 else "center"),
                   va="bottom" if vec[1] > 0 else ("top" if vec[1] < 0 else "center"))
    A.plot(0, 0, marker="o", ms=9, mfc="#CC79A7", mec="white", mew=1.6, zorder=5)
    A.set_aspect("equal")
    A.set_title("① 위에서 본 점군 — 색칠된 부분이 각 섹터, 굵은 선이 맞춘 평면."
                " 방향 이름은 센서 축에서 나온다",
                fontsize=10, fontweight="bold", loc="left")
    A.set_xlabel("x (m)  ← 라이다·로봇 정면"); A.set_ylabel("y (m)  ← 왼쪽")
    A.grid(True, color=GRID, lw=0.5); A.set_axisbelow(True)

    # ── (2) 방위각 스캔 ─────────────────────────────────────
    B = ax[0, 1]
    ang, rr, cnt = azimuth_profile(Q)
    B.plot(ang, rr, c=MUT, lw=1.6)
    for k, c0 in centers.items():
        B.axvspan((c0 - hw) % 360, (c0 + hw) % 360, color=COL[k], alpha=0.16, lw=0)
        B.annotate(k, xy=(c0 % 360, B.get_ylim()[1]), xytext=(0, -12),
                   textcoords="offset points", ha="center", color=COL[k],
                   fontsize=9, fontweight="bold")
    # 근접 가림 구간을 빗금으로 덮어 둔다 — 그 방향의 빈 칸이 '벽 없음' 이 아님을
    # 그림에서 바로 알 수 있어야 한다.
    for lo, hi in blocked_ranges(P):
        B.axvspan(lo, hi, color="#D55E00", alpha=0.18, lw=0, hatch="//",
                  edgecolor="#D55E00")
    B.set_xlim(0, 360); B.set_xticks(range(0, 361, 45))
    B.set_title("② 방위각 스캔 — 평평하게 이어지는 구간이 벽. 빗금은 근접 가림(로봇암)",
                fontsize=10, fontweight="bold", loc="left")
    B.set_xlabel("방위각 (°)   0°=라이다·로봇 정면, 90°=왼쪽, 180°=뒤, 270°=오른쪽")
    B.set_ylabel("벽까지 거리 (m)")
    B.grid(True, color=GRID, lw=0.5); B.set_axisbelow(True)

    # ── (3) 섹터를 옆에서 — 3D 평면이 무엇을 쓰는지 ─────────
    C = ax[0, 2]
    for k, c0 in centers.items():
        f = fits[k]
        if f is None:
            continue
        S = sector(Q, c0, hw)
        d = S @ f["n"] - f["dist"]
        C.scatter(d * 100, S[:, 2], s=1.2, c=COL[k], lw=0, alpha=0.5, label=k)
    C.axvline(0, c=INK, lw=1.0)
    C.axvspan(-3, 3, color=MUT, alpha=0.08, lw=0)
    C.set_xlim(-40, 40)
    C.set_title("③ 옆에서 본 섹터 — 가로축은 맞춘 평면과의 거리, 세로축은 높이",
                fontsize=10, fontweight="bold", loc="left")
    C.set_xlabel("평면에서의 편차 (cm)   ← 0 에 붙은 수직 띠가 벽")
    C.set_ylabel("z (m)")
    C.legend(frameon=False, fontsize=9, markerscale=6)
    C.grid(True, color=GRID, lw=0.5); C.set_axisbelow(True)

    # ── (4) 회전 자기 시험 ──────────────────────────────────
    D = ax[1, 0]
    rot, sh = selftest(Q, centers, hw)
    if rot:
        tr = [r["truth"] for r in rot]
        for k in centers:
            D.plot(tr, [r[k] - r["truth"] for r in rot], "o-", ms=5, lw=1.4,
                   c=COL[k], label=k, alpha=0.85)
        D.plot(tr, [r["err"] for r in rot], "s-", ms=7, lw=2.4, c="#CC79A7",
               label=f"합산 ({len(centers)}방향)", zorder=5)
        D.axhspan(-0.5, 0.5, color="#009E73", alpha=0.10, lw=0)
        D.axhline(0, c=MUT, lw=0.9)
        D.annotate("채택 기준 ±0.5°", xy=(tr[-1], 0.5), xytext=(-4, 4),
                   textcoords="offset points", ha="right", fontsize=8, color="#009E73")
        D.set_xlabel("소프트웨어로 건 회전각 (°)  — 정답")
        D.set_ylabel("되찾은 값 − 정답 (°)")
        D.legend(frameon=False, fontsize=9, ncol=2)
    D.set_title("④ 자기 시험 — 정확히 아는 회전을 걸고 되찾은 오차",
                fontsize=10, fontweight="bold", loc="left")
    D.grid(True, color=GRID, lw=0.5); D.set_axisbelow(True)

    # ── (5) 기울기 시험 — 3D 로 고친 이유 ───────────────────
    E = ax[1, 1]
    rows = selftest_tilt(P, centers, hw, max_elev, level_err)
    SER = (("2d", "2D 투영 (옛 방식)", "#D55E00", "o"),
           ("3d", "3D 평면 (레벨링 없음)", "#0072B2", "s"),
           ("3dle", f"3D 평면 + 레벨링({level_err:.1f}° 오차)", "#009E73", "^"))
    if rows:
        # 가로축을 기울기 크기로 두면 (5°,0°) 와 (0°,5°) 가 같은 x 에 겹쳐 선이
        # 지그재그가 된다. roll/pitch 조합 자체를 축으로 쓴다.
        rows = sorted(rows, key=lambda r: (r["tilt"], r["roll"]))
        xs = list(range(len(rows)))
        lab_x = [f"{r['roll']:g}/{r['pitch']:g}" for r in rows]
        for tag, lab, col, mk in SER:
            E.plot(xs, [max(r[f"d_{tag}"], 1e-3) for r in rows], mk + "-",
                   ms=6, lw=1.8, c=col, label=lab)
        E.axhline(0.5, c="#009E73", lw=1.0, ls=(0, (4, 3)))
        E.annotate("채택 기준 0.5cm", xy=(xs[-1], 0.5), xytext=(-4, 4),
                   textcoords="offset points", ha="right", fontsize=8, color="#009E73")
        E.set_yscale("log")
        E.set_xticks(xs); E.set_xticklabels(lab_x)
        E.set_xlabel("센서에 건 roll/pitch (°)  — 벽까지 실제 거리는 안 변한다")
        E.set_ylabel("거리 추정 변화 |Δ| (cm, 로그)")
        E.legend(frameon=False, fontsize=9, loc="upper left")
    E.set_title("⑤ 기울기 시험 — 2D 는 기울기가 그대로 거리 오차가 된다",
                fontsize=10, fontweight="bold", loc="left")
    E.grid(True, color=GRID, lw=0.5, which="both"); E.set_axisbelow(True)

    # ── (6) 기울기 시험의 yaw 쪽 ────────────────────────────
    F = ax[1, 2]
    if rows:
        for tag, lab, col, mk in SER:
            F.plot(xs, [max(abs(r[f"yaw_{tag}"]), 1e-3) for r in rows], mk + "-",
                   ms=6, lw=1.8, c=col, label=lab)
        F.axhline(0.5, c="#009E73", lw=1.0, ls=(0, (4, 3)))
        F.annotate("채택 기준 0.5°", xy=(xs[-1], 0.5), xytext=(-4, 4),
                   textcoords="offset points", ha="right", fontsize=8, color="#009E73")
        F.set_yscale("log")
        F.set_xticks(xs); F.set_xticklabels(lab_x)
        F.set_xlabel("센서에 건 roll/pitch (°)  — 실제 yaw 는 0 이다")
        F.set_ylabel("가짜 yaw |Δ| (°, 로그)")
        F.legend(frameon=False, fontsize=9, loc="upper left")
    F.set_title("⑥ 기울기가 만드는 가짜 yaw — 거리와 달리 레벨링이 필요한 쪽",
                fontsize=10, fontweight="bold", loc="left")
    F.grid(True, color=GRID, lw=0.5, which="both"); F.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(path, dpi=145, facecolor="white")
    print(f"\n그림 저장: {path}")


if __name__ == "__main__":
    sys.exit(main())
