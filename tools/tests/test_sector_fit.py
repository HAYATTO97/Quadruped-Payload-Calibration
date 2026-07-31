#!/usr/bin/env python3
"""lidar_sector_fit 검증 — 정답을 정확히 아는 합성 방으로.

실제 점군으로 하는 `--selftest`/`--tilt-test` 는 벽이 **진짜 평면인지 자체가 미지수**다.
1cm 짜리 오차가 나와도 그게 알고리즘 탓인지 벽에 붙은 게시물 탓인지 가릴 수 없다.
여기서는 방을 직접 만든다 — 벽 위치·법선·로봇 자세가 전부 우리가 정한 값이므로
남은 차이는 전부 알고리즘 오차다.

합성은 L2 의 실측 성질을 따른다: 수직 FOV 0~+90°(위쪽 반구만), 거리 노이즈 1cm,
사거리 8m. 그래서 "천장이 점군을 지배하고 바닥은 안 보인다" 는 조건이 재현된다.

검증 항목:
  1. 기울기 없는 기본 피팅 — 거리·법선각·면기울기
  2. **기울기 불변성** — roll/pitch 를 걸어도 3D 평면 거리는 안 변한다 (이 파일의 존재 이유)
  3. 같은 조건에서 2D 투영은 무너진다 (고친 것이 실재하는 문제였음을 못박는다)
  4. 회전·이동 되찾기
  5. 이상치 한 방향이 나머지를 오염시키지 않는다 (combine_yaw 중앙값)
  6. 레벨링 오차 예산
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lidar_sector_fit import (                                    # noqa: E402
    apply_rot, axis_name, blocked_ranges, combine_yaw, fit_all, fit_sector,
    gravity_from_rp, in_ranges, label_of, level_rot, name_sectors, prep,
    solve_shift, tilt_rot, _rx, _rz)

fails = []


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


# ══════════════════════════════════════════════════════════════
# 합성 방
# ══════════════════════════════════════════════════════════════

# 라이다 원점에서 각 벽까지의 수직 거리와 벽의 법선 방위각(라이다를 향하는 쪽)
WALLS = [
    ("정면", 0.0, 3.0),      # 방위각 0° 쪽에 3.0m
    ("왼쪽", 90.0, 2.0),     # 왼쪽 2.0m
    ("오른쪽", -90.0, 2.5),  # 오른쪽 2.5m
    ("뒤", 180.0, 4.0),      # 뒤 4.0m — 섹터로 쓰지 않지만 방을 닫아 둔다
]
CEIL_Z = 2.4                 # 천장 높이 (라이다 기준)


def make_room(n_per_wall=40000, noise_m=0.01, z_lo=-0.2, seed=0):
    """직사각형 방의 벽·천장에 점을 뿌린다.

    L2 는 위쪽 반구만 보므로 라이다 높이 아래로는 거의 안 찍힌다(z_lo 로 조금만).
    천장을 반드시 넣는다 — 고도각 필터가 실제로 천장을 걸러내는지가 검증 대상이다.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _, az, d in WALLS:
        a = math.radians(az)
        n = np.array([math.cos(a), math.sin(a), 0.0])   # 라이다→벽 방향
        t = np.array([-n[1], n[0], 0.0])               # 벽을 따라가는 방향
        # 벽면을 넉넉히 덮는다. 시야각 제한은 고도각 필터가 알아서 한다.
        s = rng.uniform(-3.5, 3.5, n_per_wall)
        z = rng.uniform(z_lo, CEIL_Z, n_per_wall)
        P = n * d + t[None, :] * s[:, None]
        P[:, 2] = z
        P += rng.normal(0.0, noise_m, P.shape) * n     # 노이즈는 법선 방향으로
        out.append(P)
    # 천장
    m = n_per_wall
    out.append(np.column_stack([rng.uniform(-4, 4, m), rng.uniform(-4, 4, m),
                                np.full(m, CEIL_Z) + rng.normal(0, noise_m, m)]))
    P = np.vstack(out)
    r = np.linalg.norm(P, axis=1)
    return P[r <= 8.0]                                  # 실측 최대 사거리


CENTERS = {"정면": 0.0, "왼쪽": 90.0, "오른쪽": 270.0}
TRUTH = {"정면": 3.0, "왼쪽": 2.0, "오른쪽": 2.5}
HW = 20.0

P0 = make_room()
print(f"합성 방: {len(P0):,} pts  (벽 {len(WALLS)}면 + 천장, 천장 z={CEIL_Z}m)")

# ── 1. 기본 피팅 ────────────────────────────────────────────
print("\n1) 기울기 없는 기본 피팅 — 거리·법선각·면기울기")
Q0 = prep(P0)
base, _ = fit_all(Q0, CENTERS, HW)
for k in CENTERS:
    f = base[k]
    check(f"{k} 피팅 성공", f is not None)
    if f is None:
        continue
    check(f"{k} 거리 오차 <0.3cm", abs(f["dist"] - TRUTH[k]) < 0.003,
          f"{f['dist']:.4f}m (참값 {TRUTH[k]}m, 오차 {(f['dist']-TRUTH[k])*100:+.2f}cm)")
    check(f"{k} 면기울기 <0.5°", f["tilt"] < 0.5, f"{f['tilt']:.3f}°")
    check(f"{k} 법선각 오차 <0.1°",
          abs((f["ang"] - CENTERS[k] + 180) % 360 - 180) < 0.1, f"{f['ang']:.3f}°")
check("천장이 걸러졌다 (면기울기가 전부 수직에 가깝다)",
      all(base[k] and base[k]["tilt"] < 0.5 for k in CENTERS))

# ── 2. 기울기 불변성 (이 파일의 존재 이유) ──────────────────
print("\n2) 기울기 불변성 — 센서를 기울여도 3D 평면 거리는 안 변해야 한다")
print("   (센서만 기울인 것이므로 벽까지 실제 거리는 그대로다)")
for roll, pitch in ((1, 0), (2, 0), (5, 0), (0, 5), (3, 3), (5, 5)):
    R = tilt_rot(roll, pitch)
    Pt = apply_rot(P0, R)
    g = R @ np.array([0.0, 0.0, 1.0])
    Ql = prep(apply_rot(Pt, level_rot(g)))
    fits, yaw = fit_all(Ql, CENTERS, HW, ref={k: v["ang"] for k, v in base.items()})
    de = max(abs(fits[k]["dist"] - TRUTH[k]) for k in CENTERS if fits[k]) * 100
    check(f"roll {roll}° pitch {pitch}° → 거리 오차 <0.5cm", de < 0.5, f"{de:.3f}cm")
    check(f"roll {roll}° pitch {pitch}° → 가짜 yaw <0.5°", abs(yaw) < 0.5,
          f"{yaw:+.3f}°")

# ── 3. 같은 조건에서 2D 투영은 무너진다 ─────────────────────
print("\n3) 옛 2D 투영 — 같은 데이터에서 기울기가 그대로 거리 오차가 된다")
print("   벽 점 평균 높이 ~1.1m 라 예측 오차는 대략 1.1m·tan(β)")
for roll in (1, 2, 5):
    Pt = apply_rot(P0, tilt_rot(roll, 0))
    Qt = prep(Pt)
    f2 = {k: fit_sector(Qt, c, HW, planar=False) for k, c in CENTERS.items()}
    f3 = {k: fit_sector(Qt, c, HW) for k, c in CENTERS.items()}
    e2 = max(abs(f2[k]["dist"] - TRUTH[k]) for k in CENTERS if f2[k]) * 100
    e3 = max(abs(f3[k]["dist"] - TRUTH[k]) for k in CENTERS if f3[k]) * 100
    check(f"roll {roll}° — 2D 가 3D 보다 나쁘다", e2 > e3 * 3,
          f"2D {e2:.2f}cm vs 3D(레벨링 없음) {e3:.2f}cm")
    if roll == 5:
        check("roll 5° 에서 2D 는 채택 기준 0.5cm 를 크게 넘는다", e2 > 5.0,
              f"{e2:.2f}cm")

# ── 4. 회전·이동 되찾기 ────────────────────────────────────
print("\n4) 정확히 아는 회전·이동을 걸고 되찾기")
ref = {k: v["ang"] for k, v in base.items()}
for th in (0.5, 1.0, 2.0, 5.0, 10.0):
    fits, yaw = fit_all(apply_rot(Q0, _rz(-th)), CENTERS, HW, ref=ref)
    check(f"회전 {th}° 오차 <0.5°", abs(-yaw - th) < 0.5, f"{-yaw:.4f}° ({-yaw-th:+.4f})")
for s in (0.05, 0.10, 0.20):
    fits, _ = fit_all(Q0 - np.array([s, 0.0, 0.0]), CENTERS, HW, ref=ref)
    # 정면 벽은 s 만큼 가까워지고 옆벽은 안 변한다
    e = max(abs(fits["정면"]["dist"] - (TRUTH["정면"] - s)),
            abs(fits["왼쪽"]["dist"] - TRUTH["왼쪽"]),
            abs(fits["오른쪽"]["dist"] - TRUTH["오른쪽"])) * 100
    check(f"이동 {s*100:.0f}cm 오차 <1cm", e < 1.0, f"{e:.3f}cm")

# ── 5. 이상치 한 방향이 나머지를 오염시키지 않는다 ──────────
print("\n5) combine_yaw — 셋 중 하나가 엉뚱한 값을 내도 결과가 끌려가지 않는다")
y, keep = combine_yaw({"정면": -10.0, "왼쪽": 65.8, "오른쪽": -9.8})
check("이상치 배제", abs(y - (-9.9)) < 0.2, f"yaw={y:.2f}°, 채택={keep}")
check("이상치는 채택 목록에서 빠진다", "왼쪽" not in keep, keep)
y2, keep2 = combine_yaw({"정면": -10.0, "왼쪽": -9.9, "오른쪽": -9.8})
check("정상일 때는 셋 다 쓴다 (√N 이득 유지)", len(keep2) == 3, keep2)

# ── 6. 레벨링 오차 예산 ────────────────────────────────────
print("\n6) 레벨링(중력 방향) 오차 예산 — IMU 는 완벽하지 않다")
Pt = apply_rot(P0, tilt_rot(3, 3))
g = tilt_rot(3, 3) @ np.array([0.0, 0.0, 1.0])
for eps in (0.2, 0.5, 1.0, 2.0):
    Ql = prep(apply_rot(Pt, level_rot(_rx(eps) @ g)))
    fits, yaw = fit_all(Ql, CENTERS, HW, ref=ref)
    de = max(abs(fits[k]["dist"] - TRUTH[k]) for k in CENTERS if fits[k]) * 100
    tag = "기준 안" if (de < 0.5 and abs(yaw) < 0.5) else "기준 초과"
    print(f"   ε={eps:.1f}°  거리 {de:5.3f}cm  가짜 yaw {yaw:+6.3f}°   {tag}")
check("IMU 급 오차(0.2°)에서 기준을 지킨다",
      (lambda r: r[0] < 0.5 and abs(r[1]) < 0.5)(
          (lambda f, y: (max(abs(f[k]["dist"] - TRUTH[k]) for k in CENTERS if f[k]) * 100, y))(
              *fit_all(prep(apply_rot(Pt, level_rot(_rx(0.2) @ g))), CENTERS, HW, ref=ref))))

# ── 7. 방향 이름은 센서 축에서 도출된다 ────────────────────
print("\n7) 방향 이름 — 라이다 +X(로봇 전진·ZED2i 정면) 기준으로 방위각에서 도출")
for az, want in ((0, "정면"), (5, "정면"), (90, "왼쪽"), (180, "뒤"),
                 (270, "오른쪽"), (-90, "오른쪽"), (359, "정면")):
    check(f"{az:>4}° → {want}", axis_name(az)[0] == want, axis_name(az))
check("축에서 벗어나면 이름에 벗어난 각이 박힌다", label_of(337) == "정면-23°",
      label_of(337))
check("197° 는 '왼쪽' 이 아니라 '뒤+17°' 다", label_of(197) == "뒤+17°", label_of(197))
ns = name_sectors([337, 197, 222])
check("name_sectors 가 이름을 지어 주지 않는다",
      list(ns) == ["정면-23°", "뒤+17°", "뒤+42°"], list(ns))
ns2 = name_sectors([0, 2, 90])
check("이름이 겹치면 방위각으로 구분한다", len(ns2) == 3, list(ns2))

# ── 8. 변위 해석 — 라벨과 무관하게 로봇 기준 (전후, 좌우) ──
print("\n8) solve_shift — 벽 법선으로 (전후, 좌우) 를 직접 푼다 (라벨 무관)")
for vx, vy in ((0.10, 0.0), (0.0, 0.07), (-0.05, 0.12)):
    Qs = Q0 - np.array([vx, vy, 0.0])
    fits, _ = fit_all(Qs, CENTERS, HW, ref=ref)
    sol = solve_shift(fits, base)
    check(f"이동 ({vx*100:+.0f}, {vy*100:+.0f})cm 되찾기 오차 <1cm",
          sol is not None and abs(sol["dx"] - vx) < 0.01 and abs(sol["dy"] - vy) < 0.01,
          None if sol is None else
          f"({sol['dx']*100:+.2f}, {sol['dy']*100:+.2f})cm cond={sol['cond']:.2f}")
# 평행한 벽만 주면 한 방향이 결정 불가여야 한다 — 조건수가 그걸 알려 준다
par = {k: v for k, v in base.items() if k == "정면"}
par2, _ = fit_all(Q0, {"정면": 0.0}, HW, ref=ref)
sol1 = solve_shift(par2, par)
check("벽 1면이면 변위를 풀지 않는다 (None)", sol1 is None, sol1)

# ── 9. 근접 가림 검출 (라이다 후면 로봇암) ─────────────────
print("\n9) 근접 가림 — 라이다에 붙은 구조물을 '벽 없음' 과 구분한다")
rng9 = np.random.default_rng(7)
ARM_LO, ARM_HI = 125.0, 175.0
# 로봇암은 **가린다** — 그 방위각의 먼 점을 없애고 자기 점으로 대체한다.
# 이걸 빼먹으면 벽 점이 그대로 남아 가림 비율이 안 올라가고 검출이 안 된다
# (실측에서 120~180° 는 점의 100% 가 0.3m 안쪽이었다).
az0 = np.degrees(np.arctan2(P0[:, 1], P0[:, 0])) % 360.0
Pvis = P0[~((az0 >= ARM_LO) & (az0 <= ARM_HI))]
n9 = 6000
th = np.radians(rng9.uniform(ARM_LO, ARM_HI, n9))
arm = np.column_stack([0.10 * np.cos(th), 0.10 * np.sin(th),
                       rng9.uniform(0.0, 0.5, n9)])
Parm = np.vstack([Pvis, arm])
br = blocked_ranges(Parm)
check("가림 구간이 검출된다", len(br) > 0, br)
check("검출 구간이 150° 를 포함한다", bool(in_ranges(150.0, br)), br)
check("정면(0°)은 가림으로 잡히지 않는다", not bool(in_ranges(0.0, br)), br)
q_ex = prep(Parm, exclude=br)
az_ex = np.degrees(np.arctan2(q_ex[:, 1], q_ex[:, 0]))
check("제외 후 그 방향 점이 남지 않는다", not in_ranges(az_ex, br).any(),
      int(in_ranges(az_ex, br).sum()))

# ── 10. pick="far" — 같은 방향의 여러 면 중 '가장 바깥 벽' ──
print("\n10) pick='far' — 가구가 앞을 막아도 공간의 경계(가장 먼 벽)를 잡는다")
rng10 = np.random.default_rng(11)
n10 = 20000
# 정면 벽(3.0m) 앞 1.2m 에 가구 평면 — 섹터 안에서 가구 점이 벽 점보다 많다
furn = np.column_stack([np.full(n10, 1.2) + rng10.normal(0, 0.01, n10),
                        rng10.uniform(-0.44, 0.44, n10),
                        rng10.uniform(0.0, 1.0, n10)])
Q10 = prep(np.vstack([P0, furn]))
f_dense = fit_sector(Q10, 0.0, 20.0)
f_far = fit_sector(Q10, 0.0, 20.0, pick="far")
check("dense 는 가구(1.2m)를 문다 — 기존 방식의 한계 재현",
      f_dense is not None and abs(f_dense["dist"] - 1.2) < 0.05,
      None if f_dense is None else f"{f_dense['dist']:.3f}m")
check("far 는 뒤의 진짜 벽(3.0m)을 잡는다",
      f_far is not None and abs(f_far["dist"] - 3.0) < 0.01,
      None if f_far is None else f"{f_far['dist']:.3f}m rms{f_far['rms']*100:.2f}cm")
# 가장 먼 '것' 이 아니라 가장 먼 '벽' — 노이즈 점 몇 개가 더 멀리 있어도 안 속아야 한다
spray = np.column_stack([rng10.uniform(4.0, 7.0, 60), rng10.uniform(-1, 1, 60),
                         rng10.uniform(0.2, 1.5, 60)])
f_far2 = fit_sector(prep(np.vstack([P0, furn, spray])), 0.0, 20.0, pick="far")
check("더 먼 노이즈 무더기(60점)에는 안 속는다",
      f_far2 is not None and abs(f_far2["dist"] - 3.0) < 0.01,
      None if f_far2 is None else f"{f_far2['dist']:.3f}m")
# 가림 등으로 먼 벽이 아예 없으면 dense 로 후퇴해야 한다
az10 = np.degrees(np.arctan2(P0[:, 1], P0[:, 0]))
P10c = np.vstack([P0[np.abs((az10 + 180) % 360 - 180) > 25], furn])  # 정면 벽 제거
f_fb = fit_sector(prep(P10c), 0.0, 20.0, pick="far")
check("벽 판정 넘는 먼 면이 없으면 dense 로 후퇴 (가구라도 잡는다)",
      f_fb is not None and abs(f_fb["dist"] - 1.2) < 0.05,
      None if f_fb is None else f"{f_fb['dist']:.3f}m")

# ── 부수: gravity_from_rp ↔ level_rot 왕복 ─────────────────
print("\n부수) roll/pitch → 중력 → 레벨링 왕복이 원래 자세를 되돌린다")
for roll, pitch in ((2, 0), (0, 3), (4, -3)):
    g = gravity_from_rp(roll, pitch)
    back = level_rot(g) @ g
    check(f"roll {roll}° pitch {pitch}° → 레벨링 후 중력이 +Z",
          np.allclose(back / np.linalg.norm(back), [0, 0, 1], atol=1e-9),
          f"{back / np.linalg.norm(back)}")

print()
if fails:
    print(f"FAILED {len(fails)}: {fails}")
    sys.exit(1)
print("모든 검증 통과")
