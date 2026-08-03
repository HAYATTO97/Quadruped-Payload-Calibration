#!/usr/bin/env python3
"""marker_probe 의 여백 측정 검증 — 여백 폭을 우리가 정한 합성 이미지로.

실기 영상으로는 "여백 0.17셀" 이 맞는지 확인할 수 없다. 참값을 모르기 때문이다.
그래서 태그 이미지를 직접 그린다 — 셀 크기와 여백 폭을 픽셀 단위로 우리가 정하면
`quiet_zone()` 이 되찾아야 할 값이 정확히 정해진다.

07-31 실측 재현: 셀 63.6px, 여백 11px = 0.17셀, 바깥 벽 밝기 64.

검증 항목:
  1. 여백 0셀 (태그가 어두운 벽에 직접) → 0셀 근처
  2. 07-31 상황 재현 (0.17셀)
  3. 여백 1셀 / 2셀 → 각각 복원
  4. 임계가 조명에 안 휘둘린다 (전체를 어둡게/밝게 해도 셀 수 동일)
  5. 네 변의 여백이 다르면 **최소값**을 낸다 (약한 변이 판정을 지배해야 한다)
  6. 카메라 파라미터 해상도 분기
  7. 이동 중 거리별 묶기 — **미검출 프레임의 거리를 보간해 분모에 남긴다**
     (빼버리면 실패만 사라져 검출률이 낙관적으로 부풀려진다)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from marker_probe import CELLS, cam_params, dist_bins, quiet_zone  # noqa: E402

NAN = float("nan")

fails = []

CELL = 40                 # 합성 셀 크기 (px)
SIDE = CELL * CELLS       # 태그 한 변 = 320px
WALL = 64                 # 태그 바깥 벽 밝기 (07-31 실측)
PAD = 400                 # 여유 캔버스


def check(name, cond, extra=None):
    print(f"   {'OK  ' if cond else 'FAIL'} {name}"
          + (f"   [{extra}]" if extra is not None else ""))
    if not cond:
        fails.append(name)


def render(margins_px, wall=WALL, white=235, black=25, gain=1.0):
    """태그 + 변마다 다른 흰 여백 + 어두운 벽. margins_px = (상,우,하,좌) 순."""
    n = SIDE + 2 * PAD
    img = np.full((n, n), wall, dtype=np.uint8)
    o = PAD
    # 흰 여백 — 변마다 폭이 다를 수 있으므로 사각형 4개를 각각 그린다
    top, right, bottom, left = margins_px
    img[o - top:o + SIDE + bottom, o - left:o + SIDE + right] = white
    # 태그: 검은 테두리 1셀 + 안쪽에 흑백 패턴 (밝기 분위 계산용)
    img[o:o + SIDE, o:o + SIDE] = black
    inner = o + CELL
    for i in range(6):
        for j in range(6):
            if (i + j) % 2 == 0:
                y, x = inner + i * CELL, inner + j * CELL
                img[y:y + CELL, x:x + CELL] = white
    if gain != 1.0:
        img = np.clip(img.astype(float) * gain, 0, 255).astype(np.uint8)
    corners = np.array([[o, o], [o + SIDE, o],
                        [o + SIDE, o + SIDE], [o, o + SIDE]], dtype=float)
    return img, corners


def measure(margins_px, **kw):
    img, c = render(margins_px, **kw)
    return quiet_zone(img, c, CELL)


def main():
    print(f"\n합성: 셀 {CELL}px, 태그 한 변 {SIDE}px({CELLS}셀), 벽 밝기 {WALL}")

    print("\n1) 여백 0셀 — 태그가 어두운 벽에 직접")
    q = measure((0, 0, 0, 0))
    check("최소 여백 ≈ 0셀", q["min_cells"] < 0.05, f"{q['min_cells']:.3f}셀")

    print("\n2) 07-31 상황 재현 (여백 0.17셀)")
    px = int(round(0.17 * CELL))          # 6.8 → 7px
    q = measure((px, px, px, px))
    check("0.17셀 복원 (±0.05)", abs(q["min_cells"] - 0.17) < 0.05,
          f"{q['min_cells']:.3f}셀 ({px}px)")
    check("불합격으로 판정될 값", q["min_cells"] < 1.0)

    print("\n3) 여백 1셀 / 2셀")
    for want in (1.0, 2.0):
        q = measure((int(want * CELL),) * 4)
        check(f"{want:.0f}셀 복원 (±0.05)", abs(q["min_cells"] - want) < 0.05,
              f"{q['min_cells']:.3f}셀")

    print("\n4) 조명에 안 휘둘린다 (임계를 태그 자신의 흑백에서 잡으므로)")
    base = measure((CELL,) * 4)["min_cells"]
    for g, label in ((0.5, "어둡게 ×0.5"), (1.3, "밝게 ×1.3")):
        q = measure((CELL,) * 4, gain=g)
        check(f"{label}", abs(q["min_cells"] - base) < 0.05,
              f"{q['min_cells']:.3f}셀 vs 기준 {base:.3f}셀")
    # 벽이 밝아도(흰 여백과 구분 안 되면) 과대평가되는 건 물리적으로 맞다 —
    # AprilTag 도 그 경우엔 잘 잡는다. 벽이 더 어두워지는 쪽만 확인한다.
    q = measure((CELL,) * 4, wall=10)
    check("벽이 더 어두워도 동일", abs(q["min_cells"] - base) < 0.05,
          f"{q['min_cells']:.3f}셀")

    print("\n5) 변마다 여백이 다르면 최소값을 낸다")
    q = measure((2 * CELL, 2 * CELL, int(0.3 * CELL), 2 * CELL))
    check("최소값 채택", abs(q["min_cells"] - 0.3) < 0.06,
          f"{q['min_cells']:.3f}셀 (다른 변은 2.0셀)")
    cs = sorted(e["cells"] for e in q["edges"])
    check("나머지 세 변은 2셀", all(abs(x - 2.0) < 0.05 for x in cs[1:]),
          f"{[f'{x:.2f}' for x in cs]}")

    print("\n6) 카메라 파라미터")
    fx, _, cx, _ = cam_params(1920, 1080)
    check("HD1080", abs(fx - 1133.28) < 0.01 and abs(cx - 960.02) < 0.01,
          f"fx={fx}")
    fx7, _, _, _ = cam_params(1280, 720)
    check("HD720", abs(fx7 - 551.14) < 0.01, f"fx={fx7}")
    fxo, _, cxo, _ = cam_params(960, 540)
    check("미등록 해상도는 비례 축소", abs(fxo - 1133.28 / 2) < 0.01
          and abs(cxo - 480) < 0.01, f"fx={fxo:.2f} cx={cxo}")

    print("\n7) 이동 중 거리별 묶기 — 미검출 프레임을 분모에 남기는가")
    # 4.0m → 2.0m 를 10초에 걸쳐 이동(0.2m/s), 10Hz. 3.0m 부근 1초간만 검출 실패.
    rec = []
    for i in range(101):
        t = i * 0.1
        d = 4.0 - 0.2 * t
        fail = 2.9 <= d <= 3.1
        # 실패 구간은 aruco 도 못 잡는다고 두면 거리가 nan 이 된다 (실제와 같은 상황)
        rec.append([t, not fail, not fail,
                    NAN if fail else 1133.28 * 0.5 / d,
                    NAN if fail else d, NAN if fail else 1.4])
    b = dist_bins(rec, 0.5)
    n_binned = sum(len(v) for v in b.values())
    check("보간으로 전부 배정됨", n_binned == len(rec),
          f"{n_binned}/{len(rec)}")
    b30 = b.get(3.0, [])
    ok30 = sum(1 for r in b30 if r[1])
    check("3.0m 구간에 실패가 남아 있다", len(b30) > 0 and ok30 < len(b30),
          f"3.0m: 검출 {ok30}/{len(b30)}")
    b40 = b.get(4.0, [])
    check("4.0m 구간은 100%", b40 and all(r[1] for r in b40),
          f"4.0m: {sum(1 for r in b40 if r[1])}/{len(b40)}")
    # 보간을 안 하고 미검출을 버렸다면 3.0m 구간이 100% 로 보였을 것이다
    check("보간 없이 버렸다면 부풀려졌을 것",
          all(r[1] for r in b30 if not math.isnan(r[4])),
          "검출된 프레임만 세면 3.0m 도 100%")

    print("\n8) 공백이 길면 배정하지 않는다")
    gap = [[0.0, True, True, 100.0, 4.0, 1.4],
           [5.0, False, False, NAN, NAN, NAN],      # 앞뒤 공백 10s
           [10.0, True, True, 200.0, 2.0, 1.4]]
    b = dist_bins(gap, 0.5, max_gap=2.0)
    check("공백 큰 프레임 제외", sum(len(v) for v in b.values()) == 2,
          f"{sum(len(v) for v in b.values())}/3")

    print("\n" + "=" * 60)
    if fails:
        print(f"실패 {len(fails)}건: {fails}")
        return 1
    print("전부 통과")
    return 0


if __name__ == "__main__":
    sys.exit(main())
