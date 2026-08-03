#!/usr/bin/env python3
"""마커 정적 검출 프로브 — 후문 세션 0 의 go/no-go 게이트.

**왜 필요한가** — 07-31 에 `pupil_apriltags` 가 0개를 내는데 ARUCO 로는 잡히는 상태였고,
원인은 검은 테두리 바깥 **흰 여백(quiet zone)이 0.17셀**뿐인 것이었다(AprilTag 요구 ≥1셀).
그 상태로 세션을 시작하면 데이터를 통째로 날린다. 세션 전에 2분 안에 확인해야 한다.

**핵심 지표는 검출률이 아니라 여백 셀 수다.** 검출률은 결과일 뿐이고, 여백이 근본
원인이다. 그리고 여백을 **셀 단위**로 재면 거리에 무관하다 — 태그도 여백도 거리에
같은 비율로 작아지므로 1셀은 어디서 봐도 1셀이다. (단 멀어지면 블러·해상도가 여백을
갉아먹으므로 **실제 배치 거리에서** 재야 한다.)

**ARUCO 를 같이 돌리는 이유** — AprilTag 이 0개일 때 태그가 없는 건지 여백 때문인지
가려야 한다. ARUCO(`DICT_APRILTAG_36H11`)는 적응 임계+컨투어라 얇은 여백에 관대해서,
"태그는 멀쩡히 있는데 AprilTag 이 못 잡는다" 를 증명하고 **여백을 잴 좌표를 준다.**
검출기를 ARUCO 로 바꾸자는 뜻이 아니다 — 바꾸면 코너 정밀화가 달라져 06-12 와 비교가
끊긴다. ARUCO 는 여기서 **측정 도구**로만 쓴다.

검출기 설정은 `sac_calibrator` 와 같게 맞춘다 (family/quad_sigma/decode_sharpening/
quad_decimate). 다르면 여기서 나온 판정이 실제 세션에 적용되지 않는다.

사용 (ZED 가 떠 있어야 한다 — 사용자 터미널에서):
    python3 tools/marker_probe.py --seconds 10
    python3 tools/marker_probe.py --seconds 10 --save   # 주석 붙인 프레임도 저장

**배치 거리(기본 4m)에서 볼 것.** 06-12 실측으로 기준선 수집이 4.13m 에서 일어나고
검출률이 거기서 가장 나쁘다(1.0~1.5m 66% → 4.0~4.5m 36%). 근접에서 통과해도
4m 에서 떨어질 수 있다.
"""
import argparse
import math
import os
import statistics
import sys
import time
from datetime import datetime

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image

try:
    import cv2
except ImportError:
    cv2 = None
try:
    from pupil_apriltags import Detector as AprilTagDetector
except ImportError:
    AprilTagDetector = None

# sac_calibrator.py:118 과 같은 값 — SDK 가 만드는 rectified 이미지 기준이다
ZED2I = {(1920, 1080): (1133.28, 1133.28, 960.02, 541.67),
         (1280, 720): (551.14, 551.14, 638.00, 359.73)}
CELLS = 8          # tag36h11 = 6x6 데이터 + 테두리 1셀씩 = 한 변 8셀


def cam_params(w, h):
    if (w, h) in ZED2I:
        return ZED2I[(w, h)]
    fx, fy, _, _ = ZED2I[(1920, 1080)]
    return fx * w / 1920, fy * h / 1080, w / 2.0, h / 2.0


def to_gray(msg):
    """sensor_msgs/Image → 그레이. calibrator._raw_image_to_gray 와 같은 인코딩 지원."""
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


def sample(gray, x, y):
    """부동소수 좌표의 밝기 (최근접). 화면 밖이면 None."""
    xi, yi = int(round(x)), int(round(y))
    if 0 <= yi < gray.shape[0] and 0 <= xi < gray.shape[1]:
        return float(gray[yi, xi])
    return None


def quiet_zone(gray, corners, cell_px, max_cells=4.0):
    """네 변 바깥의 밝은 여백 길이를 셀 단위로 잰다.

    임계는 절대값이 아니라 **태그 자신의 흑백에서** 잡는다 — 조명이 바뀌어도 성립해야
    하고, AprilTag 이 보는 것도 "검은 테두리 대비 밝은 배경" 이라는 상대 관계다.
    태그 안쪽 밝기의 10/90 분위를 흑/백 기준으로 삼고 그 중간을 문턱으로 쓴다.
    """
    c = np.asarray(corners, dtype=float)
    center = c.mean(axis=0)

    # 태그 안쪽 밝기 분포 (테두리 안쪽 0.5셀은 빼고 — 경계 흐림 회피)
    xs, ys = c[:, 0], c[:, 1]
    x0, x1 = int(max(0, xs.min())), int(min(gray.shape[1], xs.max()))
    y0, y1 = int(max(0, ys.min())), int(min(gray.shape[0], ys.max()))
    inner = gray[y0:y1, x0:x1]
    if inner.size < 100:
        return None
    black = float(np.percentile(inner, 10))
    white = float(np.percentile(inner, 90))
    thresh = (black + white) / 2.0

    out = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        mid = (a + b) / 2.0
        n = mid - center
        norm = np.linalg.norm(n)
        if norm < 1e-6:
            return None
        n = n / norm
        run = 0.0
        beyond = None
        steps = int(max_cells * cell_px)
        for s in range(1, steps + 1):
            v = sample(gray, mid[0] + n[0] * s, mid[1] + n[1] * s)
            if v is None:
                break
            if v > thresh:
                run = s
            else:
                beyond = v
                break
        out.append({"cells": run / cell_px, "px": run,
                    "beyond": beyond if beyond is not None else float("nan")})
    return {"edges": out, "black": black, "white": white, "thresh": thresh,
            "min_cells": min(e["cells"] for e in out)}


def dist_bins(rec, bin_m, max_gap=2.0):
    """프레임 기록을 거리 구간별로 묶는다. rec = [t, at_ok, ar_ok, side, dist, cells].

    **미검출 프레임은 거리를 모른다** (태그를 못 찾았으니 크기도 모른다). 그런데 거리별
    검출률을 낼 때 정작 중요한 건 그 미검출 프레임이 어느 거리에서 났느냐다 — 빼버리면
    분모에서 실패만 사라져 검출률이 낙관적으로 부풀려진다. 그래서 검출된 이웃에서 시간
    선형 보간한다(로봇이 일정 속도로 움직이므로 타당). 공백이 `max_gap` 을 넘으면 못
    믿으므로 그 프레임은 제외한다.
    """
    anchors = [(r[0], r[4]) for r in rec if not math.isnan(r[4])]
    anchors.sort()
    bins = {}
    for r in rec:
        d = r[4]
        if math.isnan(d):
            lo = hi = None
            for at_, ad_ in anchors:
                if at_ <= r[0]:
                    lo = (at_, ad_)
                elif hi is None:
                    hi = (at_, ad_)
                    break
            if not (lo and hi and hi[0] - lo[0] <= max_gap):
                continue
            w = (r[0] - lo[0]) / (hi[0] - lo[0]) if hi[0] > lo[0] else 0.0
            d = lo[1] + w * (hi[1] - lo[1])
        bins.setdefault(round(d / bin_m) * bin_m, []).append(r)
    return bins


class Probe(Node):
    def __init__(self, a):
        super().__init__("marker_probe")
        self.a = a
        self.frames = []          # (t, gray)
        self._last = 0.0
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=2)
        self.create_subscription(Image, a.topic, self._cb, qos)
        self.n_recv = 0
        self.enc_bad = None

    def _cb(self, msg):
        self.n_recv += 1
        t = time.time()
        if t - self._last < 1.0 / self.a.hz:
            return
        g = to_gray(msg)
        if g is None:
            self.enc_bad = msg.encoding
            return
        self._last = t
        self.frames.append((t, g))


def main():
    ap = argparse.ArgumentParser(description="마커 정적 검출 프로브 (세션 0 go/no-go)")
    ap.add_argument("--topic", default="/zed/zed_node/rgb/image_rect_color")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--hz", type=float, default=10.0,
                    help="분석 주기. 기본값은 세션의 marker_detect_hz(10) 와 같다 — "
                         "달리 두면 여기서 나온 검출률이 세션에 적용되지 않는다")
    ap.add_argument("--bin-m", type=float, default=0.5,
                    help="이동 중 거리별 검출률의 구간 폭(m)")
    ap.add_argument("--csv", default=None,
                    help="프레임별 검출·거리·여백을 CSV 로 남긴다 (이동 시험용)")
    ap.add_argument("--marker-size", type=float, default=0.50, help="태그 한 변(m)")
    ap.add_argument("--family", default="tag36h11")
    ap.add_argument("--quad-sigma", type=float, default=0.8)
    ap.add_argument("--decode-sharpening", type=float, default=0.5)
    ap.add_argument("--quad-decimate", type=float, default=1.0)
    ap.add_argument("--need-cells", type=float, default=1.0,
                    help="합격 여백(셀). AprilTag 요구가 1셀, 권장 2셀")
    ap.add_argument("--save", action="store_true", help="마지막 프레임을 이미지로 저장")
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()

    if cv2 is None:
        print("[중단] OpenCV 가 없다. 여백 측정·ARUCO 대조가 둘 다 불가능하다.")
        return 1
    if AprilTagDetector is None:
        print("[주의] pupil_apriltags 가 없다 — 실제 세션이 쓰는 검출기를 못 돌린다. "
              "ARUCO 위치 확인과 여백 측정만 한다.\n")

    rclpy.init()
    node = Probe(a)
    print(f"토픽 {a.topic} 대기 ({a.seconds:.0f}s, 분석 {a.hz}Hz)...")
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.1)

    frames, n_recv, enc_bad = node.frames, node.n_recv, node.enc_bad
    node.destroy_node()
    rclpy.shutdown()

    if enc_bad:
        print(f"[중단] 지원 안 되는 image encoding: '{enc_bad}'")
        return 1
    if not frames:
        print(f"[중단] 프레임 0개. ZED 가 떠 있는지, 토픽 이름이 맞는지 확인할 것.\n"
              f"        ros2 topic hz {a.topic}")
        return 1

    h, w = frames[0][1].shape[:2]
    fx, fy, cx, cy = cam_params(w, h)
    span = frames[-1][0] - frames[0][0]
    print(f"\n수신 {n_recv}프레임 ({n_recv / max(span, 1e-9):.1f}Hz), "
          f"분석 {len(frames)}프레임, {w}x{h}, fx={fx:.1f}")

    det = None
    if AprilTagDetector is not None:
        det = AprilTagDetector(families=a.family, nthreads=4,
                               quad_decimate=a.quad_decimate,
                               quad_sigma=a.quad_sigma,
                               decode_sharpening=a.decode_sharpening,
                               refine_edges=True)
    adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)
    aparams = cv2.aruco.DetectorParameters()
    adet = cv2.aruco.ArucoDetector(adict, aparams)

    n_at = n_ar = 0
    qz, sides, last_corners, last_gray = [], [], None, None
    rec = []          # 프레임별 (t, apriltag, aruco, side_px, dist_m, min_cells)
    for t, g in frames:
        at_ok = bool(det is not None and det.detect(g, estimate_tag_pose=False))
        n_at += at_ok
        corners, ids, _ = adet.detectMarkers(g)
        if ids is None or len(corners) == 0:
            rec.append([t, at_ok, False, NAN, NAN, NAN])
            continue
        n_ar += 1
        c = corners[0].reshape(4, 2)
        side = float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))
        sides.append(side)
        q = quiet_zone(g, c, side / CELLS)
        if q:
            qz.append(q)
        rec.append([t, at_ok, True, side, fx * a.marker_size / side,
                    q["min_cells"] if q else NAN])
        last_corners, last_gray = c, g

    n = len(frames)
    print(f"\n검출률")
    if det is not None:
        print(f"  AprilTag (pupil_apriltags, 실제 세션이 쓰는 것)  "
              f"{n_at:3d}/{n} = {n_at / n * 100:5.1f}%")
    print(f"  ARUCO (위치 확인·여백 측정용)                    "
          f"{n_ar:3d}/{n} = {n_ar / n * 100:5.1f}%")

    if not sides:
        print("\n[NO-GO] 두 검출기 모두 태그를 못 찾았다. 태그가 화면 안에 있는지, "
              "초점·노출이 맞는지 확인할 것.")
        return 2

    side = statistics.median(sides)
    cell = side / CELLS
    dist = fx * a.marker_size / side
    print(f"\n태그 기하 (중앙값)")
    print(f"  변 길이   {side:7.1f} px      셀 {cell:5.1f} px")
    print(f"  추정 거리 {dist:7.2f} m       (태그 {a.marker_size}m 가정)")

    verdict, why = "GO", []
    if not qz:
        print("\n[NO-GO] 여백을 못 쟀다 (태그가 화면 가장자리에 걸렸을 수 있다).")
        return 2

    mins = [q["min_cells"] for q in qz]
    minc = statistics.median(mins)
    names = ["변1", "변2", "변3", "변4"]
    print(f"\n여백(quiet zone) — AprilTag 요구 ≥{a.need_cells:.1f}셀 "
          f"(1셀 = {a.marker_size / CELLS * 100:.1f}cm = {cell:.1f}px)")
    for i in range(4):
        cs = statistics.median([q["edges"][i]["cells"] for q in qz])
        bs = [q["edges"][i]["beyond"] for q in qz
              if not math.isnan(q["edges"][i]["beyond"])]
        b_txt = f"{statistics.median(bs):5.0f}" if bs else "    —"
        print(f"  {names[i]}  {cs:5.2f}셀 ({cs * cell:5.1f}px)   바깥 밝기 {b_txt}")
    q0 = qz[-1]
    print(f"  태그 흑/백 {q0['black']:.0f}/{q0['white']:.0f}  문턱 {q0['thresh']:.0f}")
    print(f"  **최소 여백 {minc:.2f}셀**")

    if minc < a.need_cells:
        verdict = "NO-GO"
        need_cm = (a.need_cells - minc) * a.marker_size / CELLS * 100
        why.append(f"여백 {minc:.2f}셀 < 요구 {a.need_cells:.1f}셀 — "
                   f"흰 종이를 최소 {need_cm:.1f}cm 더 두를 것 "
                   f"(권장 2셀 = {a.marker_size / CELLS * 200:.1f}cm)")
    if det is not None and n_at / n < 0.5:
        verdict = "NO-GO"
        why.append(f"AprilTag 검출률 {n_at / n * 100:.0f}% — 실제 세션이 쓰는 검출기가 "
                   f"이 정도면 기준선 수집(게이트 5프레임)이 절반은 실패한다")
    if det is not None and n_ar - n_at > 0.3 * n:
        why.append(f"ARUCO 는 {n_ar}개인데 AprilTag 은 {n_at}개 — 태그는 멀쩡하고 "
                   f"AprilTag 의 quad 검출만 실패하는 상태다(여백이 전형적 원인)")

    # ── 이동 중이었다면 거리별로 나눠 본다 ──
    # 정지 프로브는 "여백이 충분한가" 만 답한다. 실제 세션에서는 로봇이 walk 모드로
    # 흔들리거나 전진하는 중이라 **모션 블러**가 여백을 갉아먹는데, 그건 정지 측정으로는
    # 못 본다. 걸으면서 돌리면 이 표가 그 답이다.
    d_known = [r[4] for r in rec if not math.isnan(r[4])]
    if d_known and (max(d_known) - min(d_known)) > 0.5:
        bins = dist_bins(rec, a.bin_m)
        print(f"\n거리별 AprilTag 검출률 (이동 구간 "
              f"{min(d_known):.2f}~{max(d_known):.2f}m)")
        for k in sorted(bins):
            rs = bins[k]
            n_ok = sum(1 for x in rs if x[1])
            mc = [x[5] for x in rs if not math.isnan(x[5])]
            print(f"  {k:4.1f}m  {len(rs):4d}프레임  검출 {n_ok / len(rs) * 100:5.1f}%"
                  + (f"   여백 {statistics.median(mc):.2f}셀" if mc else ""))
        print("  (정지 프로브와 달리 이 값에는 모션 블러가 들어 있다 — "
              "실제 세션에 가까운 조건이다)")

    if a.csv:
        os.makedirs(os.path.dirname(os.path.abspath(a.csv)) or ".", exist_ok=True)
        with open(a.csv, "w") as f:
            f.write("t,apriltag,aruco,side_px,dist_m,min_cells\n")
            for r in rec:
                f.write(f"{r[0]:.4f},{int(r[1])},{int(r[2])},"
                        f"{r[3]:.2f},{r[4]:.4f},{r[5]:.4f}\n")
        print(f"\n프레임 로그: {a.csv}  ({len(rec)}행)")

    print(f"\n{'=' * 60}\n판정: {verdict}")
    for x in why:
        print(f"  - {x}")
    if verdict == "GO":
        print(f"  여백 {minc:.2f}셀, AprilTag 검출률 "
              f"{n_at / n * 100:.0f}% — 세션 진행 가능")
    print(f"  ※ 이 값은 거리 {dist:.2f}m 기준이다. 실제 배치 거리(기본 4m)에서 "
          f"다시 볼 것 — 멀어지면 블러가 여백을 갉아먹는다.")

    if a.save and last_gray is not None:
        out = a.outdir or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), os.pardir, "results",
            "payload_rl", "marker_probe")
        out = os.path.abspath(out)
        os.makedirs(out, exist_ok=True)
        img = cv2.cvtColor(last_gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(img, [last_corners.astype(int)], True, (0, 255, 0), 2)
        cv2.putText(img, f"{minc:.2f} cells  {dist:.2f}m  {verdict}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (0, 0, 255) if verdict == "NO-GO" else (0, 200, 0), 2)
        p = os.path.join(out, f"probe_{datetime.now():%Y%m%d_%H%M%S}.png")
        cv2.imwrite(p, img)
        print(f"\n저장: {p}")

    return 0 if verdict == "GO" else 2


if __name__ == "__main__":
    sys.exit(main())
