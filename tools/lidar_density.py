#!/usr/bin/env python3
"""Test 0 — Unitree L2 점 밀도 실측.

벽면 평면 피팅으로 로봇 자세를 재는 것이 가능한지 판단하려면, 먼저 벽 영역에
초당 몇 점이 잡히는지를 알아야 한다. 누적 창 길이와 각도 정밀도 예산이 전부
이 값에서 나온다.

방위각 섹터별로 점 밀도를 재고, 각 섹터의 z 밴드 점들에 평면을 피팅해
잔차 RMS 와 인라이어 비율을 함께 낸다 — 밀도만 높고 평면이 아니면 쓸모없다.

사용:
    python3 tools/lidar_density.py --sec 10
    python3 tools/lidar_density.py --sec 10 --dump out.csv   # 점 구름 저장(torch_env 로 그림)

주의: `bash scripts/lidar_up.sh` 로 드라이버가 떠 있어야 한다. 이 스크립트는
도메인/RMW 를 건드리지 않으므로 같은 환경(도메인 123, CycloneDDS)에서 실행할 것.
"""
import argparse
import math
import sys

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2 as pc2


class DensityProbe(Node):
    def __init__(self, topic, duration, zband, rmin, rmax, nsectors):
        super().__init__("lidar_density_probe")
        self.duration = duration
        self.zband = zband
        self.rmin = rmin
        self.rmax = rmax
        self.nsectors = nsectors

        self.msgs = []            # 수집 중에는 파싱하지 않고 원본만 쌓는다
        self.clouds = []          # parse() 후 각 메시지의 (N,3) 배열
        self.stamps = []          # 수신 시각 (ROS time, 초)
        self.fields = None
        self.frame_id = None
        self.t0 = None

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
        )
        self.create_subscription(PointCloud2, topic, self._cb, qos)
        self.get_logger().info(f"{topic} 구독, {duration}s 수집")

    def _cb(self, msg):
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = now
            self.fields = [f.name for f in msg.fields]
            self.frame_id = msg.header.frame_id
        if now - self.t0 > self.duration:
            return
        # 콜백에서 파싱하면(메시지당 ~4700점) 처리가 밀려 메시지를 흘린다 — 그러면 pts/s 가
        # 과소평가된다. 여기서는 메시지만 쌓고 파싱은 수집이 끝난 뒤에 한다.
        self.msgs.append(msg)
        self.stamps.append(now)

    def parse(self):
        for msg in self.msgs:
            rec = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
            pts = np.stack([rec["x"], rec["y"], rec["z"]], axis=-1)
            self.clouds.append(np.asarray(pts, dtype=np.float64).reshape(-1, 3))

    def done(self):
        return self.t0 is not None and (
            self.get_clock().now().nanoseconds * 1e-9 - self.t0 > self.duration
        )


def fit_plane(P):
    """최소제곱 평면 피팅. (normal, d, 잔차) 를 돌려준다. 평면: n·x + d = 0, |n|=1."""
    c = P.mean(axis=0)
    Q = P - c
    # 최소 특이값에 대응하는 특이벡터가 법선
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    n = Vt[-1]
    d = -float(n @ c)
    resid = P @ n + d
    return n, d, resid


def fit_plane_robust(P, thresh=0.05, iters=3):
    """잔차 임계로 인라이어를 걸러가며 재피팅. 물건·모서리 몇 점에 평면이 끌려가는 것을 막는다."""
    idx = np.arange(len(P))
    n = d = None
    for _ in range(iters):
        n, d, resid = fit_plane(P[idx])
        keep = np.abs(resid) < thresh
        if keep.sum() < 20 or keep.all():
            idx = idx[keep] if keep.sum() >= 20 else idx
            break
        idx = idx[keep]
    n, d, resid = fit_plane(P[idx])
    return n, d, resid, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/unilidar/cloud")
    ap.add_argument("--sec", type=float, default=10.0, help="수집 시간(초)")
    ap.add_argument("--zband", type=float, default=0.5,
                    help="바닥·천장을 뺀 z 밴드 반폭(m). |z-zcenter| < zband 만 벽 후보")
    ap.add_argument("--zcenter", type=float, default=0.0,
                    help="z 밴드 중심(m). 라이다 원점이 벽 중간 높이가 아니면 반드시 조정")
    ap.add_argument("--rmin", type=float, default=0.3, help="최소 거리(m) — 로봇 몸체 제거")
    ap.add_argument("--rmax", type=float, default=10.0, help="최대 거리(m)")
    ap.add_argument("--sectors", type=int, default=12, help="방위각 섹터 수")
    ap.add_argument("--plane-thresh", type=float, default=0.05,
                    help="평면 인라이어 잔차 임계(m)")
    ap.add_argument("--dump", default=None, help="누적 점 구름을 CSV 로 저장할 경로")
    args = ap.parse_args()

    rclpy.init()
    node = DensityProbe(args.topic, args.sec, args.zband, args.rmin, args.rmax, args.sectors)
    try:
        while rclpy.ok() and not node.done():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass

    node.parse()
    clouds, stamps = node.clouds, node.stamps
    if not clouds:
        print("점을 하나도 못 받았다. 드라이버가 떠 있는지, 도메인/RMW 가 맞는지 확인할 것.",
              file=sys.stderr)
        node.destroy_node()
        rclpy.shutdown()
        return 1

    span = stamps[-1] - stamps[0] if len(stamps) > 1 else args.sec
    span = max(span, 1e-6)
    per_msg = np.array([len(c) for c in clouds], dtype=float)
    P = np.vstack(clouds)

    print("=" * 68)
    print("Test 0 — 점 밀도 실측")
    print("=" * 68)
    print(f"토픽        : {args.topic}   frame={node.frame_id}")
    print(f"필드        : {node.fields}")
    print(f"수집        : {len(clouds)} msg / {span:.2f}s  →  {len(clouds)/span:.2f} Hz")
    print(f"메시지당 점 : 평균 {per_msg.mean():.0f}  (min {per_msg.min():.0f} / max {per_msg.max():.0f})")
    print(f"전체 점군   : {len(P)} pts  →  {len(P)/span:,.0f} pts/s")

    r = np.linalg.norm(P, axis=1)
    z = P[:, 2]
    print()
    print(f"거리 분포   : p5={np.percentile(r,5):.2f}  중앙={np.median(r):.2f}  "
          f"p95={np.percentile(r,95):.2f}  최대={r.max():.2f} m")
    print(f"z 분포      : p5={np.percentile(z,5):.2f}  중앙={np.median(z):.2f}  "
          f"p95={np.percentile(z,95):.2f}  범위=[{z.min():.2f}, {z.max():.2f}] m")

    # --- 고도각 분포 = 실제 수직 FOV. 사양서가 아니라 이 값이 기준이다. ---
    rr = np.maximum(r, 1e-9)
    elev = np.degrees(np.arcsin(np.clip(z / rr, -1.0, 1.0)))
    print(f"고도각      : min={elev.min():.1f}°  p5={np.percentile(elev,5):.1f}°  "
          f"중앙={np.median(elev):.1f}°  p95={np.percentile(elev,95):.1f}°  max={elev.max():.1f}°")
    below = 100.0 * np.mean(elev < 0)
    print(f"              수평면 아래(고도각<0°) 비율 {below:.1f}%  "
          f"— 낮으면 벽을 로봇 높이에서 보지 못한다는 뜻")
    hist, edges = np.histogram(elev, bins=12)
    for h, lo_e, hi_e in zip(hist, edges[:-1], edges[1:]):
        bar = "#" * int(40 * h / max(hist.max(), 1))
        print(f"   {lo_e:>6.1f}~{hi_e:>6.1f}° {h:>7d} {bar}")

    # --- 벽 후보 필터 ---
    m = (np.abs(z - args.zcenter) < args.zband) & (r > args.rmin) & (r < args.rmax)
    W = P[m]
    print()
    print(f"벽 후보 필터: |z-{args.zcenter}|<{args.zband}  {args.rmin}<r<{args.rmax}  →  "
          f"{len(W)} pts ({100*len(W)/len(P):.1f}%)  =  {len(W)/span:,.0f} pts/s")
    if len(W) < 100:
        print("  ! 벽 후보 점이 너무 적다. --zband / --rmax 를 넓혀서 다시 볼 것.")

    # --- 방위각 섹터별 ---
    print()
    width = 360.0 / args.sectors
    print(f"방위각 섹터별 ({args.sectors}개 × {width:.0f}°, az=atan2(y,x), 0°=+x)")
    print(f"{'섹터':>14} {'pts/s':>9} {'중앙거리':>9} {'평면잔차RMS':>12} {'인라이어':>9} {'법선각':>8}")
    print("-" * 68)
    az = np.degrees(np.arctan2(W[:, 1], W[:, 0]))
    az = (az + 360.0) % 360.0
    sector_rows = []
    for s in range(args.sectors):
        lo, hi = s * width, (s + 1) * width
        sel = (az >= lo) & (az < hi)
        Ps = W[sel]
        nps = len(Ps) / span
        if len(Ps) < 30:
            print(f"{f'{lo:>5.0f}~{hi:<5.0f}':>14} {nps:>9.0f} "
                  f"{'-':>9} {'(점 부족)':>12} {'-':>9} {'-':>8}")
            sector_rows.append((lo, hi, len(Ps), nps, np.nan, np.nan, np.nan, np.nan))
            continue
        n, d, resid, idx = fit_plane_robust(Ps, thresh=args.plane_thresh)
        rms = float(np.sqrt(np.mean(resid ** 2)))
        inl = len(idx) / len(Ps)
        # 법선의 수평면 기울기 — 0°에 가까워야 수직 벽
        tilt = math.degrees(math.asin(min(1.0, abs(float(n[2])))))
        med = float(np.median(np.linalg.norm(Ps, axis=1)))
        print(f"{f'{lo:>5.0f}~{hi:<5.0f}':>14} {nps:>9.0f} {med:>9.2f} "
              f"{rms*100:>10.2f}cm {100*inl:>8.0f}% {tilt:>7.1f}°")
        sector_rows.append((lo, hi, len(Ps), nps, med, rms, inl, tilt))

    # --- 요약 판정 ---
    print()
    good = [r_ for r_ in sector_rows
            if not math.isnan(r_[5]) and r_[5] < 0.03 and r_[6] > 0.8 and r_[7] < 15]
    print(f"평면다운 섹터(잔차<3cm, 인라이어>80%, 법선기울기<15°): {len(good)}/{args.sectors}")
    if good:
        best = sorted(good, key=lambda x: -x[3])[:4]
        print("  밀도 상위:", ", ".join(
            f"{b[0]:.0f}~{b[1]:.0f}° {b[3]:,.0f}pts/s@{b[4]:.1f}m" for b in best))
    print()
    print("창 길이 환산 — 한 섹터에서 N 점을 모으는 데 필요한 시간:")
    for label, need in (("100", 100), ("500", 500), ("2000", 2000)):
        if good:
            top = max(g[3] for g in good)
            print(f"  {label:>5} pts : {need/top:.2f}s (최고밀도 섹터 {top:,.0f} pts/s 기준)")

    if args.dump:
        hdr = "x,y,z"
        np.savetxt(args.dump, P, delimiter=",", header=hdr, comments="", fmt="%.5f")
        print(f"\n점 구름 저장: {args.dump} ({len(P)} pts)")

    node.destroy_node()
    rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
