#!/usr/bin/env python3
"""벽면 평면 피팅으로 로봇 자세 (x, y, yaw) 를 추정하는 노드.

마커(AprilTag) 계측의 대안 후보다. 마커는 검출률 22~35%·프레임 산포 ±2.2~2.6cm 로
모든 지표의 표본을 얇게 만드는 병목인데, 벽은 항상 거기 있고 점이 수천 개 잡힌다.

원리 — 벽면에 평면을 피팅하면 법선에서 yaw 가 바로 나온다(마커처럼 크기를 알 필요 없음).
직교하는 벽 2개가 보이면 (x, y, yaw) 가 완전히 정해진다.

측정은 **절대 좌표가 아니라 기준 시점으로부터의 변화량**으로 낸다. 두 계측을 비교할 때
장착 오프셋이 자동 상쇄되고, 방의 절대 치수를 알 필요도 없다. 기준은 노드 시작 시 한 번
잡히고 `/lidar_wall/set_reference` 로 다시 잡을 수 있다.

설계 메모 — 천장을 z 밴드로 자르지 않고 **법선이 수평인 평면만** 받는다(천장·바닥은 법선이
수직이라 자동 배제). Unitree L2 는 장착면 위쪽 반구만 보므로(실측 고도각 0.8~89.6°) z 밴드로
자르면 지평선 근처 소수 점만 남아 손해다. 높이 전체를 쓰면 점이 수십 배 늘어난다.

사용:
    bash scripts/lidar_up.sh            # 드라이버 (별도 터미널)
    python3 tools/lidar_wall_pose.py --csv out.csv
    bash scripts/foxglove_up.sh         # GUI 로 볼 때

Foxglove 에서 볼 것:
    TF room→unilidar_lidar 가 발행되므로 Display frame 을 `room` 으로 두면
    **벽은 고정되고 라이다/로봇이 움직인다.** /unilidar/cloud 를 켜면 벽에 찍힌 점이 보이고,
    /lidar_wall/points_front·points_side 는 실제로 평면에 채택된 인라이어만 보여준다.
"""
import argparse
import csv
import math
import sys
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import PoseStamped, Point, TransformStamped
from nav_msgs.msg import Path
from sensor_msgs.msg import PointCloud2, PointField, Imu
from sensor_msgs_py import point_cloud2 as pc2
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

ROOM_FRAME = "room"


# ══════════════════════════════════════════════════════════════
# 기하 유틸
# ══════════════════════════════════════════════════════════════

def fit_plane_svd(P):
    """최소제곱 평면. 반환 (n, d, resid) — 평면은 n·x + d = 0, |n| = 1."""
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[-1]
    d = -float(n @ c)
    return n, d, P @ n + d


def normalize_toward_lidar(n, d):
    """부호 규약: d < 0 이 되도록 뒤집는다.

    그러면 라이다 원점에서 평면까지 거리 = -d 이고, n 은 라이다에서 벽을 향한다.
    (평면 x=3 이면 n=(1,0,0), d=-3 → 거리 3, 법선이 벽 쪽.)
    """
    if d > 0:
        return -n, -d
    return n, d


def detect_walls_hough(P, a, rng):
    """수직 벽들을 한 번에 찾는다. 반환: 벽 dict 리스트 (인라이어 많은 순).

    **왜 RANSAC 이 아닌가** — 주 벽이 전체 점의 8% 정도밖에 안 되면 무작위 3점이 모두
    그 벽에 놓일 확률이 0.06% 라, 99% 신뢰로 찾으려면 ~7500 회가 필요하다(실측에서
    300회로는 벽이 눈앞에 있어도 놓쳤다). 5Hz 예산에 안 맞는다.

    수직 벽은 XY 평면에 투영하면 **직선**이므로 2D Hough 로 모든 벽을 한 번에 찾을 수
    있다. 누적은 행렬곱 한 번이라 점 수에 선형이고, 벽이 몇 개든 비용이 같다.
    """
    if len(P) < a.min_inliers:
        return []
    sin_max = math.sin(math.radians(a.max_tilt))

    # 천장을 빼둔다 — 점 수로는 천장이 압도적이라 누적 배열의 바닥 잡음을 키운다.
    # (L2 는 장착면 아래를 못 보므로 바닥은 애초에 없다.)
    r = np.linalg.norm(P, axis=1)
    elev = np.degrees(np.arcsin(np.clip(P[:, 2] / np.maximum(r, 1e-9), -1, 1)))
    Q = P[elev < a.max_elev]
    if len(Q) < a.min_inliers:
        return []

    # 누적 단계는 부분표본으로 충분하다 (피크 위치만 알면 되고, 정밀도는 재피팅이 낸다)
    S = Q if len(Q) <= a.hough_pts else Q[rng.choice(len(Q), a.hough_pts, replace=False)]

    n_th = int(round(180.0 / a.theta_res))
    th = np.radians(np.arange(n_th) * a.theta_res)
    rho = S[:, :2] @ np.vstack([np.cos(th), np.sin(th)])        # (N, n_th)
    n_rho = int(round(2 * a.rmax / a.rho_res))
    rb = np.floor((rho + a.rmax) / a.rho_res).astype(np.int32)
    ok = (rb >= 0) & (rb < n_rho)
    flat = (np.arange(n_th, dtype=np.int32)[None, :] * n_rho + rb)
    acc = np.bincount(flat[ok].ravel(), minlength=n_th * n_rho).reshape(n_th, n_rho)

    # 부분표본 기준 임계 — 전체 점으로 환산했을 때 min_inliers 가 되도록 낮춘다
    scale = len(S) / len(Q)
    peak_min = max(20, int(a.min_inliers * scale * 0.5))

    th_sup = max(1, int(round(a.nms_theta / a.theta_res)))
    rho_sup = max(1, int(round(a.nms_rho / a.rho_res)))

    walls = []
    for _ in range(a.max_planes):
        i = int(np.argmax(acc))
        ti, ri = divmod(i, n_rho)
        if acc[ti, ri] < peak_min:
            break
        # 다음 피크를 위해 이 봉우리 주변을 지운다
        t0, t1 = max(0, ti - th_sup), min(n_th, ti + th_sup + 1)
        r0, r1 = max(0, ri - rho_sup), min(n_rho, ri + rho_sup + 1)
        acc[t0:t1, r0:r1] = 0

        # 피크 → 전체 점군에서 인라이어를 모아 3D 평면으로 재피팅
        theta = th[ti]
        rho_c = (ri + 0.5) * a.rho_res - a.rmax
        nrm = np.array([math.cos(theta), math.sin(theta)])
        mask = np.abs(Q[:, :2] @ nrm - rho_c) < a.thresh
        if mask.sum() < a.min_inliers:
            continue
        n, d, _ = fit_plane_svd(Q[mask])
        mask = np.abs(Q @ n + d) < a.thresh
        if mask.sum() < a.min_inliers:
            continue
        n, d, _ = fit_plane_svd(Q[mask])
        if abs(n[2]) > sin_max:
            continue
        n, d = normalize_toward_lidar(n, d)
        if -d < a.min_dist:      # 스치듯 보이는 근접면은 자세 기준으로 못 쓴다
            continue
        pts = Q[mask]
        rms = float(np.sqrt(np.mean((pts @ n + d) ** 2)))
        if rms > a.max_rms:
            continue
        walls.append({"n": n, "d": d, "pts": pts, "rms": rms})

    # 같은 벽이 여러 피크로 쪼개지는 일이 잦다(벽면 요철·평행한 가구). 법선과 거리가
    # 모두 가까우면 하나로 합친다 — 안 합치면 조각들이 슬롯을 다 먹고 정작 직교하는
    # 두 번째 벽이 밀려난다.
    walls.sort(key=lambda w: -len(w["pts"]))
    merged = []
    cos_dup = math.cos(math.radians(a.dup_theta))
    for w in walls:
        for m in merged:
            if abs(float(w["n"] @ m["n"])) < cos_dup or \
                    abs((-w["d"]) - (-m["d"])) > a.dup_rho:
                continue
            pts = np.vstack([m["pts"], w["pts"]])
            n, d, _ = fit_plane_svd(pts)
            n, d = normalize_toward_lidar(n, d)
            rms = float(np.sqrt(np.mean((pts @ n + d) ** 2)))
            # 합쳐서 피팅이 나빠지면 서로 다른 면이었다는 뜻 — 되돌린다.
            # (벽 앞에 평행한 가구가 있으면 거리·법선이 비슷해 조건만으로는 못 가른다.)
            if rms > a.max_rms or rms > 1.5 * max(m["rms"], w["rms"]) + 0.002:
                continue
            m.update(n=n, d=d, pts=pts, rms=rms)
            break
        else:
            merged.append(w)
    merged.sort(key=lambda w: -len(w["pts"]))
    return merged


def yaw_of(n):
    """수평 법선의 방위각(rad)."""
    return math.atan2(float(n[1]), float(n[0]))


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ══════════════════════════════════════════════════════════════
# 노드
# ══════════════════════════════════════════════════════════════

class WallPoseNode(Node):
    def __init__(self, args):
        super().__init__("lidar_wall_pose")
        self.a = args
        self.rng = np.random.default_rng(args.seed)

        self._buf = []               # (stamp, msg) 누적 창
        self._lock = threading.Lock()
        self._grav = None            # 중력 방향 EMA (라이다 프레임)

        # 추적 상태 — 직전 창에서 채택한 두 벽 (라이다 프레임)
        self._prev_front = None      # (n, d)
        self._prev_side = None
        # 기준 (0점) — 기준 시점의 거리·yaw, 그리고 방 축 정의
        self._ref = None
        self._want_rezero = True     # 첫 유효 창에서 기준을 잡는다

        self._path = Path()
        self._path.header.frame_id = ROOM_FRAME
        self._n_win = 0
        self._n_valid = 0
        self._diag = ""
        self._lost = 0

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=20)
        self.create_subscription(PointCloud2, args.cloud_topic, self._cb_cloud, qos)
        self.create_subscription(Imu, args.imu_topic, self._cb_imu, qos)

        self.pub_pose = self.create_publisher(PoseStamped, "/lidar_wall/pose", 10)
        self.pub_path = self.create_publisher(Path, "/lidar_wall/path", 10)
        self.pub_front = self.create_publisher(PointCloud2, "/lidar_wall/points_front", 5)
        self.pub_side = self.create_publisher(PointCloud2, "/lidar_wall/points_side", 5)
        self.pub_viz = self.create_publisher(MarkerArray, "/lidar_wall/viz", 5)
        self.tf_bc = TransformBroadcaster(self)

        self.create_service(Trigger, "/lidar_wall/set_reference", self._srv_rezero)
        self.create_timer(1.0 / args.rate, self._tick)

        self._csv = None
        if args.csv:
            self._csv_f = open(args.csv, "w", newline="")
            self._csv = csv.writer(self._csv_f)
            self._csv.writerow([
                "t", "valid", "n_pts", "dist_front_m", "dist_side_m", "yaw_front_deg",
                "x_m", "y_m", "yaw_deg", "n_inl_front", "n_inl_side",
                "rms_front_cm", "rms_side_cm", "wall_angle_deg",
                "roll_deg", "pitch_deg",
            ])

        self.get_logger().info(
            f"창 {args.window:.2f}s / {args.rate:.1f}Hz 발행, "
            f"Hough {args.theta_res}°/{args.rho_res*100:.0f}cm, "
            f"인라이어 임계 {args.thresh*100:.1f}cm, 최소 {args.min_inliers}점, "
            f"벽 거리 ≥{args.min_dist:.1f}m, 수직 허용 {args.max_tilt:.0f}°, "
            f"레벨링={'on' if args.level else 'off'}")

    # ── 콜백 ────────────────────────────────────────────────
    def _cb_cloud(self, msg):
        t = self.get_clock().now().nanoseconds * 1e-9
        with self._lock:
            self._buf.append((t, msg))
            cutoff = t - self.a.window
            while self._buf and self._buf[0][0] < cutoff:
                self._buf.pop(0)

    def _cb_imu(self, msg):
        # 정지 시 가속도계는 곧 중력 방향(위쪽 +). EMA 로 보행 중 진동을 눌러 쓴다.
        a = np.array([msg.linear_acceleration.x,
                      msg.linear_acceleration.y,
                      msg.linear_acceleration.z], dtype=np.float64)
        nrm = np.linalg.norm(a)
        if nrm < 5.0 or nrm > 15.0:      # 명백한 이상치(자유낙하·충격)는 버린다
            return
        a = a / nrm
        self._grav = a if self._grav is None else (0.98 * self._grav + 0.02 * a)

    def _srv_rezero(self, req, resp):
        self._want_rezero = True
        resp.success = True
        resp.message = "다음 유효 창에서 기준을 다시 잡는다"
        return resp

    # ── 레벨링 ──────────────────────────────────────────────
    def _level_rotation(self):
        """중력을 +z 로 보내는 회전 행렬. IMU 가 없거나 --no-level 이면 단위행렬."""
        if not self.a.level or self._grav is None:
            return np.eye(3), 0.0, 0.0
        up = self._grav / np.linalg.norm(self._grav)
        z = np.array([0.0, 0.0, 1.0])
        v = np.cross(up, z)
        s = np.linalg.norm(v)
        c = float(up @ z)
        if s < 1e-9:
            R = np.eye(3) if c > 0 else -np.eye(3)
        else:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
        roll = math.degrees(math.atan2(up[1], up[2]))
        pitch = math.degrees(-math.asin(max(-1.0, min(1.0, up[0]))))
        return R, roll, pitch

    # ── 주기 처리 ───────────────────────────────────────────
    def _tick(self):
        with self._lock:
            buf = list(self._buf)
        if not buf:
            return
        self._n_win += 1

        pts = []
        for _, msg in buf:
            rec = pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True)
            pts.append(np.stack([rec["x"], rec["y"], rec["z"]], axis=-1))
        P = np.asarray(np.vstack(pts), dtype=np.float64)

        R_lv, roll, pitch = self._level_rotation()
        if self.a.level:
            P = P @ R_lv.T

        r = np.linalg.norm(P, axis=1)
        P = P[(r > self.a.rmin) & (r < self.a.rmax)]
        if len(P) < self.a.min_inliers * 2:
            self._log_row(None, len(P), roll, pitch)
            return

        walls = detect_walls_hough(P, self.a, self.rng)
        front, side = self._pick_walls(walls)
        if front is None or side is None:
            self._lost += 1
            if self._lost >= self.a.reacquire_after:
                # 오래 놓쳤으면 옛 정체를 버리고 새로 잡는다 (안 그러면 영영 못 붙는다)
                self._prev_front = self._prev_side = None
            self._log_row(None, len(P), roll, pitch)
            self._publish_viz(walls, front, side, None)
            return

        self._lost = 0
        self._prev_front = (front["n"], front["d"])
        self._prev_side = (side["n"], side["d"])

        dist_f = -front["d"]
        dist_s = -side["d"]
        yaw_f = yaw_of(front["n"])
        wall_angle = math.degrees(math.acos(
            min(1.0, abs(float(front["n"] @ side["n"])))))
        wall_angle = 90.0 - wall_angle      # 직교면 0

        if self._want_rezero or self._ref is None:
            # 방 축: X_room = 기준 시점의 front 법선, Y_room = z × X_room
            xr = np.array([front["n"][0], front["n"][1], 0.0])
            xr /= (np.linalg.norm(xr) + 1e-12)
            yr = np.array([-xr[1], xr[0], 0.0])          # z × X
            s_sign = 1.0 if float(side["n"][:2] @ yr[:2]) >= 0 else -1.0
            self._ref = {"dist_f": dist_f, "dist_s": dist_s,
                         "yaw_f": yaw_f, "s_sign": s_sign}
            self._want_rezero = False
            self._path.poses.clear()
            self.get_logger().info(
                f"기준 확정 — 앞벽 {dist_f:.3f}m, 옆벽 {dist_s:.3f}m, "
                f"두 벽 직교 오차 {wall_angle:+.2f}°")

        ref = self._ref
        # 라이다가 v 만큼 움직이면 평면까지 거리는 -n·v 만큼 변한다 → 부호는 아래와 같다.
        x = -(dist_f - ref["dist_f"])
        y = -ref["s_sign"] * (dist_s - ref["dist_s"])
        # 로봇이 +ψ 로 돌면 라이다 프레임에서 벽 법선은 -ψ 로 돈다
        yaw = -wrap_pi(yaw_f - ref["yaw_f"])

        self._n_valid += 1
        self._publish(x, y, yaw, front, side)
        self._publish_viz(walls, front, side, (x, y, yaw))
        self._log_row({
            "dist_f": dist_f, "dist_s": dist_s, "yaw_f": math.degrees(yaw_f),
            "x": x, "y": y, "yaw": math.degrees(yaw),
            "nf": len(front["pts"]), "ns": len(side["pts"]),
            "rf": front["rms"] * 100, "rs": side["rms"] * 100,
            "wa": wall_angle,
        }, len(P), roll, pitch)

    def _pick_walls(self, walls):
        """front / side 를 고른다. 직교 게이트를 통과하지 못하면 (None, None).

        직전 창에서 쓰던 벽과 법선이 가까운 것을 우선 잇는다(추적). 추적이 끊기면
        새로 고른다 — front 는 라이다 +x(전방)에 가장 가까운 벽, side 는 그것과 가장
        직교하면서 점이 많은 벽.

        게이트가 필요한 이유 — 실내에는 벽이 아닌 수직면(가구·칸막이·문틀)이 많고,
        스치듯 보이는 면은 평면 피팅이 잘 되면서도 자세 기준으로는 못 쓴다.
        추적 경로가 이 검사를 우회하면 한 번 잘못 잡은 면을 계속 따라간다.
        """
        cos_ortho = math.cos(math.radians(90.0 - self.a.ortho_tol))

        # 벽 후보 자격: 너무 가까운 면(=스치듯 보이는 면)과 잔차 큰 면을 뺀다
        viable = [w for w in walls
                  if -w["d"] >= self.a.min_dist and w["rms"] <= self.a.max_rms]
        self._diag = (f"평면 {len(walls)}개 "
                      + " ".join(f"[{-w['d']:.2f}m,{len(w['pts'])}pt,"
                                 f"{w['rms']*100:.1f}cm]" for w in walls)
                      + f" → 자격통과 {len(viable)}개")
        if len(viable) < 2:
            self._diag += " (2면 미만)"
            return None, None

        cos_match = math.cos(math.radians(self.a.match_deg))

        def best_match(prev):
            """직전 벽과 법선이 가깝고 **거리도 튀지 않은** 후보를 잇는다.

            법선만 보면 평행한 두 면(벽과 그 앞 가구, 마주보는 벽)을 구분하지 못해
            정체가 넘어간다 — 실측에서 앞벽이 1.5m↔3.55m 로 오가며 x 가 2m,
            yaw 가 180° 튀었다. 로봇은 한 창(0.2s) 안에 그만큼 못 움직인다.
            """
            if prev is None:
                return None
            pn, pd = prev
            cand = [w for w in viable
                    if abs(float(w["n"] @ pn)) >= cos_match
                    and abs((-w["d"]) - (-pd)) <= self.a.max_jump]
            if not cand:
                return None
            # 법선이 아니라 **거리**로 고른다 — 평행한 두 면은 법선이 똑같이 1.0 이라
            # 법선으로 고르면 매 창 동전던지기가 되고, 11cm 떨어진 면 사이를 오간다.
            return min(cand, key=lambda w: abs((-w["d"]) - (-pd)))

        front = best_match(self._prev_front)
        side = best_match(self._prev_side)
        if front is not None and side is not None and front is not side \
                and abs(float(side["n"] @ front["n"])) < cos_ortho:
            return front, side       # 추적 성공 — 직교까지 통과

        # 추적이 끊겼으면 직교하는 쌍 전체를 보고 가장 잘 받쳐진 쌍을 고른다.
        # (front 를 먼저 정하고 짝을 찾는 탐욕법은 front 를 잘못 집으면 통째로 실패한다.)
        best = None
        for i in range(len(viable)):
            for j in range(i + 1, len(viable)):
                wa, wb = viable[i], viable[j]
                if abs(float(wa["n"] @ wb["n"])) >= cos_ortho:
                    continue
                score = min(len(wa["pts"]), len(wb["pts"]))
                if best is None or score > best[0]:
                    best = (score, wa, wb)
        if best is None:
            self._diag += " (직교하는 쌍 없음)"
            return None, None

        _, wa, wb = best
        # front = 전방(+x)에 가까운 쪽. 이전 front 가 있으면 그쪽 연속성을 우선한다.
        if self._prev_front is not None:
            pn = self._prev_front[0]
            front = wa if abs(float(wa["n"] @ pn)) >= abs(float(wb["n"] @ pn)) else wb
        elif self.a.front_az is not None:
            # 현장에서 "로봇이 향해 걷는 벽" 을 방위각으로 지정할 수 있다. 지정이 없으면
            # +x 를 전방으로 본다 — 어느 면이 front 가 되는지가 실행마다 바뀌면 곤란하다.
            h = math.radians(self.a.front_az)
            hv = np.array([math.cos(h), math.sin(h), 0.0])
            front = wa if float(wa["n"] @ hv) >= float(wb["n"] @ hv) else wb
        else:
            front = wa if float(wa["n"][0]) >= float(wb["n"][0]) else wb
        side = wb if front is wa else wa

        # 새로 고른 쌍이 직전 벽에서 순간이동했으면 정체가 넘어간 것이다. 다만 오래
        # 놓친 뒤라면 실제로 로봇이 움직였을 수 있으므로 재획득을 허용한다.
        for label, w, prev in (("앞벽", front, self._prev_front),
                               ("옆벽", side, self._prev_side)):
            if prev is not None and abs((-w["d"]) - (-prev[1])) > self.a.max_jump:
                self._diag += f" ({label} 거리 급변)"
                return None, None
        return front, side

    # ── 발행 ────────────────────────────────────────────────
    def _publish(self, x, y, yaw, front, side):
        now = self.get_clock().now().to_msg()
        qz, qw = math.sin(yaw / 2), math.cos(yaw / 2)

        tf = TransformStamped()
        tf.header.stamp = now
        tf.header.frame_id = ROOM_FRAME
        tf.child_frame_id = self.a.lidar_frame
        tf.transform.translation.x = float(x)
        tf.transform.translation.y = float(y)
        tf.transform.rotation.z = float(qz)
        tf.transform.rotation.w = float(qw)
        self.tf_bc.sendTransform(tf)

        ps = PoseStamped()
        ps.header.stamp = now
        ps.header.frame_id = ROOM_FRAME
        ps.pose.position.x = float(x)
        ps.pose.position.y = float(y)
        ps.pose.orientation.z = float(qz)
        ps.pose.orientation.w = float(qw)
        self.pub_pose.publish(ps)

        self._path.header.stamp = now
        self._path.poses.append(ps)
        if len(self._path.poses) > 2000:
            self._path.poses.pop(0)
        self.pub_path.publish(self._path)

        self._publish_cloud(self.pub_front, front["pts"], now)
        self._publish_cloud(self.pub_side, side["pts"], now)

    def _publish_cloud(self, pub, pts, stamp):
        if pts is None or len(pts) == 0:
            return
        hdr = Header(stamp=stamp, frame_id=self.a.lidar_frame)
        fields = [PointField(name=k, offset=4 * i,
                             datatype=PointField.FLOAT32, count=1)
                  for i, k in enumerate(("x", "y", "z"))]
        pub.publish(pc2.create_cloud(hdr, fields, pts.astype(np.float32)))

    def _publish_viz(self, walls, front, side, pose):
        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        # 검출된 모든 벽의 법선 화살표 (라이다 프레임)
        for i, w in enumerate(walls):
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = self.a.lidar_frame
            m.ns = "wall_normal"
            m.id = i
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.scale.x, m.scale.y, m.scale.z = 0.04, 0.08, 0.10
            foot = (-w["d"]) * w["n"]           # 라이다에서 평면에 내린 발
            m.points = [Point(x=float(foot[0]), y=float(foot[1]), z=float(foot[2])),
                        Point(x=float(foot[0] - 0.6 * w["n"][0]),
                              y=float(foot[1] - 0.6 * w["n"][1]),
                              z=float(foot[2] - 0.6 * w["n"][2]))]
            if w is front:
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.3, 0.2, 1.0
            elif w is side:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.2, 0.6, 1.0, 1.0
            else:
                m.color.r, m.color.g, m.color.b, m.color.a = 0.6, 0.6, 0.6, 0.5
            arr.markers.append(m)

        # 로봇 몸체 — 방 프레임에서 라이다 자세를 따라간다
        if pose is not None:
            x, y, yaw = pose
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = self.a.lidar_frame
            m.ns = "robot"
            m.id = 0
            m.type = Marker.CUBE
            m.action = Marker.ADD
            m.scale.x, m.scale.y, m.scale.z = 0.60, 0.30, 0.20
            m.pose.position.z = -0.10
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.85, 0.0, 0.55
            arr.markers.append(m)

            txt = Marker()
            txt.header.stamp = now
            txt.header.frame_id = self.a.lidar_frame
            txt.ns = "readout"
            txt.id = 0
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.z = 0.45
            txt.pose.orientation.w = 1.0
            txt.scale.z = 0.14
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            txt.text = f"x {x*100:+.1f}cm  y {y*100:+.1f}cm  yaw {math.degrees(yaw):+.2f}°"
            arr.markers.append(txt)

        self.pub_viz.publish(arr)

    # ── 로깅 ────────────────────────────────────────────────
    def _log_row(self, v, n_pts, roll, pitch):
        t = self.get_clock().now().nanoseconds * 1e-9
        if self._csv:
            if v is None:
                self._csv.writerow([f"{t:.4f}", 0, n_pts] + [""] * 11
                                   + [f"{roll:.2f}", f"{pitch:.2f}"])
            else:
                self._csv.writerow([
                    f"{t:.4f}", 1, n_pts,
                    f"{v['dist_f']:.5f}", f"{v['dist_s']:.5f}", f"{v['yaw_f']:.4f}",
                    f"{v['x']:.5f}", f"{v['y']:.5f}", f"{v['yaw']:.4f}",
                    v["nf"], v["ns"], f"{v['rf']:.3f}", f"{v['rs']:.3f}",
                    f"{v['wa']:.3f}", f"{roll:.2f}", f"{pitch:.2f}",
                ])
            self._csv_f.flush()

        if self._n_win % max(1, int(self.a.rate)) == 0:
            rate = 100.0 * self._n_valid / max(1, self._n_win)
            if v is None:
                self.get_logger().warn(
                    f"[무효] pts={n_pts}  {self._diag}  유효율 {rate:.0f}%")
            else:
                self.get_logger().info(
                    f"x {v['x']*100:+7.2f}cm  y {v['y']*100:+7.2f}cm  "
                    f"yaw {v['yaw']:+6.2f}°  | 앞 {v['dist_f']:.3f}m({v['nf']}, "
                    f"{v['rf']:.2f}cm)  옆 {v['dist_s']:.3f}m({v['ns']}, {v['rs']:.2f}cm)  "
                    f"직교오차 {v['wa']:+.2f}°  유효율 {rate:.0f}%")

    def close(self):
        if self._csv:
            self._csv_f.close()
        rate = 100.0 * self._n_valid / max(1, self._n_win)
        # 종료 시점엔 rclpy context 가 이미 무효일 수 있어 로거 대신 print 를 쓴다
        print(f"[lidar_wall_pose] 창 {self._n_win}개 중 유효 {self._n_valid}개 ({rate:.1f}%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cloud-topic", default="/unilidar/cloud")
    ap.add_argument("--imu-topic", default="/unilidar/imu")
    ap.add_argument("--lidar-frame", default="unilidar_lidar")
    ap.add_argument("--window", type=float, default=0.5, help="누적 창 길이(초)")
    ap.add_argument("--rate", type=float, default=5.0, help="추정 발행 주기(Hz)")
    ap.add_argument("--thresh", type=float, default=0.03, help="평면 인라이어 임계(m)")
    ap.add_argument("--min-inliers", type=int, default=200, help="평면 최소 인라이어 수")
    ap.add_argument("--max-planes", type=int, default=12, help="한 창에서 뽑을 최대 평면 수")
    ap.add_argument("--theta-res", type=float, default=0.5, help="Hough 각도 분해능(도)")
    ap.add_argument("--rho-res", type=float, default=0.02, help="Hough 거리 분해능(m)")
    ap.add_argument("--nms-theta", type=float, default=6.0,
                    help="피크 억제 각도 반경(도) — 같은 벽이 여러 번 잡히지 않게")
    ap.add_argument("--nms-rho", type=float, default=0.15, help="피크 억제 거리 반경(m)")
    ap.add_argument("--dup-theta", type=float, default=3.0,
                    help="같은 벽으로 합칠 법선 각도차 상한(도)")
    ap.add_argument("--dup-rho", type=float, default=0.08,
                    help="같은 벽으로 합칠 거리차 상한(m)")
    ap.add_argument("--hough-pts", type=int, default=8000,
                    help="누적에 쓸 최대 점 수(부분표본). 재피팅은 전체 점으로 한다")
    ap.add_argument("--max-jump", type=float, default=0.30,
                    help="한 창 사이에 벽까지 거리가 이만큼 넘게 변하면 정체가 넘어간 것으로 본다(m)")
    ap.add_argument("--reacquire-after", type=int, default=10,
                    help="이 횟수만큼 연속 무효면 벽 정체를 버리고 새로 잡는다")
    ap.add_argument("--front-az", type=float, default=None,
                    help="전방 벽의 대략적 방위각(도, 라이다 프레임). 지정하면 어느 면이 "
                         "front 가 되는지가 실행마다 바뀌지 않는다")
    ap.add_argument("--max-elev", type=float, default=55.0,
                    help="이 고도각 위 점은 천장으로 보고 검출에서 뺀다(도)")
    ap.add_argument("--max-tilt", type=float, default=12.0,
                    help="'수직 벽' 으로 볼 법선 기울기 상한(도)")
    ap.add_argument("--ortho-tol", type=float, default=20.0,
                    help="front 와 side 가 직교로 인정되는 허용 오차(도)")
    ap.add_argument("--min-dist", type=float, default=0.8,
                    help="벽으로 인정할 최소 거리(m). 스치듯 보이는 근접면을 뺀다")
    ap.add_argument("--max-rms", type=float, default=0.03,
                    help="벽으로 인정할 평면 잔차 RMS 상한(m)")
    ap.add_argument("--match-deg", type=float, default=25.0,
                    help="직전 창의 벽과 같은 벽으로 잇는 법선 각도 허용치(도)")
    ap.add_argument("--rmin", type=float, default=0.3)
    ap.add_argument("--rmax", type=float, default=10.0)
    ap.add_argument("--no-level", dest="level", action="store_false",
                    help="IMU 중력 레벨링 끄기")
    ap.add_argument("--seed", type=int, default=20260730)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rclpy.init()
    node = WallPoseNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
