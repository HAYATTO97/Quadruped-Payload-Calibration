#!/usr/bin/env python3
"""라이다 방 좌표 실시간 노드 — `lidar_sector_fit` 의 피팅 코어를 그대로 쓴다.

시작할 때 벽을 고르고(방향 고정 + pick 규칙), 그 뒤로는 **추적만** 한다.
매 창 재선택은 07-30 실측에서 잡힌 정체 전환 결함(평행한 두 면 사이를 오가며
x sd 17.9cm)의 뿌리라서 구조적으로 금지한다.

출력의 x/y는 기존 소비자 호환을 위해 각 벽까지의 수직거리를 유지한다. 직진성
`d_lat`은 두 거리를 직교축처럼 간주하지 않고, 기준 시점 두 벽의 실제 법선으로
이동 벡터를 푼 뒤 첫 벽 기준의 직교 Y축에 투영한다. 따라서 벽 사이가 정확히
90°가 아니어도 전진 성분이 횡변위에 섞이지 않는다.

이 노드가 지키는 요구사항 (2026-07-31 확정, 전부 실측·검토가 시켰다):
  0. d_lat = 기준 벽 법선 2×2 역산 → 고정 직교 방 Y축 변위. 조건수 초과는 valid=0.
  1. 레벨링(IMU 중력 EMA)을 고도각·거리 필터보다 먼저.
     (로봇암 제외만은 레벨링 전 — 암은 센서에 붙어 있어 센서 프레임에서 고정이다.)
  2. yaw 합산은 combine_yaw(중앙값). 벽별 yaw_dev/used 를 CSV 에 남긴다.
  3. 로봇암 가림 구간(--exclude auto)을 시작 시 검출·제외.
  4. 벽 선택은 기준 시점 1회(--pick dense|far), 이후 거리 연속성 추적 + 재획득.
     L2 quaternion 은 중력과 안 맞아(실측 28° vs 2.2°) 가속도 EMA 로 레벨링한다.

기록 정책 (2026-08-03 확정) — 켜면 **항상** CSV 를 쓴다. 07-31 에 "안 켠 실수" 로
채택 기준 판정 데이터를 통째로 잃었다(그날 20:00 이후 CSV 가 한 개도 없는데 노드는
23:10 까지 돌았고, 22:40 의 유효율 100%·y sd 0.230cm 는 worklog 숫자로만 남았다).
대신 파일 **이름이 내용을 말하게** 한다: `--tag` 를 주면 그 이름으로, 안 주면 `_idle`
로 열렸다가 실제 trial 이 붙는 순간 `_idle` 이 빠진다. 같은 이름의 `.json` 사이드카에
기동 인자·가림 진단·기준 벽을 남긴다 — CSV 의 x/y/yaw 는 기준을 모르면 해석이 안 된다.
trial 번호로 다른 로그와 조인하지 말 것 (세션 재시작 시 리셋된다). 사후 조인은
`tools/join_marker_lidar.py` 가 marker_frames 의 `episode_id`(=trial_uid) 를 권위로 삼아 한다.

Foxglove: Display frame 을 `room` 으로 두면 벽이 고정되고 로봇이 움직인다.
  /lidar_room/pose     PoseStamped (room 프레임 좌표 + yaw)
  /lidar_room/walls    MarkerArray (기준 벽 슬래브 + 로봇 화살표 + 수치 텍스트)
  /lidar_room/state    Float64MultiArray v3 [t,valid,x,y,yaw,d_lat,epoch,
                       wall triples...,yaw_delta] — 안전제어/로깅 연동용
  TF room → unilidar_lidar

사용 (드라이버가 도메인 123 에 떠 있어야 한다 — scripts/lidar_up.sh):
    python3 tools/lidar_room_node.py --fit 340,225 --exclude auto
    ros2 service call /lidar_room/set_reference std_srvs/srv/Trigger   # 기준 재설정
"""
import argparse
import collections
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import PointCloud2, Imu
from sensor_msgs_py import point_cloud2 as pc2
from geometry_msgs.msg import PoseStamped, TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import String, Float64MultiArray
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lidar_sector_fit import (   # noqa: E402
    apply_rot, blocked_ranges, combine_yaw, fit_sector, in_ranges,
    label_of, level_rot, prep, rp_from_gravity, solve_room_shift)

UP = np.array([0.0, 0.0, 1.0])


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def reference_wall_record(wall):
    """사후에 기준 법선 역산을 그대로 재현할 수 있는 sidecar 레코드."""
    fit = wall["f"]
    return {
        "az0": float(wall["az0"]), "ang0": float(wall["ang0"]),
        "d0": float(wall["d0"]), "label": wall["label"],
        "normal_xyz": [float(v) for v in np.asarray(fit["n"], dtype=float)],
        "rms": float(fit["rms"]), "npts": int(fit["npts"]),
    }


class LidarRoomNode(Node):
    def __init__(self, a):
        super().__init__("lidar_room")
        self.a = a
        self._lock = threading.Lock()
        self._buf = []                 # (t, msg) — 시간창 슬라이딩
        self._grav = None              # 중력 EMA (센서 프레임, 정규화)
        self._exclude = []             # 로봇암 가림 구간 (센서 프레임 방위각)
        self._occ_buf = []             # 가림 진단용 원본 누적 (판정까지만)
        self._occ_done = a.exclude != "auto"
        self._ref = None               # 기준: [{az0, ang0, d0, label}...] + 프레임
        self._want_ref = a.auto_ref    # True 면 다음 유효 창에서 기준을 잡는다
        self._ref_epoch = 0            # 기준을 다시 잡을 때마다 +1. CSV 열로 나간다 —
                                       # 기준이 바뀌면 x/y/d_lat 의 원점이 바뀌므로,
                                       # 이 값이 없으면 사후 분석이 다른 원점의 값을
                                       # 한 계열로 이어 붙인다 (조용히 틀린다)
        self._stale_ticks = 0          # 클라우드 동결 tick 수 (0 이면 정상)
        self._track = None             # 벽별 {dist, miss, reacq}
        self._yaw = 0.0                # 직전 Δyaw (도)
        self._fsm_state = ""           # /payload_rl/marker_state 에서
        self._fsm_label = ""
        self._hist = collections.deque()   # 표시용 스무딩 (t, x, y, yaw, d_lat)
        self._last_valid = None            # (t, x, y) — 무효 상태 표시용
        self._t0 = time.time()

        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST, depth=30)
        self.create_subscription(PointCloud2, a.topic, self._cb_cloud, qos)
        self.create_subscription(Imu, a.imu_topic, self._cb_imu, qos)
        self.create_subscription(String, "/payload_rl/marker_state",
                                 self._cb_fsm, 10)

        self.pub_pose = self.create_publisher(PoseStamped, "/lidar_room/pose", 10)
        self.pub_pose_smooth = self.create_publisher(
            PoseStamped, "/lidar_room/pose_smooth", 10)
        self.pub_viz = self.create_publisher(MarkerArray, "/lidar_room/walls", 5)
        self.pub_state = self.create_publisher(Float64MultiArray,
                                               "/lidar_room/state", 10)
        self.tf_bc = TransformBroadcaster(self)
        self.create_service(Trigger, "/lidar_room/set_reference", self._srv_ref)

        # ── 기록 파일 ──
        # 노드는 켜면 항상 쓴다 (07-31 에 "안 켠 실수" 로 채택 기준 판정 데이터를
        # 통째로 잃었다). 대신 **이름이 내용을 말하게** 한다:
        #   --tag 를 주면      lidar_room_<ts>_<tag>.csv   (운영자가 실험이라고 선언)
        #   안 주면 일단       lidar_room_<ts>_idle.csv
        #                      → 실제 trial 행이 처음 나오면 _idle 을 떼고 이름을 바꾼다
        # 열린 파일을 rename 해도 fd 는 inode 를 따라가므로 기록이 안 끊긴다. 그리고
        # 이 방향이 강제 종료에 강하다 — trial 을 한 번도 못 본 파일만 _idle 로 남는다.
        os.makedirs(a.log_dir, exist_ok=True)
        self._ts = time.strftime("%Y%m%d_%H%M%S")
        self._suffix = f"_{a.tag}" if a.tag else "_idle"
        self._idle = not a.tag
        self._csv_path = self._path_for(self._suffix, ".csv")
        self._meta_path = self._path_for(self._suffix, ".json")
        ncols = [f"{c}{i}" for i in range(len(a.azs))
                 for c in ("dist", "ang", "rms", "npts", "dev", "used", "miss")]
        self._csv = open(self._csv_path, "w", buffering=1)
        self._csv.write("t_ros,t_cloud,n_pts,roll,pitch,valid,x,y,yaw,d_lat,"
                        "dx_diag,dy_diag,cond_diag,fsm_state,fsm_label,ref_epoch,"
                        "yaw_delta,"
                        + ",".join(ncols) + "\n")

        # 사이드카 — CSV 만 봐서는 "어떤 설정으로, 어디를 기준으로 잰 파일인지" 를
        # 알 수 없다. 07-31 의 84° 회전 사건에서 보듯 해석이 통째로 기준에 걸린다.
        self._meta = {
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "t_start": time.time(),
            "csv": os.path.basename(self._csv_path),
            "tag": a.tag,
            "args": {k: v for k, v in sorted(vars(a).items())},
            "occlusion": None,
            "reference": None,
            "coordinate_contract": {
                "x_y": "signed wall-normal distances (legacy compatibility)",
                "d_lat": "reference-normal inversion projected onto orthogonal room Y",
                "shift_condition_max": float(a.max_shift_cond),
            },
        }
        self._write_meta()

        self.create_timer(1.0 / a.rate, self._tick)
        self.get_logger().info(
            f"섹터 {a.azs} 반폭 {a.hw}° pick={a.pick} → CSV {self._csv_path}")

    # ── 기록 파일 이름 관리 ─────────────────────────────────
    def _path_for(self, suffix, ext):
        return os.path.join(self.a.log_dir, f"lidar_room_{self._ts}{suffix}{ext}")

    def _write_meta(self):
        """사이드카 JSON 을 통째로 다시 쓴다 (작아서 부분 갱신할 이유가 없다)."""
        try:
            with open(self._meta_path, "w") as f:
                json.dump(self._meta, f, ensure_ascii=False, indent=2,
                          default=lambda o: getattr(o, "tolist", lambda: str(o))())
        except Exception as e:                     # 기록 실패로 노드를 죽이지 않는다
            self.get_logger().warn(f"사이드카 기록 실패: {e}")

    def _is_trial(self):
        """실제 trial 이 돌고 있는가 — 파일 이름을 바꿀지 판단하는 유일한 근거.

        `fsm_label` 은 `"trial 7/54"`(정지 세션) 또는 `"ep 12"`(walking) 이고,
        세션이 안 붙었으면 `"trial 0/0"`, calibrator 가 아예 안 떠 있으면 빈칸이다.
        **몇 번째 trial 인지는 알 필요가 없다** — 그래서 세션 재시작 때 리셋되는
        카운터라도 이 판정에는 문제가 없다 (정체성은 사후 조인이 담당한다:
        tools/join_marker_lidar.py).
        """
        lb = self._fsm_label
        return bool(lb) and not lb.startswith("trial 0/")

    def _maybe_promote(self):
        """유휴로 열린 파일에 실제 trial 이 붙으면 `_idle` 을 떼어낸다 (1회)."""
        if not self._idle or not self._is_trial():
            return
        self._idle = False
        old_csv, old_meta = self._csv_path, self._meta_path
        new_csv, new_meta = self._path_for("", ".csv"), self._path_for("", ".json")
        try:
            os.rename(old_csv, new_csv)            # 열린 채로 바꿔도 fd 는 따라간다
            self._csv_path = new_csv
            self._meta["csv"] = os.path.basename(new_csv)
            if os.path.exists(old_meta):
                os.rename(old_meta, new_meta)
            self._meta_path = new_meta
            self._meta["promoted_at"] = time.time()
            self._meta["promoted_by"] = self._fsm_label
            self._write_meta()
            self.get_logger().info(
                f"실험 시작 감지({self._fsm_label}) — 기록 파일 이름 변경: "
                f"{os.path.basename(new_csv)}")
        except OSError as e:
            self.get_logger().warn(f"이름 변경 실패(기록은 계속): {e}")

    # ── 콜백 ────────────────────────────────────────────────
    def _cb_cloud(self, msg):
        t = self.get_clock().now().nanoseconds * 1e-9
        with self._lock:
            self._buf.append((t, msg))
            cutoff = t - self.a.window
            while self._buf and self._buf[0][0] < cutoff:
                self._buf.pop(0)

    def _cb_imu(self, msg):
        # 정지 시 가속도 = 중력. EMA 로 보행 진동을 누른다. L2 의 quaternion 은
        # 기준이 임의라(실측: roll 28° 주장 vs 실제 2.2°) 쓰지 않는다.
        g = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y,
                      msg.linear_acceleration.z])
        n = np.linalg.norm(g)
        if n < 5.0 or n > 15.0:            # 자유낙하·충격은 버린다
            return
        g = g / n
        self._grav = g if self._grav is None else (
            (1 - self.a.grav_alpha) * self._grav + self.a.grav_alpha * g)

    def _cb_fsm(self, msg):
        try:
            d = json.loads(msg.data)
            state = str(d.get("ui_state", ""))
            label = str(d.get("ui_label", ""))
        except Exception:
            return
        prev_state, prev_label = self._fsm_state, self._fsm_label
        self._fsm_state, self._fsm_label = state, label

        # ── trial 마다 기준을 다시 잡는다 (--ref-each-trial) ──
        # 왜 필요한가 — trial 사이에 사람이 로봇을 들어 원위치로 되돌린다. 그 회전은
        # 연속 추적으로 따라갈 수 있는 변화가 아니라 **불연속**이라, reacq_tol(20°) 을
        # 넘는 순간 벽을 잃고 다시는 못 잡는다 (08-11 실측: 정지 100% → trial 시작 후
        # 20~26%, 끝내 영구 상실). reacq_tol 을 키우는 건 답이 아니다 — 엉뚱한 벽에
        # 잠겨 **조용히 틀린 값**을 valid=1 로 내보낸다.
        #
        # 반면 trial *안*에서는 회전이 연속이라 추적이 따라간다 (08-11 실측: 전진 중
        # yaw 폭 15~24°, 그래도 프레임 39~43개가 유효했다).
        #
        # SS_STANDSTILL 을 고른 이유: 로봇이 출발 포즈에 정지해 있는 유일한 구간이고
        # (실측 yaw 폭 0.39~1.99°), **마커가 기준선을 잡는 시점과 같다**
        # (stationary_fsm 의 start_collecting("init")). 두 계측계의 원점이 같은
        # 순간·같은 포즈가 되므로 d_lat 이 직접 비교 가능해진다.
        if (self.a.ref_each_trial and state == "SS_STANDSTILL"
                and (prev_state != "SS_STANDSTILL" or label != prev_label)):
            self._want_ref = True
            self.get_logger().info(
                f"[trial 기준] {label} 정지 구간 — 벽 기준을 다시 잡는다 "
                f"(epoch {self._ref_epoch + 1})")

    def _srv_ref(self, req, resp):
        self._want_ref = True
        resp.success = True
        resp.message = "다음 유효 창에서 기준을 다시 잡는다"
        return resp

    # ── 주기 처리 ───────────────────────────────────────────
    def _parse_window(self):
        with self._lock:
            buf = list(self._buf)
        if not buf:
            return None, 0.0, 0.0
        pts = []
        for _, m in buf:
            rec = pc2.read_points(m, field_names=("x", "y", "z"), skip_nans=True)
            pts.append(np.stack([rec["x"], rec["y"], rec["z"]], axis=-1))
        t_cloud = buf[-1][1].header.stamp.sec + buf[-1][1].header.stamp.nanosec * 1e-9
        # 마지막 클라우드의 **도착 시각** — 센서 시계가 아니라 호스트 시계다.
        # 동결 판정은 헤더 stamp 가 아니라 이 값으로 한다 (드라이버가 같은
        # 메시지를 다시 흘려도 도착 시각은 갱신되지만, 아예 멈추면 이 값이 늙는다).
        t_recv = buf[-1][0]
        return np.asarray(np.vstack(pts), dtype=np.float64), t_cloud, t_recv

    def _publish_stale(self, t_ros, t_cloud, age, n_pts):
        """클라우드가 늙었다 — 조용히 옛 값을 내보내지 말고 valid=0 으로 알린다.

        2026-08-14 14:07 실기: 드라이버가 발행을 멈췄는데 `_buf` 는 비워지지
        않아 같은 점군을 계속 재피팅했다. state 는 5Hz 로 정상 발행되고
        `valid=1`, 거리 4.33m 가 고정 출력돼 하류의 신선도 검사(수신 시각 기준)
        를 전부 통과했다. 그 결과 로봇은 정지 문턱에 닿지 못하고 타임아웃까지
        벽으로 전진했다. **데이터가 없는 것보다 옛 데이터가 새 값인 척하는 것이
        더 위험하다.**
        """
        self._stale_ticks += 1
        if self._stale_ticks % 5 == 1:
            self.get_logger().error(
                f"클라우드 동결 {age:.1f}s — {self.a.topic} 가 멎었다. "
                f"valid=0 으로 발행한다 (드라이버 재시작 필요)")
        if self._ref is None or self._grav is None:
            return
        nan = float("nan")
        roll, pitch = rp_from_gravity(self._grav)
        fits = [None] * len(self._ref["walls"])
        self._publish(t_ros, nan, nan, nan, nan, 0, fits)
        self._log(t_ros, t_cloud, n_pts, roll, pitch, 0, nan, nan, nan,
                  None, fits, {}, [])

    def _tick(self):
        P, t_cloud, t_recv = self._parse_window()
        t_ros = self.get_clock().now().nanoseconds * 1e-9
        if P is None or len(P) < 500 or self._grav is None:
            return
        age = t_ros - t_recv
        if age > self.a.max_cloud_age:
            self._publish_stale(t_ros, t_cloud, age, len(P))
            return
        if self._stale_ticks:
            self.get_logger().info(
                f"클라우드 복귀 — 동결 {self._stale_ticks} tick 뒤 재개")
            self._stale_ticks = 0

        # 로봇암 제외는 센서 프레임에서 (암은 센서에 붙어 함께 움직인다).
        # L2 는 스캔 패턴이 비반복이라 짧은 창은 방위각 커버가 성기다 — 가림 판정은
        # 점을 충분히 모은 뒤 한 번만 한다 (0.5s 창으로 판정했다가 멀쩡한 방향까지
        # 가림으로 오판해 기준 설정이 영영 안 되는 실기 결함이 있었다).
        if self.a.exclude == "auto" and not self._occ_done:
            self._occ_buf.append(P)
            n_occ = sum(len(p) for p in self._occ_buf)
            if n_occ < self.a.occ_min_pts:
                return                       # 아직 판정 불가 — 기준도 잡지 않는다
            self._exclude = blocked_ranges(np.vstack(self._occ_buf), self.a.rnear)
            self._occ_buf = []
            self._occ_done = True
            self.get_logger().info(
                f"가림 진단({n_occ:,}점): " + (", ".join(
                    f"{lo:g}~{hi:g}°" for lo, hi in self._exclude) or "없음"))
            self._meta["occlusion"] = {
                "n_pts": int(n_occ), "rnear": self.a.rnear,
                "ranges": [[float(lo), float(hi)] for lo, hi in self._exclude]}
            self._write_meta()
        if self._exclude:
            az = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
            P = P[~in_ranges(az, self._exclude)]

        # 레벨링을 필터보다 먼저 (요구사항 1)
        g = self._grav
        roll, pitch = rp_from_gravity(g)
        Q = prep(apply_rot(P, level_rot(g)), self.a.max_elev)
        if len(Q) < 500:
            return

        if self._ref is None or self._want_ref:
            if self._set_reference(Q):
                self._want_ref = False
            return

        self._measure(Q, t_ros, t_cloud, len(P), roll, pitch)

    # ── 기준 설정 (선택은 여기서 1회 — 이후는 추적) ─────────
    def _set_reference(self, Q):
        walls = []
        for az in self.a.azs:
            f = fit_sector(Q, az, self.a.hw, pick=self.a.pick)
            if f is None:
                self.get_logger().warn(f"기준 실패: {az}° 섹터에 벽 없음 — 재시도")
                return False
            walls.append({"az0": az, "ang0": f["ang"], "d0": f["dist"],
                          "label": label_of(az), "f": f})
        # 가림 구간에 걸린 섹터는 애초에 못 쓴다
        for w in walls:
            if in_ranges(w["az0"], self._exclude):
                self.get_logger().error(
                    f"섹터 {w['az0']}° 가 로봇암 가림 구간 안 — --fit 을 바꿔라")
                return False

        # 방 프레임 — 벽0 법선의 반대가 +X(방 안쪽), 왼손 안 되게 Y=Z×X.
        # 좌표 = 벽까지 수직거리이므로 마운트 오프셋·기울기가 안 들어간다.
        nA = walls[0]["f"]["n"].copy(); nA[2] = 0.0
        nA /= np.linalg.norm(nA)
        X = -nA
        Y = np.cross(UP, X)
        nB = walls[1]["f"]["n"].copy(); nB[2] = 0.0
        nB /= np.linalg.norm(nB)
        sB = 1.0 if float(-nB @ Y) >= 0 else -1.0
        ortho = abs(wrap180(walls[0]["ang0"] - walls[1]["ang0"]))

        # d_lat은 이 고정 법선 행렬을 역산하므로, 벽들이 거의 평행해 해가
        # 불안정하면 기준 자체를 받지 않는다. 87.8° 같은 작은 비직교는 cond≈1로
        # 충분히 안정적이고, 문제는 90° 여부가 아니라 두 법선의 선형 독립성이다.
        normal_rows = np.asarray(
            [-np.asarray(w["f"]["n"], dtype=float)[:2] for w in walls],
            dtype=float)
        shift_cond = float(np.linalg.cond(normal_rows))
        if not math.isfinite(shift_cond) or shift_cond > self.a.max_shift_cond:
            self.get_logger().error(
                f"기준 실패: 벽 법선 조건수 {shift_cond:.2f} > "
                f"{self.a.max_shift_cond:.2f} — 서로 다른 방향의 벽 두 면이 필요하다")
            return False

        # 시각화용 실제 벽 기하 (방 프레임 2D). 슬래브를 이상화된 x=0/y=0 평면으로
        # 그리면 두 벽이 정확히 90° 가 아닐 때(실측 87.8° 도 있었다) 모서리가 어긋나고,
        # 로봇 발치 중심 고정 길이로 그리면 구석에서 먼 로봇에선 두 벽이 안 만난다.
        # → 피팅된 평면 그대로 방 프레임에 놓고 **교점(진짜 모서리)** 을 계산해 둔다.
        p0 = np.array([walls[0]["d0"], sB * walls[1]["d0"]])
        geo = []
        for w, n3 in ((walls[0], nA), (walls[1], nB)):
            n2 = np.array([float(n3 @ X), float(n3 @ Y)])
            n2 /= np.linalg.norm(n2)
            foot = p0 + n2 * w["d0"]        # 로봇에서 벽에 내린 수선의 발
            geo.append({"n2": n2, "c": float(n2 @ foot), "foot": foot})
        A2 = np.array([geo[0]["n2"], geo[1]["n2"]])
        try:
            corner = np.linalg.solve(A2, np.array([geo[0]["c"], geo[1]["c"]]))
        except np.linalg.LinAlgError:
            corner = np.zeros(2)            # 평행한 두 벽 — 교점 없음(그때만 원점)

        self._ref = {"walls": walls, "X": X, "Y": Y, "sB": sB,
                     "yaw0": math.degrees(math.atan2(Y[0], X[0])),
                     "y0": sB * walls[1]["d0"],
                     "geo": geo, "corner": corner}
        self._track = [{"dist": w["d0"], "miss": 0, "reacq": 0} for w in walls]
        self._yaw = 0.0
        # 사이드카에 기준을 박아 둔다 — 이 값이 없으면 CSV 의 x/y/yaw 를 나중에
        # 해석할 수 없다 (기준이 언제 어디로 잡혔는지가 좌표의 정의 그 자체다).
        self._ref_epoch += 1
        ref_rec = {
            "epoch": self._ref_epoch,
            "t": time.time(),
            "fsm_label": self._fsm_label,
            "yaw0": float(self._ref["yaw0"]),
            "ortho_deg": float(ortho),
            "shift_condition": shift_cond,
            "corner_xy": [float(v) for v in corner],
            "walls": [reference_wall_record(w) for w in walls],
        }
        # `reference` 는 최신 1건 (기존 소비자 호환), `references` 는 전체 이력.
        # trial 마다 다시 잡으면 원점이 여러 번 바뀌므로 이력이 없으면 CSV 해석이 불가능하다.
        self._meta["reference"] = ref_rec
        self._meta.setdefault("references", []).append(ref_rec)
        self._write_meta()
        self.get_logger().info(
            "기준 확정: " + " / ".join(
                f"{w['label']} {w['d0']:.3f}m({w['ang0']:+.1f}°)" for w in walls)
            + f"  벽 사이 각 {ortho:.1f}°"
            + f"  변위 조건수 {shift_cond:.2f}"
            + ("  [주의: 90° 에서 멀다]" if abs(ortho - 90) > 10 else ""))
        return True

    # ── 측정 ────────────────────────────────────────────────
    def _measure(self, Q, t_ros, t_cloud, n_pts, roll, pitch):
        R = self._ref
        fits, devs = [], {}
        for i, w in enumerate(R["walls"]):
            tr = self._track[i]
            f = fit_sector(Q, w["az0"] + self._yaw, self.a.hw, seed_at=tr["dist"])
            # 연속성 게이트 — 로봇은 한 창 사이에 max_jump 를 순간이동 못 한다
            if f is not None and abs(f["dist"] - tr["dist"]) > self.a.max_jump:
                f = None
            if f is None:
                tr["miss"] += 1
                if tr["miss"] >= self.a.reacquire_after:
                    # 오래 놓쳤다 — 정체를 버리고 선택 규칙으로 재획득.
                    # 단 **아무 면이나 받아들이면 안 된다.** 재획득한 면의 법선이
                    # 기준 벽과 전혀 다른 방향이면 그건 다른 벽이고, 그걸 조용히
                    # 물면 valid=1 인 채로 좌표가 통째로 거짓이 된다.
                    # 실측(2026-07-31): 라이다를 84° 돌렸더니 한 방향이 성공률 100%
                    # 를 유지하면서 법선이 +71°→-20°, 거리 2.46→1.80m 로 바뀌었다.
                    # 다른 벽을 물고도 정상으로 보고한 것 — 조용한 오답이 가장 나쁘다.
                    cand = fit_sector(Q, w["az0"] + self._yaw, self.a.hw,
                                      pick=self.a.pick)
                    if cand is not None:
                        off = abs(wrap180(cand["ang"] - w["ang0"] - self._yaw))
                        if off <= self.a.reacq_tol:
                            f = cand
                            tr.update(dist=f["dist"], miss=0)
                            tr["reacq"] += 1
                            self.get_logger().warn(
                                f"{w['label']} 재획득 → {f['dist']:.3f}m "
                                f"(법선 편차 {off:.1f}°)")
                        elif tr["miss"] % 25 == 0:
                            self.get_logger().error(
                                f"{w['label']} 재획득 거부 — 법선 편차 {off:.1f}° "
                                f"> {self.a.reacq_tol:.0f}°: 기준과 다른 벽이다. "
                                "라이다를 옮겼다면 /lidar_room/set_reference 로 "
                                "기준을 다시 잡아라")
            else:
                tr.update(dist=f["dist"], miss=0)
            fits.append(f)
            if f is not None:
                devs[i] = wrap180(f["ang"] - w["ang0"])

        # yaw 합산은 중앙값 기반 (요구사항 2) — 한 벽이 미쳐도 안 끌려간다
        if devs:
            dyaw, keep = combine_yaw(devs, self.a.reject_deg)
            self._yaw = dyaw
        else:
            keep = []

        okA = fits[0] is not None
        okB = len(fits) > 1 and fits[1] is not None
        x = fits[0]["dist"] if okA else float("nan")
        y = R["sB"] * fits[1]["dist"] if okB else float("nan")

        # 현재 법선은 로봇 yaw와 함께 회전한다. 누적 직진성 좌표에는 기준 시점
        # 법선을 고정해 거리 변화의 2×2 연립방정식을 풀고, 고정 직교 Y축으로
        # 투영해야 한다. 측면벽 거리 변화 자체는 벽이 비직교일 때 전진 성분을
        # 포함하므로 d_lat으로 쓰지 않는다.
        base = {i: {"n": w["f"]["n"], "dist": w["d0"]}
                for i, w in enumerate(R["walls"])}
        cur = {i: fits[i] for i in range(len(fits)) if fits[i] is not None}
        sol = solve_room_shift(cur, base, R["X"], R["Y"],
                               max_condition=self.a.max_shift_cond) \
            if len(cur) >= 2 else None
        d_lat = sol["lateral"] if sol is not None else float("nan")
        yaw_room = R["yaw0"] - self._yaw                 # 방 기준 로봇 yaw
        valid = int(okA and okB and sol is not None)

        # 표시용 부드러운 값 — 최근 --smooth 초의 중앙값. 원인 진단이 가능해야
        # 하므로 CSV/state 의 원시값은 그대로 두고 **표시 경로만** 부드럽게 한다.
        sm = None
        if valid:
            self._hist.append((t_ros, x, y, yaw_room, d_lat))
            while self._hist and t_ros - self._hist[0][0] > self.a.smooth:
                self._hist.popleft()
            arr = np.array([h[1:] for h in self._hist])
            sm = np.median(arr, axis=0)
            # yaw 는 ±180° 경계를 넘을 수 있어 최신값 기준 편차의 중앙값으로
            sm[2] = yaw_room + float(np.median(
                [wrap180(h[3] - yaw_room) for h in self._hist]))
        self._publish(t_ros, x, y, yaw_room, d_lat, valid, fits, sm)
        self._log(t_ros, t_cloud, n_pts, roll, pitch, valid, x, y, d_lat,
                  sol, fits, devs, keep)

    # ── 발행 ────────────────────────────────────────────────
    def _publish(self, t, x, y, yaw_room, d_lat, valid, fits, sm=None):
        stamp = self.get_clock().now().to_msg()
        st = Float64MultiArray()
        # Prefix v2: first six fields stay unchanged for existing consumers;
        # ref_epoch makes wall identity observable to the motion safety path.
        yaw_delta = wrap180(yaw_room - self._ref["yaw0"])
        st.data = [t, float(valid), x, y, yaw_room, d_lat,
                   float(self._ref_epoch)] + [
            v for f in fits for v in
            ((f["dist"], f["rms"], float(f["npts"])) if f else
             (float("nan"),) * 3)] + [yaw_delta]
        self.pub_state.publish(st)

        if not valid:
            # 값이 없다고 화면까지 멎으면 안 된다 — 마지막 유효 값이 최신인 척
            # 남는 "조용한 동결" 이 가장 위험하다. 빨간 상태 텍스트로 덮어쓴다.
            px, py = (self._last_valid[1], self._last_valid[2]) \
                if self._last_valid else (0.0, 0.0)
            ago = (t - self._last_valid[0]) if self._last_valid else float("inf")
            bad = Marker()
            bad.header.frame_id = "room"
            bad.header.stamp = stamp
            bad.ns, bad.id = "info", 0
            bad.type, bad.action = Marker.TEXT_VIEW_FACING, Marker.ADD
            bad.pose.position.x, bad.pose.position.y = px, py
            bad.pose.position.z = 1.2
            bad.scale.z = 0.22
            bad.color.r, bad.color.a = 1.0, 1.0
            bad.color.g = bad.color.b = 0.2
            bad.text = (f"!! 벽 추적 실패 — 값 무효 (마지막 유효 {ago:.0f}s 전)\n"
                        "라이다를 옮겼으면 섹터 재선정 + 기준 재설정 필요")
            arr = MarkerArray()
            arr.markers.append(bad)
            self.pub_viz.publish(arr)
            return
        self._last_valid = (t, x, y)

        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = "room"
        ps.pose.position.x, ps.pose.position.y = x, y
        ps.pose.orientation.z = math.sin(math.radians(yaw_room) / 2)
        ps.pose.orientation.w = math.cos(math.radians(yaw_room) / 2)
        self.pub_pose.publish(ps)

        if sm is not None:
            p2 = PoseStamped()
            p2.header.stamp = stamp
            p2.header.frame_id = "room"
            p2.pose.position.x, p2.pose.position.y = float(sm[0]), float(sm[1])
            p2.pose.orientation.z = math.sin(math.radians(float(sm[2])) / 2)
            p2.pose.orientation.w = math.cos(math.radians(float(sm[2])) / 2)
            self.pub_pose_smooth.publish(p2)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = "room"
        tf.child_frame_id = "unilidar_lidar"
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.translation.z = 0.0
        tf.transform.rotation = ps.pose.orientation
        self.tf_bc.sendTransform(tf)

        arr = MarkerArray()
        # 기준 벽 슬래브 — 피팅된 실제 평면을 방 프레임에 그대로 그린다.
        # 각 벽은 **모서리(두 평면의 교점)에서 시작해** 수선의 발을 지나 1.5m 더
        # 이어진다. 두 벽이 90° 가 아니어도 모서리에서 정확히 만난다.
        R = self._ref
        corner = R["corner"]
        for mid, (g, col) in enumerate(zip(
                R["geo"], ((0.00, 0.45, 0.70), (0.90, 0.62, 0.00)))):
            t2 = np.array([-g["n2"][1], g["n2"][0]])     # 벽을 따라가는 방향
            along = float((g["foot"] - corner) @ t2)
            if along < 0:
                t2, along = -t2, -along
            start = corner - t2 * 0.3                    # 모서리 살짝 지나 겹치게
            end = corner + t2 * (along + 1.5)
            mid_pt = 0.5 * (start + end)
            yaw_m = math.atan2(t2[1], t2[0])
            m = Marker()
            m.header.frame_id = "room"
            m.header.stamp = stamp
            m.ns, m.id, m.type, m.action = "wall", mid, Marker.CUBE, Marker.ADD
            m.pose.position.x, m.pose.position.y = float(mid_pt[0]), float(mid_pt[1])
            m.pose.position.z = 0.75
            m.pose.orientation.z = math.sin(yaw_m / 2)
            m.pose.orientation.w = math.cos(yaw_m / 2)
            m.scale.x = float(np.linalg.norm(end - start))
            m.scale.y, m.scale.z = 0.02, 1.5
            m.color.r, m.color.g, m.color.b, m.color.a = (*col, 0.45)
            arr.markers.append(m)
        cn = Marker()
        cn.header.frame_id = "room"
        cn.header.stamp = stamp
        cn.ns, cn.id, cn.type, cn.action = "wall", 99, Marker.SPHERE, Marker.ADD
        cn.pose.position.x, cn.pose.position.y = float(corner[0]), float(corner[1])
        cn.pose.position.z = 0.75
        cn.pose.orientation.w = 1.0
        cn.scale.x = cn.scale.y = cn.scale.z = 0.12
        cn.color.r, cn.color.g, cn.color.b, cn.color.a = 0.8, 0.47, 0.65, 0.9
        arr.markers.append(cn)
        txt = Marker()
        txt.header.frame_id = "room"
        txt.header.stamp = stamp
        txt.ns, txt.id = "info", 0
        txt.type, txt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = x, y, 1.2
        txt.scale.z = 0.18
        txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
        if sm is not None:
            txt.text = (f"x {sm[0]:.3f}m  y {sm[1]:.3f}m\n"
                        f"yaw {sm[2]:+.2f}°  d_lat {sm[3]*100:+.2f}cm\n"
                        f"({self.a.smooth:.0f}s 중앙값 — 원시값은 CSV)")
        else:
            txt.text = (f"x {x:.3f}m  y {y:.3f}m\n"
                        f"yaw {yaw_room:+.2f}°  d_lat {d_lat*100:+.2f}cm")
        arr.markers.append(txt)
        rb = Marker()
        rb.header.frame_id = "unilidar_lidar"
        rb.header.stamp = stamp
        rb.ns, rb.id, rb.type, rb.action = "robot", 0, Marker.ARROW, Marker.ADD
        rb.pose.orientation.w = 1.0
        rb.scale.x, rb.scale.y, rb.scale.z = 0.5, 0.06, 0.06
        rb.color.r, rb.color.g, rb.color.b, rb.color.a = 0.8, 0.47, 0.65, 1.0
        arr.markers.append(rb)
        self.pub_viz.publish(arr)

        # 어떤 점으로 쟀는지의 점 단위 표시는 /unilidar/cloud 를 겹쳐 보는 것으로
        # 갈음한다 (인라이어 좌표는 피팅 dict 에 없다 — 필요해지면 fit_sector 가
        # 인라이어를 반환하게 확장할 것).

    # ── CSV ─────────────────────────────────────────────────
    def _log(self, t_ros, t_cloud, n_pts, roll, pitch, valid, x, y, d_lat,
             sol, fits, devs, keep):
        row = [f"{t_ros:.4f}", f"{t_cloud:.4f}", str(n_pts),
               f"{roll:.3f}", f"{pitch:.3f}", str(valid),
               f"{x:.5f}", f"{y:.5f}", f"{self._ref['yaw0'] - self._yaw:.4f}",
               f"{d_lat:.5f}",
               f"{sol['dx']:.5f}" if sol else "nan",
               f"{sol['dy']:.5f}" if sol else "nan",
               f"{sol['cond']:.2f}" if sol else "nan",
               self._fsm_state, self._fsm_label, str(self._ref_epoch),
               f"{wrap180(-self._yaw):.4f}"]
        for i, f in enumerate(fits):
            if f is None:
                row += ["nan"] * 5 + ["0", str(self._track[i]["miss"])]
            else:
                row += [f"{f['dist']:.5f}", f"{f['ang']:.4f}",
                        f"{f['rms']:.5f}", str(f["npts"]),
                        f"{devs.get(i, float('nan')):.4f}",
                        str(int(i in keep)), str(self._track[i]["miss"])]
        self._csv.write(",".join(row) + "\n")
        self._maybe_promote()

    def close(self):
        try:
            self._csv.close()
        except Exception:
            pass
        try:
            self._meta["t_end"] = time.time()
            self._meta["idle"] = self._idle
            self._write_meta()
        except Exception:
            pass


def parse_args(argv=None):
    """CLI 파싱. 테스트가 노드를 실제로 띄울 수 있도록 main 에서 분리했다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", default="0,90,270",
                    help="섹터 중심 방위각들 (첫째=x/전진 기준 벽, 둘째 이상은 "
                         "기준 법선 역산에 사용)")
    ap.add_argument("--hw", type=float, default=15.0)
    ap.add_argument("--pick", choices=["dense", "far"], default="dense")
    ap.add_argument("--exclude", default="auto")
    ap.add_argument("--rnear", type=float, default=0.30)
    ap.add_argument("--occ-min-pts", type=int, default=120000,
                    help="가림 판정 전에 모을 원본 점 수 (~3s)")
    ap.add_argument("--max-elev", type=float, default=55.0)
    ap.add_argument("--window", type=float, default=1.0, help="누적 창(초) — 정지 정밀도와 이동 중 뭉개짐의 절충. 실측: 0.5s→sd 1.1cm, 2s→0.40cm (책상)")
    ap.add_argument("--rate", type=float, default=5.0, help="처리·발행 주기(Hz)")
    ap.add_argument("--max-cloud-age", type=float, default=0.5,
                    help="마지막 클라우드 도착 후 이 시간(초)을 넘기면 valid=0 을 "
                         "발행한다. 드라이버가 멎어도 옛 점군을 계속 재피팅해 "
                         "정상값처럼 내보내던 구멍을 막는다 (2026-08-14 실기)")
    ap.add_argument("--max-jump", type=float, default=0.30,
                    help="한 창 사이 허용 거리 변화(m) — 연속성 게이트")
    ap.add_argument("--reacquire-after", type=int, default=10)
    ap.add_argument("--reject-deg", type=float, default=3.0)
    ap.add_argument("--reacq-tol", type=float, default=20.0,
                    help="재획득 시 허용할 법선 편차(도). 넘으면 다른 벽으로 보고 거부")
    ap.add_argument("--max-shift-cond", type=float, default=5.0,
                    help="기준 벽 법선 역산의 최대 조건수. 넘으면 d_lat을 믿을 수 "
                         "없으므로 기준 설정/측정을 fail-closed 처리")
    ap.add_argument("--grav-alpha", type=float, default=0.02, help="중력 EMA 계수")
    ap.add_argument("--smooth", type=float, default=3.0,
                    help="표시용 중앙값 창(초) — pose_smooth·텍스트에만 적용, 로그는 원시값")
    ap.add_argument("--auto-ref", action="store_true", default=True,
                    help="첫 유효 창에서 자동으로 기준을 잡는다")
    ap.add_argument("--ref-each-trial", dest="ref_each_trial",
                    action="store_true", default=True,
                    help="trial 마다(SS_STANDSTILL 진입 시) 기준을 다시 잡는다. "
                         "FSM 이 없으면 아무 일도 안 일어난다")
    ap.add_argument("--no-ref-each-trial", dest="ref_each_trial",
                    action="store_false",
                    help="기준을 세션 처음 한 번만 잡는다 (구 동작)")
    ap.add_argument("--topic", default="/unilidar/cloud")
    ap.add_argument("--imu-topic", default="/unilidar/imu")
    ap.add_argument("--log-dir", default=os.path.expanduser(
        "~/payload_rl_project/results/payload_rl/lidar_room"))
    ap.add_argument("--tag", default=None,
                    help="이 세션의 이름 (예: 3way, settle). 주면 파일이 "
                         "lidar_room_<ts>_<tag>.csv 로 열린다. 안 주면 _idle 로 "
                         "열렸다가 실제 trial 이 붙는 순간 이름에서 _idle 이 빠진다. "
                         "FSM 없이 손으로 도는 세션(줄자 비교 등)은 반드시 줄 것")
    a = ap.parse_args(argv)
    a.azs = [float(v) for v in a.fit.split(",")]
    if a.tag and not all(c.isalnum() or c in "-_" for c in a.tag):
        ap.error("--tag 는 영숫자·'-'·'_' 만 쓸 것 (파일 이름이 된다)")
    return a


def main():
    a = parse_args()

    rclpy.init()
    node = LidarRoomNode(a)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass                 # timeout/SIGTERM 이 spin 안에서 이미 내렸을 수 있다
    return 0


if __name__ == "__main__":
    sys.exit(main())
