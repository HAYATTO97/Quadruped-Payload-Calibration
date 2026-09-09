#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""참외 v3 실행 CLI — 검증된 입력 → (ROS 어댑터) → DEV 수집 / MIXED·UNSEEN 짝 평가. amendment 2026-09-08 §8.

  PAYLOAD_RL_RUN_PY(torch_env) 로만 실행한다(pupil_apriltags·rclpy). 런처 scripts/s2_melon_v3.sh --run 이 모든 게이트를 통과한 뒤 exec 한다.
  직접 부를 때도 같은 게이트를 다시 검사한다(READY, schedule sha, manifest 대조, 승인 문자열 일치, MELON_V3_ALLOW_ROS=1).

  python tools/run_melon_v3.py --config C.yaml --registry R.json --split S.json --role dev|mixed|unseen
         --schedule X.csv --schedule-manifest X_manifest.json --schedule-sha256 SHA --result-dir DIR --run-id ID
         --speed 0.1 --duration 20 --settle 1.0 --approve "<정확한 문자열>" [--ensemble-manifest M.json] [--gp-manifest G.json]
         [--training-manifest T.json  # mixed/unseen 필수: C/G 산출물 ↔ DEV buffer/schedule/config/feature 동결 대조] [--discard-pending REASON]
         [--dry-run]   # dry-run: 입력 대조·세션 조립까지만(어댑터 생성·ROS 없음), 아무 것도 쓰지 않는다

exit: 0 완료, 2 READY=NO, 3 인자/대조/승인 실패, 5 의존 누락(설치 금지), 6 운영자 확인 필요로 중단, 7 실행 중 예외(원장에 session_end complete=false).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))

from payload_rl import melon_config_v3 as C                                     # noqa: E402
from payload_rl import melon_runner_v3 as RN                                    # noqa: E402
from payload_rl.melon_sequence_fsm import OperatorConfirmationRequired           # noqa: E402

ROLE_MAP = {"dev": "DEV", "mixed": "MIXED", "unseen": "UNSEEN"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True); ap.add_argument("--registry", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--role", required=True, choices=sorted(ROLE_MAP)); ap.add_argument("--schedule", required=True)
    ap.add_argument("--schedule-manifest", required=True); ap.add_argument("--schedule-sha256", required=True)
    ap.add_argument("--result-dir", required=True); ap.add_argument("--run-id", required=True)
    ap.add_argument("--speed", type=float, required=True); ap.add_argument("--duration", type=float, required=True)
    ap.add_argument("--settle", type=float, required=True); ap.add_argument("--approve", default="")
    ap.add_argument("--ensemble-manifest", default=""); ap.add_argument("--gp-manifest", default=""); ap.add_argument("--discard-pending", default="")
    ap.add_argument("--training-manifest", default="", help="MIXED/UNSEEN 필수 — freeze_training_artifacts_v3.py 산출(frozen)")
    ap.add_argument("--abandon-attempt", action="append", default=[], metavar="SEQ:REASON",
                    help="DEV 복구 규약(사용자 결정 09-09): 차단 상태(증거 없는/불완전한 terminal) 의 sequence 시도를 공식 포기하고 L0 재시작. 원장 attempt_abandoned 기록")
    ap.add_argument("--detector-profile", default="night", choices=("day", "night"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    # --abandon-attempt 는 ROS/node/result-dir 생성 전에 전부 검증한다(Codex 16:10 R2): 구문 SEQ:사유, 정수 SEQ, 빈 사유 금지, DEV 전용
    abandon: dict = {}
    for item in args.abandon_attempt:
        sid_s, sep, reason = item.partition(":")
        if not sep or not reason.strip() or not sid_s.strip().lstrip("-").isdigit() or int(sid_s) <= 0:
            print(f"--abandon-attempt 형식은 <양의 정수 SEQ>:<사유> ({item!r})", file=sys.stderr); return 3
        if int(sid_s) in abandon:
            print(f"--abandon-attempt sequence {int(sid_s)} 중복", file=sys.stderr); return 3
        abandon[int(sid_s)] = reason.strip()
    if abandon and ROLE_MAP[args.role] != "DEV":
        print("--abandon-attempt 는 DEV 수집에만 쓴다(평가 order 는 확정 종결 규약)", file=sys.stderr); return 3

    cfg = C.load_config_v3(args.config)
    if not cfg.ready_report().ready:
        print("READY=NO — 실행 거부", file=sys.stderr); return 2
    role = ROLE_MAP[args.role]
    try:
        v = RN.verify_inputs(config=cfg, registry_path=args.registry, split_path=args.split, schedule_path=args.schedule,
                             schedule_manifest_path=args.schedule_manifest, role=role, claimed_schedule_sha256=args.schedule_sha256)
    except (RN.RunnerContractError, C.ConfigError, Exception) as exc:          # noqa: BLE001
        print(f"입력 대조 실패: {exc}", file=sys.stderr); return 3
    p = cfg.raw["physical"]
    from payload_rl.melon_ros_adapter_v3 import ArmedContext
    expected = ArmedContext.expected_for(anchor_y=float(p["fixed_b_anchor_y"]), y_min=float(p["absolute_y_min"]), y_max=float(p["absolute_y_max"]),
                                         delta_limit=float(p["delta_y_limit"]), roll_abort=float(p["hard_abort_roll_deg"]),
                                         pitch_abort=float(p["hard_abort_pitch_deg"]), imu_stale_s=float(p["imu_stale_s"]),
                                         marker_stale_s=float(p["marker_stale_s"]), min_marker_frames=int(p["min_marker_frames_forward"]),
                                         forward_speed_mps=args.speed, forward_duration_s=args.duration, settle_s=args.settle,
                                         max_melon_count=int(p["max_melon_count"]), schedule_sha256=v.schedule_file_sha256,   # 승인 identity = CSV 파일 sha(런처 sha256sum 과 동일)
                                         config_sha256=cfg.sha256, max_d_lateral_m=float(p["max_d_lateral_m"]),
                                         lateral_departure_frames=int(p["lateral_departure_consecutive_frames"]),
                                         lateral_departure_s=float(p["lateral_departure_min_duration_s"]))
    policy, ens_prov, policies = None, {}, {}
    if role != "DEV":
        arms_needed = sorted({a for r in v.rows for a in r.pair_order if a != "B"})
        if not args.training_manifest:
            print("MIXED/UNSEEN 에는 --training-manifest(frozen training artifacts, freeze_training_artifacts_v3.py) 가 필요하다 — "
                  "C/G 산출물이 이 실험의 DEV buffer/schedule 에 묶였는지 확인하지 않고는 시작하지 않는다", file=sys.stderr); return 3
        try:
            tm_prov = RN.verify_training_manifest(args.training_manifest, v, ensemble_manifest_path=args.ensemble_manifest, gp_manifest_path=args.gp_manifest)
        except (RN.RunnerContractError, OSError, ValueError) as exc:
            print(f"training manifest 대조 실패: {exc}", file=sys.stderr); return 3
        ens_prov.update(tm_prov)
        try:
            if "C" in arms_needed:
                if not args.ensemble_manifest:
                    print("MIXED/UNSEEN 에는 --ensemble-manifest(학습된 C) 가 필요하다", file=sys.stderr); return 3
                policy, c_prov = RN.load_policy_from_ensemble(args.ensemble_manifest, expected_schedule_sha256_of_training=tm_prov["dev_schedule_sha256"],
                                                              expected_dataset_sha256=tm_prov["dev_buffer_sha256"])
                policies["C"] = policy; ens_prov.update(c_prov)
            if "G" in arms_needed:
                if not args.gp_manifest:
                    print("schedule 에 G 팔이 있다 — --gp-manifest(DEV 로 학습한 GP 응답모형) 가 필요하다", file=sys.stderr); return 3
                ccfg_tmp = RN.collection_config(v)
                g_policy, g_prov = RN.load_policy_from_gp(args.gp_manifest, bounds=ccfg_tmp.bounds, spec=RN.feature_spec(v),
                                                          expected_dataset_sha256=tm_prov["dev_buffer_sha256"], expected_schedule_sha256=tm_prov["dev_schedule_sha256"])
                policies["G"] = g_policy; ens_prov.update(g_prov)
        except (RN.RunnerContractError, Exception) as exc:                                  # noqa: BLE001
            print(f"학습 산출물 로드 거부: {exc}", file=sys.stderr); return 3
    if args.dry_run:
        print(json.dumps({"dry_run": True, "role": role, "n_rows": len(v.rows), "schedule_sha256": v.schedule_sha256, "schedule_file_sha256": v.schedule_file_sha256,
                          "abandon_attempt": abandon,
                          "provenance": {**v.provenance(), **ens_prov}, "expected_approval": expected}, ensure_ascii=False, indent=2))
        return 0
    if args.approve.strip() != expected:
        print("승인 문자열 불일치 — 정확히 다음을 --approve 로:", file=sys.stderr); print(f"  {expected}", file=sys.stderr); return 3
    if os.environ.get("MELON_V3_ALLOW_ROS") != "1":
        print("MELON_V3_ALLOW_ROS=1 없음 — ROS 기동 거부", file=sys.stderr); return 3
    from payload_rl.melon_ros_adapter_v3 import (AdapterCoreV3, SafetyThresholds, create_ros_adapter, detector_dependency_status)
    from payload_rl.melon_marker_source_v3 import MarkerSourceThresholds, PupilDetector
    dep = detector_dependency_status()
    if not dep["detector_capable"] or not dep["ros_capable"]:
        print(f"의존 누락 {dep} — 설치하지 말고 torch_env 로 실행", file=sys.stderr); return 5
    os.makedirs(args.result_dir, exist_ok=True)
    core = AdapterCoreV3(thresholds=SafetyThresholds(float(p["hard_abort_roll_deg"]), float(p["hard_abort_pitch_deg"]), float(p["imu_stale_s"])),
                         marker_thresholds=MarkerSourceThresholds(marker_stale_s=float(p["marker_stale_s"])),
                         detector=PupilDetector(args.detector_profile), min_marker_frames_forward=int(p["min_marker_frames_forward"]),
                         max_d_lateral_m=float(p["max_d_lateral_m"]), result_dir=args.result_dir,
                         lateral_departure_frames=int(p["lateral_departure_consecutive_frames"]), lateral_departure_s=float(p["lateral_departure_min_duration_s"]))
    armed = ArmedContext(approved_text=args.approve, expected_text=expected)
    node = create_ros_adapter(core=core, armed=armed, forward_speed_mps=args.speed, forward_duration_s=args.duration, settle_s=args.settle)
    import rclpy
    from rclpy.executors import MultiThreadedExecutor
    ex = MultiThreadedExecutor(num_threads=4); ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True); spin.start()
    rc = 0
    try:
        s = RN.build_session(v, adapter=node, result_dir=args.result_dir, run_id=args.run_id, policy=policy,
                             discard_pending_reason=args.discard_pending, policies=policies)
        if ens_prov:
            s.ccfg.provenance.update(ens_prov)      # type: ignore[attr-defined]
        if role == "DEV":
            rep = RN.run_dev_collection(s, confirm=node.confirm, abandon=abandon)
        else:
            rep = RN.run_paired_eval(s, confirm=node.confirm)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        rc = 0 if rep["complete"] else 6
    except OperatorConfirmationRequired as exc:
        print(f"운영자 확인 필요로 중단: {exc}", file=sys.stderr); rc = 6
    except RN.RunnerContractError as exc:
        print(f"세션 조립 거부: {exc}", file=sys.stderr); rc = 3
    except KeyboardInterrupt:
        print("KeyboardInterrupt — 원장 session_end complete=false; 재개는 같은 result-dir 로 다시 실행", file=sys.stderr); rc = 7
    finally:
        try:
            ex.shutdown(); node.destroy_node(); rclpy.shutdown()
        except Exception:                                    # noqa: BLE001
            pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
