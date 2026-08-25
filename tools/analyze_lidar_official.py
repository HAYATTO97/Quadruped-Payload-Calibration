#!/usr/bin/env python3
"""Official trial-UID LiDAR integrity report; refuses incomplete RCB sessions."""
import argparse, csv, json, os, sys
import math
from dataclasses import asdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "payload_rl"))
from payload_rl.lidar_trial_analysis import analyze_trial


def read_many(paths, what):
    rows, expected_fields = [], None
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(x.replace("\0", "") for x in f)
            fields = reader.fieldnames or []
            if expected_fields is None:
                expected_fields = fields
            elif fields != expected_fields:
                raise SystemExit(f"{what} split-file header mismatch: {path}")
            rows.extend(reader)
    return rows


def comparison_row_ok(row):
    try:
        return (row.get("comparison_time_source") == "stats_motion_settle" and
                float(row.get("m_departure_line_valid", "nan")) == 1.0 and
                float(row.get("l_departure_line_valid", "nan")) == 1.0 and
                float(row.get("m_start_n", "nan")) >= 2 and
                float(row.get("l_start_n", "nan")) >= 2 and
                float(row.get("m_endpoint_n", "nan")) >= 2 and
                float(row.get("l_endpoint_n", "nan")) >= 2 and
                all(math.isfinite(float(row.get(k, "nan"))) for k in (
                    "m_dlat_end", "l_dlat_end", "m_heading_error_deg",
                    "l_heading_error_deg", "l_x_end")))
    except (TypeError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True,
                    help="make_lidar_session_manifest.py가 만든 v2 세션 계약")
    ap.add_argument("--stats", required=True, nargs="+")
    ap.add_argument("--events", required=True, nargs="+")
    ap.add_argument("--lidar", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--comparison",
                    help="join_marker_lidar.py가 만든 trial별 비교 CSV (4m 필수)")
    ap.add_argument("--target", type=float)
    ap.add_argument("--expected", type=int, default=54)
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    if (manifest.get("schema") != "payload_rl.lidar_rcb_session.v2" or
            manifest.get("protocol") != "marker_matched_v1" or
            manifest.get("lateral_coordinate") !=
            "reference_normal_cartesian_v1"):
        raise SystemExit(
            "official analysis requires v2 marker_matched_v1 manifest with "
            "reference_normal_cartesian_v1 lateral coordinates")
    try:
        start_m = float(manifest["start_m"])
        stop_m = float(manifest["stop_m"])
        max_shift_condition = float(
            manifest["thresholds"]["wall_normal_condition_max"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit("invalid official session distance/coordinate contract")
    if not math.isfinite(max_shift_condition) or max_shift_condition <= 1.0:
        raise SystemExit("invalid wall-normal condition-number threshold")
    if a.target is not None and not math.isclose(a.target, stop_m, abs_tol=1e-9):
        raise SystemExit("analysis target differs from session manifest stop_m")
    target = stop_m
    comparison_required = start_m < 8.0
    calibration = manifest.get("calibration", {})
    if (start_m >= 8.0 and
            (calibration.get("source") != "site_b_4m_bridge" or
             calibration.get("must_revalidate_at_site_b_4m_bridge") is not False or
             int(calibration.get("n_valid_trials", 0)) < 6)):
        raise SystemExit(
            "8m official analysis requires completed Site-B 4m mount-yaw calibration")
    if comparison_required and not a.comparison:
        raise SystemExit("4m bridge analysis requires marker/LiDAR comparison CSV")
    stats = read_many(a.stats, "stats")
    events = read_many(a.events, "events")
    lidar = read_many([a.lidar], "lidar")
    comparison = read_many([a.comparison], "comparison") if a.comparison else []
    attempts = [r for r in stats if r.get("condition") in ("A", "B", "C")
                and r.get("warmup", "0") == "0"]
    # A failed attempt does not consume the predeclared RCB schedule slot; the
    # FSM repeats that condition.  Therefore only successful, non-warmup rows
    # are the official result set.  Keep failures visible for audit instead of
    # silently mixing them into the required A/B/C count.
    official = [r for r in attempts if r.get("reason") == "lidar_stop_success"]
    failed_attempts = []
    for row in attempts:
        if row.get("reason") == "lidar_stop_success":
            continue
        try:
            uid = int(float(row.get("trial_uid", -1)))
        except (TypeError, ValueError):
            uid = -1
        failed_attempts.append({"uid": uid,
                                "condition": row.get("condition", ""),
                                "reason": row.get("reason", "")})
    results = [analyze_trial(
        lidar, row, events, target=target,
        max_shift_condition=max_shift_condition) for row in official]
    counts = {c: sum(r.condition == c for r in results) for c in "ABC"}
    uids = [r.uid for r in results]
    uid_contract = len(set(uids)) == len(uids) and all(uid > 0 for uid in uids)
    count_contract = (len(results) == a.expected and uid_contract and
                      counts == dict.fromkeys("ABC", a.expected // 3))
    integrity_contract = bool(results) and all(r.passed for r in results)
    official_uid_set = set(uids)
    comp_by_uid = {}
    duplicate_comp_uid = False
    for row in comparison:
        try:
            uid = int(float(row.get("trial_uid", -1)))
        except (TypeError, ValueError):
            continue
        # The joined file may legitimately contain warmup and failed-attempt
        # rows.  They are diagnostics, not members of the official contract.
        if uid not in official_uid_set:
            continue
        if uid in comp_by_uid:
            duplicate_comp_uid = True
        comp_by_uid[uid] = row
    comparison_contract = (not duplicate_comp_uid and set(comp_by_uid) == set(uids) and
                           all(comparison_row_ok(comp_by_uid[uid]) for uid in uids)
                           if a.comparison else not comparison_required)
    comparison_status = (
        "passed" if a.comparison and comparison_contract else
        "failed" if a.comparison else
        "not_applicable_long_range")
    contract = (count_contract and integrity_contract and
                (comparison_contract if comparison_required else True))
    report = {"schema":"payload_rl.lidar_official_report.v3", "contract_passed":contract,
              "session_schema":manifest["schema"], "protocol":manifest["protocol"],
              "lateral_coordinate":manifest["lateral_coordinate"],
              "wall_normal_condition_max":max_shift_condition,
              "calibration":calibration,
              "start_m":start_m, "stop_m":stop_m,
              "count_contract_passed":count_contract,
              "integrity_contract_passed":integrity_contract,
              "comparison_contract_passed":comparison_contract,
              "comparison_required":comparison_required,
              "comparison_status":comparison_status,
              "n":len(results), "condition_counts":counts, "uid_contract":uid_contract,
              "integrity_passed":sum(r.passed for r in results),
              "failed_attempt_count":len(failed_attempts),
              "failed_attempts":failed_attempts,
              "trials":[asdict(r) for r in results]}
    with open(a.output, "w", encoding="utf-8") as f: json.dump(report, f, indent=2)
    print(json.dumps({k:v for k,v in report.items() if k != "trials"}, indent=2))
    if not contract:
        raise SystemExit(
            "official count/UID/condition or per-trial integrity contract failed")


if __name__ == "__main__": main()
