#!/usr/bin/env python3
import csv, json, os, subprocess, sys, tempfile

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),"../.."))
TOOL=os.path.join(ROOT,"tools","analyze_lidar_official.py")

def write(path, fields, rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    with tempfile.TemporaryDirectory() as td:
        stats=os.path.join(td,"stats.csv"); events=os.path.join(td,"events.csv")
        stats_more=os.path.join(td,"stats_more.csv")
        events_more=os.path.join(td,"events_more.csv")
        lidar=os.path.join(td,"lidar.csv"); out=os.path.join(td,"out.json")
        comparison=os.path.join(td,"comparison.csv")
        manifest=os.path.join(td,"manifest.json")
        manifest_long=os.path.join(td,"manifest_long.json")
        uncalibrated_long=os.path.join(td,"uncalibrated_long.json")
        legacy_manifest=os.path.join(td,"legacy_manifest.json")
        old_coordinate_manifest=os.path.join(td,"old_coordinate_manifest.json")
        with open(manifest,"w") as f:
            json.dump({"schema":"payload_rl.lidar_rcb_session.v2",
                       "protocol":"marker_matched_v1",
                       "lateral_coordinate":"reference_normal_cartesian_v1",
                       "thresholds":{"wall_normal_condition_max":5.0},
                       "start_m":4.0,"stop_m":1.5},f)
        with open(manifest_long,"w") as f:
            json.dump({"schema":"payload_rl.lidar_rcb_session.v2",
                       "protocol":"marker_matched_v1",
                       "lateral_coordinate":"reference_normal_cartesian_v1",
                       "thresholds":{"wall_normal_condition_max":5.0},
                       "calibration":{"source":"site_b_4m_bridge",
                                      "must_revalidate_at_site_b_4m_bridge":False,
                                      "n_valid_trials":9},
                       "start_m":8.0,"stop_m":1.5},f)
        with open(uncalibrated_long,"w") as f:
            json.dump({"schema":"payload_rl.lidar_rcb_session.v2",
                       "protocol":"marker_matched_v1",
                       "lateral_coordinate":"reference_normal_cartesian_v1",
                       "thresholds":{"wall_normal_condition_max":5.0},
                       "calibration":{"source":"provisional",
                                      "must_revalidate_at_site_b_4m_bridge":True},
                       "start_m":8.0,"stop_m":1.5},f)
        with open(old_coordinate_manifest,"w") as f:
            json.dump({"schema":"payload_rl.lidar_rcb_session.v2",
                       "protocol":"marker_matched_v1",
                       "start_m":8.0,"stop_m":1.5},f)
        with open(legacy_manifest,"w") as f:
            json.dump({"schema":"payload_rl.lidar_rcb_session.v1",
                       "start_m":4.0,"stop_m":1.5},f)
        # Duplicate positive UID and an empty condition must fail the official contract.
        write(stats,["trial_uid","condition","warmup","reason"],[
            {"trial_uid":"1","condition":"A","warmup":"0","reason":"lidar_stop_success"},
            {"trial_uid":"1","condition":"B","warmup":"0","reason":"lidar_stop_success"},
            {"trial_uid":"2","condition":"","warmup":"0","reason":"lidar_stop_success"}])
        write(events,["event","detail"],[])
        write(lidar,["trial_uid","fsm_state","valid","x","d_lat","ref_epoch","rms0","rms1"],[])
        comp_fields=["trial_uid","comparison_time_source",
                     "m_departure_line_valid","l_departure_line_valid",
                     "m_start_n","l_start_n","m_endpoint_n","l_endpoint_n",
                     "m_dlat_end","l_dlat_end",
                     "m_heading_error_deg","l_heading_error_deg","l_x_end"]
        write(comparison,comp_fields,[])
        p=subprocess.run([sys.executable,TOOL,"--manifest",manifest,
                          "--stats",stats,"--events",events,
                          "--lidar",lidar,"--comparison",comparison,
                          "--output",out,"--expected","2"])
        assert p.returncode != 0

        # 횟수/UID/조건이 완전해도 개별 integrity가 실패하면 공식 분석도 실패해야 한다.
        write(stats,["trial_uid","condition","warmup","reason"],[
            {"trial_uid":"1","condition":"A","warmup":"0","reason":"lidar_stop_success"},
            {"trial_uid":"2","condition":"B","warmup":"0","reason":"lidar_stop_success"},
            {"trial_uid":"3","condition":"C","warmup":"0","reason":"lidar_stop_success"}])
        write(comparison,comp_fields,[dict(
            trial_uid=str(uid),comparison_time_source="stats_motion_settle",
            m_departure_line_valid="1",l_departure_line_valid="1",
            m_start_n="2",l_start_n="2",
            m_endpoint_n="2",l_endpoint_n="2",m_dlat_end=".1",l_dlat_end="-.1",
            m_heading_error_deg="1",l_heading_error_deg="-1",l_x_end="1.5")
            for uid in (1,2,3)])
        p=subprocess.run([sys.executable,TOOL,"--manifest",manifest,
                          "--stats",stats,"--events",events,
                          "--lidar",lidar,"--comparison",comparison,
                          "--output",out,"--expected","3"])
        assert p.returncode != 0

        # 워밍업과 실패 후 재시도는 공식 성공 횟수/비교 UID 집합에서 제외한다.
        stats_fields=["trial_uid","condition","warmup","reason",
                      "lidar_stop_command_x","lidar_final_x",
                      "lidar_final_dlat","lidar_heading_error_deg"]
        write(stats,stats_fields,[
            {"trial_uid":"10","condition":"A","warmup":"1",
             "reason":"lidar_stop_success"},
            {"trial_uid":"11","condition":"A","warmup":"0",
             "reason":"lidar_timeout"},
            {"trial_uid":"1","condition":"A","warmup":"0",
             "reason":"lidar_stop_success","lidar_stop_command_x":"1.7",
             "lidar_final_x":"1.5","lidar_final_dlat":"0.02",
             "lidar_heading_error_deg":"1.0"}])
        write(stats_more,stats_fields,[
            {"trial_uid":str(uid),"condition":cond,"warmup":"0",
             "reason":"lidar_stop_success","lidar_stop_command_x":"1.7",
             "lidar_final_x":"1.5","lidar_final_dlat":"0.02",
             "lidar_heading_error_deg":"1.0"}
            for uid,cond in ((2,"B"),(3,"C"))])
        write(events,["event","detail"],[
            {"event":"SS_TWIST_STOP","detail":"uid=1 zero=1"}])
        write(events_more,["event","detail"],[
            {"event":"SS_TWIST_STOP","detail":f"uid={uid} zero=1"}
            for uid in (2,3)])
        lidar_rows=[]
        for uid in (1,2,3):
            for x in (4.0,3.6,3.2,2.8,2.4,2.0,1.6,1.5):
                lidar_rows.append({"trial_uid":str(uid),"fsm_state":"SS_FORWARD",
                                   "valid":"1","x":str(x),"d_lat":"0.02",
                                   "ref_epoch":"7","rms0":"0.01","rms1":"0.01",
                                   "cond_diag":"1.02"})
        write(lidar,["trial_uid","fsm_state","valid","x","d_lat",
                     "ref_epoch","rms0","rms1","cond_diag"],lidar_rows)
        valid_comp=[dict(
            trial_uid=str(uid),comparison_time_source="stats_motion_settle",
            m_departure_line_valid="1",l_departure_line_valid="1",
            m_start_n="2",l_start_n="2",m_endpoint_n="2",l_endpoint_n="2",
            m_dlat_end=".02",l_dlat_end=".02",m_heading_error_deg="1",
            l_heading_error_deg="1",l_x_end="1.5") for uid in (1,2,3,10,11)]
        write(comparison,comp_fields,valid_comp)
        p=subprocess.run([sys.executable,TOOL,"--manifest",manifest,
                          "--stats",stats,stats_more,
                          "--events",events,events_more,
                          "--lidar",lidar,"--comparison",comparison,
                          "--output",out,"--expected","3"])
        assert p.returncode == 0
        with open(out,encoding="utf-8") as f: report=json.load(f)
        assert report["n"] == 3
        assert report["failed_attempt_count"] == 1
        assert report["failed_attempts"][0]["uid"] == 11

        # 이전 brake_v3 세션(v1)은 원본 보존 여부와 무관하게 공식 분석에서 거부한다.
        p=subprocess.run([sys.executable,TOOL,"--manifest",legacy_manifest,
                          "--stats",stats,stats_more,
                          "--events",events,events_more,"--lidar",lidar,
                          "--comparison",comparison,"--output",out,
                          "--expected","3"])
        assert p.returncode != 0

        # v2라도 비직교 벽 편향을 가진 옛 측면거리 d_lat 계약이면 공식 사용 금지.
        p=subprocess.run([sys.executable,TOOL,"--manifest",old_coordinate_manifest,
                          "--stats",stats,stats_more,
                          "--events",events,events_more,"--lidar",lidar,
                          "--output",out,"--expected","3"])
        assert p.returncode != 0

        # 8m 공식 분석은 Site-B 4m bridge 교정 완료 manifest가 없으면 거부한다.
        p=subprocess.run([sys.executable,TOOL,"--manifest",uncalibrated_long,
                          "--stats",stats,stats_more,
                          "--events",events,events_more,"--lidar",lidar,
                          "--output",out,"--expected","3"])
        assert p.returncode != 0

        # 8–9m 본시험은 마커 시야 밖이므로 v2 프로토콜/무결성만으로 판정한다.
        p=subprocess.run([sys.executable,TOOL,"--manifest",manifest_long,
                          "--stats",stats,stats_more,
                          "--events",events,events_more,"--lidar",lidar,
                          "--output",out,"--expected","3"])
        assert p.returncode == 0
        with open(out,encoding="utf-8") as f: report=json.load(f)
        assert report["comparison_required"] is False
        assert report["comparison_status"] == "not_applicable_long_range"
    print("PASS: official lidar UID contract")

if __name__=="__main__": main()
