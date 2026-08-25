#!/usr/bin/env bash
# 실제 이동: held-out 참외 4하중 × A/P/O/C × 10 block = 160 valid trials.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCHEDULE="${MELON_SCHEDULE:-$ROOT/experiments/melon_202608/generated/validation_schedule.csv}"
REGISTRY="${MELON_REGISTRY:-$ROOT/experiments/melon_202608/melons.json}"
: "${G2_REPORT:?G2_REPORT=<g2_report.json> 필요}"
: "${MELON_MODELS:?MELON_MODELS=<melon_models.json> 필요}"
: "${EVAL_CKPT:?EVAL_CKPT=<seed42_best.pt> 필요}"
for f in "$SCHEDULE" "$REGISTRY" "$G2_REPORT" "$MELON_MODELS" "$EVAL_CKPT" "$EVAL_CKPT.manifest.json"; do
  [ -f "$f" ] || { echo "필수 파일 없음: $f" >&2; exit 1; }
done

AUDIT="$(python3 - "$SCHEDULE" "$G2_REPORT" "$MELON_MODELS" "$REGISTRY" <<'PY'
import csv, hashlib, json, sys
sched,g2,models,registry=sys.argv[1:]
rows=list(csv.DictReader(open(sched, encoding='utf-8')))
assert len(rows)==160
assert {c:sum(r['condition']==c for r in rows) for c in 'APOC'}==dict.fromkeys('APOC',40)
assert all(sum(r['condition']==c for r in rows if r['load_id']==load)==10
           for load in {r['load_id'] for r in rows} for c in 'APOC')
assert json.load(open(g2, encoding='utf-8')).get('passed') is True, 'G2 gate is not PASS'
m=json.load(open(models, encoding='utf-8'))
rh=hashlib.sha256(open(registry,'rb').read()).hexdigest()
assert m['manifest']['registry_sha256']==rh, 'model/registry hash mismatch'
print(','.join(r['condition'] for r in rows))
PY
)" || { echo "참외 평가 사전감사 실패" >&2; exit 1; }

STAMP="$(date +%Y%m%d_%H%M%S)"
SESSION_DIR="$ROOT/results/payload_rl/eval_melon_$STAMP"
mkdir -p "$SESSION_DIR"
cp "$SCHEDULE" "$SESSION_DIR/validation_schedule.csv"
cp "$REGISTRY" "$SESSION_DIR/melons.json"
cp "$MELON_MODELS" "$SESSION_DIR/melon_models.json"
python3 - "$SESSION_DIR/session_manifest.json" "$SCHEDULE" "$REGISTRY" "$G2_REPORT" "$MELON_MODELS" "$EVAL_CKPT" <<'PY'
import hashlib,json,sys,time
out,*paths=sys.argv[1:]
def entry(p): return {'path':p,'sha256':hashlib.sha256(open(p,'rb').read()).hexdigest()}
json.dump({'schema':'payload_rl.melon_eval.v1','created_unix':time.time(),
           'frozen':True,'trials':160,
           'schedule':entry(paths[0]),'registry':entry(paths[1]),'g2':entry(paths[2]),
           'models':entry(paths[3]),'checkpoint':entry(paths[4])},open(out,'w'),indent=2)
PY

set +u
source /home/cv_test/torch_env/bin/activate
source /home/cv_test/chamdog_ws/install/setup.bash
set -u
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"
CFG="$(ros2 pkg prefix payload_rl)/share/payload_rl/config/sac_stationary_config.yaml"

echo "[실제 이동] 참외 공식 검증 160 valid trials"
echo "별도 터미널: ros2 run payload_rl set_melon_load --schedule $SCHEDULE"
echo "하중 segment 시작 때 번호 또는 kg를 한 번 입력; 같은 20 trial 동안 재입력 불필요"
echo "session=$SESSION_DIR"
exec ros2 run payload_rl sac_calibrator --ros-args --params-file "$CFG" \
  -p mode:=stationary -p eval_mode:=true -p resume:=true -p auto_continue:=false \
  -p eval_ckpt_path:="$EVAL_CKPT" -p ss_melon_model_path:="$MELON_MODELS" \
  -p ss_melon_schedule_path:="$SCHEDULE" \
  -p ss_melon_baseline_kg:=9.0 -p ss_eval_schedule:="$AUDIT" \
  -p ss_n_trials:=220 -p ss_warmup_trials:=0 -p ss_reset_offset_each_trial:=true
