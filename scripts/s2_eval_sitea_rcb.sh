#!/usr/bin/env bash
# Site-A 4m Marker 공식 RCB. 학습 데이터·checkpoint·GP B·결과 경로를 고정한다.
#
# 2026-08-20 갱신 — 08-19 산출물 감사 결과 반영:
#   B: GP θ̂_y = -0.04 유지. 부트스트랩 150회 중앙값 -0.040, 90% CI [-0.063, -0.015],
#      길이척도를 박스 규모로 묶은 재적합도 -0.035 로 일치해 결함 없음.
#   C: ckpt 교체. 구 sitea_h256_seed42_20260819 은 best val MSE 37.81 이 상수예측
#      기준선 34.79 보다 나빠 critic 이 학습되지 않은 상태였고(조건 C 무효), 분포 밖
#      상태에서 출력이 2.9 cm 튀어 bias 8.6 cm 를 만들었다. 새 ckpt 는 reward 를 -5.0
#      으로 클리핑(d_lateral_limit 4표본이 val MSE 의 89% 를 지배하던 문제)하고 구조적
#      상수 21차원만 제거해 상태 14차원을 유지한 채 재학습한 것이다. hidden 은 config
#      hidden_dim=128 과 일치시켰다.
#      고정무게에서는 상태가 보상과 무상관(hold-out R² 음수)이라 C 의 출력이 y≈+0.002
#      로 조건 A 에 가깝다 — 이는 예상된 결과이며 무게가 변하는 실험 2 에서 검증한다.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE="/home/cv_test/chamdog_ws/results/payload_rl_stationary"
BUFFER="$BASE/buffer_20260811_115432/buffer_filtered_pose_flip.npz"
CKPT="$BASE/offline_ckpts/sitea_state14_h128_20260820_131822_best.pt"
MANIFEST="$CKPT.manifest.json"
GP_JSON="$ROOT/results/payload_rl/model_select/sitea_gp_20260819.json"
SITEA_RCB_DIR="${SITEA_RCB_DIR:-$BASE/eval_sitea_4.0m_20260820_official}"
export ROS_DOMAIN_ID=123
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file:///home/cv_test/.cyclonedds.xml"

for path in "$BUFFER" "$CKPT" "$MANIFEST" "$GP_JSON"; do
  [ -f "$path" ] || { echo "필수 산출물이 없다: $path" >&2; exit 1; }
done

source /home/cv_test/torch_env/bin/activate
python "$ROOT/tools/verify_checkpoint_manifest.py" \
  --checkpoint "$CKPT" --manifest "$MANIFEST" --buffer "$BUFFER" \
  --seed 42 --hidden 128

python -c 'import hashlib,json,os,sys
p,expected=sys.argv[1:3]
m=json.load(open(p,encoding="utf-8"))
assert m.get("schema")=="payload_rl.gp_fit.v1"
assert m.get("n")==100 and len(m.get("inputs",[]))==1
src=m["inputs"][0]["path"]
h=hashlib.sha256(open(src,"rb").read()).hexdigest()
assert h==m["inputs"][0]["sha256"]==expected
assert abs(m["theta_hat"][1]-(-0.04))<1e-9
print("PASS Site-A GP evidence",h)' \
  "$GP_JSON" "70383bd1e9acc32568a329cf16681bf9b3eb1ef148354af7c056edc59dcbf2dd"

export EVAL_CKPT="$CKPT"
export EVAL_OFFSETS_B="[0.0, -0.04, 8.0]"

echo "[Site-A 공식 RCB] Marker 4m, warm-up 5 + 성공 슬롯 54"
echo "  결과: $SITEA_RCB_DIR"
echo "  B: $EVAL_OFFSETS_B"
echo "  C: $EVAL_CKPT"
echo "  rosbag: enabled (평가 시작 실패 시 이동 차단)"

if [ "${1:-}" = "--check" ]; then
  echo "READY=YES (artifact/provenance only; live ROS readiness는 현장에서 별도 확인)"
  exit 0
fi

exec bash "$ROOT/scripts/s2_eval_rcb.sh" "$@" \
  -p results_dir:="$SITEA_RCB_DIR" -p enable_rosbag:=true
