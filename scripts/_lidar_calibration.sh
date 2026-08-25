#!/usr/bin/env bash
# LiDAR pilot/official launchers share one fail-closed mount-yaw source contract.

lidar_mount_yaw_for_start() {
  if [ "$#" -ne 2 ]; then
    echo "lidar_mount_yaw_for_start PROJECT_ROOT START_M" >&2
    return 2
  fi
  local project_root="$1" start_m="$2"
  local calibration="${LIDAR_CALIBRATION_MANIFEST:-}"
  local requested="${LIDAR_MOUNT_YAW_DEG:-}"
  if python3 -c 'import sys; raise SystemExit(0 if float(sys.argv[1])>=8 else 1)' "$start_m"; then
    if [ ! -f "$calibration" ]; then
      echo "8m 실행에는 LIDAR_CALIBRATION_MANIFEST(Site-B 4m bridge 결과)가 필요하다." >&2
      return 1
    fi
    PYTHONPATH="$project_root/tools" python3 - "$calibration" "$requested" <<'PY'
import sys
from make_lidar_session_manifest import _calibration

path, requested = sys.argv[1:]
record = _calibration(8.0, path, float(requested) if requested else None)
print(record["mount_yaw_deg"])
PY
  else
    printf '%s\n' "${requested:-23.4}"
  fi
}
