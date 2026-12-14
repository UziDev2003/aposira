#!/usr/bin/env bash
set -euo pipefail

service_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$service_dir/../.." && pwd)"
data_dir="${APOSIRA_DATA_DIR:-/workspace/aposira-vision-data}"
venv="${APOSIRA_VENV:-$data_dir/venv}"
port="${APOSIRA_PORT:-8000}"
python_base="${APOSIRA_PYTHON:-python3}"

: "${API_KEYS:?Set API_KEYS to a Vision key and organization, formatted key:organization}"
: "${CORS_ORIGINS:?Set CORS_ORIGINS to the independently hosted dashboard origin}"
export CORS_ORIGINS
unset VISION_FRONTEND_DIR
export AUTH_ENABLED=true VISION_ALLOW_LOCAL_FILES=false
export AUTO_CREATE_SCHEMA="${AUTO_CREATE_SCHEMA:-true}"
export VISION_DEVICE="${VISION_DEVICE:-cuda}"
export VISION_MODEL_PATH="${VISION_MODEL_PATH:-$data_dir/weights/yolo26m.pt}"
export VISION_POSE_WEIGHTS_DIR="${VISION_POSE_WEIGHTS_DIR:-$data_dir/weights}"
export VISION_POSE_MODEL="${VISION_POSE_MODEL:-yolo26s-pose.pt}"
export DATABASE_URL="${DATABASE_URL:-sqlite:///$data_dir/vision.db}"
export PYTHONPATH="$service_dir:$project_dir"
export PYTHONUNBUFFERED=1
# Use one predictor per camera by default. Sharing is optional because
# a busy GPU queue can drop the hand observations needed by transfer rules.
export VISION_BATCH_INFERENCE="${VISION_BATCH_INFERENCE:-0}"
if [[ -n "${VISION_CPU_THREADS:-}" ]]; then
    export OMP_NUM_THREADS="$VISION_CPU_THREADS"
    export OPENBLAS_NUM_THREADS="$VISION_CPU_THREADS"
    export MKL_NUM_THREADS="$VISION_CPU_THREADS"
fi
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$data_dir/ultralytics}"
# SQLite WAL requires a local filesystem with shared memory support.
case "$(stat -f -c %T "$data_dir" 2>/dev/null || true)" in
  overlayfs|ext2/ext3|xfs|btrfs|tmpfs) export VISION_SQLITE_WAL="${VISION_SQLITE_WAL:-1}" ;;
esac
export VISION_UPLOAD_DIR="${VISION_UPLOAD_DIR:-$data_dir/uploads}"
export VISION_SNAPSHOT_DIR="${VISION_SNAPSHOT_DIR:-$data_dir/snapshots}"
# FFmpeg probes can serialize across camera opens. Keep the initial probe
# short so later cameras join before brief shelf interactions are over.
export OPENCV_FFMPEG_CAPTURE_OPTIONS="${OPENCV_FFMPEG_CAPTURE_OPTIONS:-rtsp_transport;tcp|analyzeduration;200000|probesize;32768}"

mkdir -p "$data_dir" "$YOLO_CONFIG_DIR" "$VISION_UPLOAD_DIR" "$VISION_SNAPSHOT_DIR"
mkdir -p "$data_dir/weights" "$VISION_POSE_WEIGHTS_DIR"
cd "$service_dir"

# Reuse the CUDA image's PyTorch packages instead of downloading a new runtime.
"$python_base" - "$VISION_DEVICE" <<'PY'
import sys
import torch
if sys.argv[1] == "cuda" and not torch.cuda.is_available():
    sys.exit("CUDA is unavailable. Choose a GPU Pod image with working PyTorch and CUDA.")
PY

if [[ ! -x "$venv/bin/python" ]]; then
    "$python_base" -m venv --system-site-packages "$venv"
fi
python_vision="$venv/bin/python"
constraints="$venv/vision-torch-constraints.txt"
"$python_base" - <<'PY' > "$constraints"
from importlib.metadata import PackageNotFoundError, version
for name in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
PY
signature="$(cat requirements.txt requirements-gpu.txt "$constraints" | sha256sum | cut -d ' ' -f 1)"
stamp="$venv/.aposira-vision-dependencies"
if [[ "${APOSIRA_INSTALL:-1}" != 0 && "$(cat "$stamp" 2>/dev/null || true)" != "$signature" ]]; then
    echo "[vision] Installing Vision API and inference dependencies using the Pod PyTorch runtime."
    "$python_vision" -m pip install --disable-pip-version-check --prefer-binary \
        -r requirements.txt -r requirements-gpu.txt -c "$constraints"
    printf '%s\n' "$signature" > "$stamp"
fi

"$python_vision" tools/prepare_weights.py
"$python_vision" - <<'PY'
import cv2
import torchvision
import ultralytics
from app.main import app
print("[vision] API and inference imports are ready.")
PY

echo "[vision] Starting API on HTTP port $port"
exec "$python_vision" -m uvicorn app.main:app --host 0.0.0.0 --port "$port" --workers 1
