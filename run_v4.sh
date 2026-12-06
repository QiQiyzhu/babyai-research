#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH BABYAI_DONE_ACTIONS BABYAI_V2_SPLIT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
PY="${BABYAI_PYTHON:-$PWD/.venv-live/bin/python}"
[[ -x "$PY" ]] || { echo 'Reuse the completed .venv-live from V3; do not reinstall.'; exit 1; }
"$PY" -c 'import torch,numpy,minigrid,gymnasium,pygame;from importlib.metadata import version;assert version("minigrid")=="3.3.0" and version("gymnasium")=="1.4.0";print("Official runtime:",torch.__version__,version("minigrid"),version("gymnasium"))'
# Prevent concurrent V4 writers to the same experiment directory.
command -v flock >/dev/null || { echo 'flock required (Ubuntu util-linux)'; exit 1; }
mkdir -p runs
exec flock -n runs/v4.lock "$PY" -m v4.runner --profile "${1:-core}" --workers "${BABYAI_WORKERS:-4}" --scan "${BABYAI_V4_SCAN:-24000}"
