#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH BABYAI_DONE_ACTIONS BABYAI_V2_SPLIT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
PY="${BABYAI_PYTHON:-$PWD/.venv-live/bin/python}"
[[ -x "$PY" ]] || { echo 'The completed v2 .venv-live is missing. Run this overlay in the same v2 project folder.'; exit 1; }
"$PY" -c 'import torch,numpy,minigrid,gymnasium,pygame;from importlib.metadata import version;assert version("minigrid")=="3.3.0" and version("gymnasium")=="1.4.0";print("Reuse official environment:",torch.__version__,version("minigrid"),version("gymnasium"))'
exec "$PY" -m v3.runner --stage "${1:-full}" --workers "${BABYAI_WORKERS:-4}" --scan "${BABYAI_GEOMETRY_SCAN:-24000}"
