#!/usr/bin/env bash
# User-run launcher for an actual ECS machine; no background process started by this file.
set -Eeuo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
PROFILE="${1:-full}"
WORKERS="${BABYAI_WORKERS:-4}"
if [[ "$PROFILE" != full && "$PROFILE" != core && "$PROFILE" != smoke && "$PROFILE" != geometry ]]; then echo 'Usage: bash run_real_experiments.sh [smoke|core|full|geometry]'; exit 1; fi
unset PYTHONPATH BABYAI_DONE_ACTIONS BABYAI_V2_SPLIT
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
mkdir -p runs
is_ready(){ "$1" -c 'import torch,numpy,gymnasium,minigrid; from importlib.metadata import version; assert version("gymnasium")=="1.4.0" and version("minigrid")=="3.3.0"; print("Runtime OK:",torch.__version__,numpy.__version__,version("gymnasium"),version("minigrid"))' ; }
PY="${BABYAI_PYTHON:-}"
if [[ -n "$PY" ]]; then
  is_ready "$PY" || { echo 'BABYAI_PYTHON does not have the pinned official runtime. Use a different interpreter or unset BABYAI_PYTHON.'; exit 1; }
else
  for candidate in "$ROOT/.venv-live/bin/python" "$ROOT/.venv/bin/python" /root/projects/babyai/.venv/bin/python "$(command -v python3 || true)"; do
    [[ -x "$candidate" ]] || continue
    if is_ready "$candidate" 2>/dev/null; then PY="$candidate"; break; fi
  done
fi
if [[ -z "$PY" ]]; then
  echo 'Creating independent .venv-live; no changes to the original project environment.'
  python3 -m venv .venv-live || { echo 'If venv is missing, run apt-get update && apt-get install -y python3-venv, then retry.'; exit 1; }
  PY="$ROOT/.venv-live/bin/python"
  if ! "$PY" -c 'import torch' >/dev/null 2>&1; then
    "$PY" -m pip install --retries 2 --timeout 45 torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
  fi
  if ! "$PY" -m pip install --retries 2 --timeout 45 numpy==2.3.5 gymnasium==1.4.0 minigrid==3.3.0 pygame-ce==2.5.8; then
    "$PY" -m pip install --retries 2 --timeout 45 -i https://mirrors.aliyun.com/pypi/simple/ numpy==2.3.5 gymnasium==1.4.0 minigrid==3.3.0 pygame-ce==2.5.8
  fi
  is_ready "$PY"
fi
printf 'Interpreter: %s\nWorkers: %s\nProfile: %s\n' "$PY" "$WORKERS" "$PROFILE"
"$PY" -m pip freeze > runs/live-runtime-freeze.txt
if [[ "$PROFILE" == geometry ]]; then
  # This is stricter than the original course split. Failure is an explicit
  # feasibility result. Never silently substitute seed-disjoint for geometry-disjoint.
  SPLIT=data/main-v2-geometry-live.json
  AUDIT=runs/live-geometry-replay.json
  [[ -f "$SPLIT" ]] || "$PY" -m v2.sim prepare --out "$SPLIT"
  [[ -f "$AUDIT" ]] || "$PY" -m v2.sim replay --split "$SPLIT" --out "$AUDIT"
  "$PY" -m v2.train --run main-v2-geometry-live --protocol preserve --split "$SPLIT" --fractions 20 35 50 65 100 --workers "$WORKERS"
  for mode in ood seen sequence pair branches; do
    DEST="runs/live-geometry-$mode"
    if [[ -f "$DEST/complete.json" ]]; then continue; fi
    if [[ -d "$DEST" ]]; then mv "$DEST" "$DEST.incomplete.$(date +%s)"; fi
    "$PY" -m v2.sim eval --run runs/main-v2-geometry-live --mode "$mode" --split "$SPLIT" --replay-audit "$AUDIT" --out "$DEST" --fractions 20 50 100
  done
  echo 'Strict geometry research stage complete.'
  exit 0
fi
OUT="runs/live-$PROFILE"
# Package partial results even if an optional integration job failed. Existing
# per-checkpoint output is retained and verified on rerun.
pack(){
  "$PY" - "$OUT" <<'PY'
import sys, zipfile
from pathlib import Path
p=Path(sys.argv[1]);target=Path(p.name+'-results.zip');tmp=target.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted(p.rglob('*')):
        if f.is_file():z.write(f,str(f))
    freeze=Path('runs/live-runtime-freeze.txt')
    if freeze.exists():z.write(freeze,str(freeze))
tmp.replace(target);print('Result archive:',target.resolve())
PY
}
trap 'rc=$?; pack || true; exit "$rc"' EXIT
if [[ "$PROFILE" != smoke ]]; then
  echo 'First run official simulator smoke test (small fixed subset).'
  set +e
  "$PY" -m v2.cloud_eval --profile smoke --out runs/live-smoke --workers "$WORKERS"
  SMOKE_RC=$?
  set -e
  if [[ "$SMOKE_RC" != 0 ]]; then echo "Smoke had failures ($SMOKE_RC); see runs/live-smoke. Full run still requires a fresh original replay PASS and blocks invalid augmented checkpoints."; fi
fi
"$PY" -m v2.cloud_eval --profile "$PROFILE" --out "$OUT" --workers "$WORKERS"
