#!/usr/bin/env python3
"""Export the 240 final V3/V4 checkpoint files from the completed ECS project.
Run this script from the original experiment root. No training, no expert calls.
"""
from pathlib import Path
import hashlib, json, zipfile, argparse
RUNS = {'runs/v3-geometry-train':36, 'runs/v3-aux-memory-train':69, 'runs/v4-full/train':135}
p=argparse.ArgumentParser(); p.add_argument('--root', default='.'); p.add_argument('--out', default='/root/babyai-v3-v4-checkpoints.zip'); a=p.parse_args()
root=Path(a.root).resolve(); output=Path(a.out).resolve(); files=[]
for rel,n in RUNS.items():
    run=root/rel; recs=sorted((run/'records').glob('*.json'))
    if len(recs)!=n: raise SystemExit(f'{rel}: expected {n} training records, found {len(recs)}')
    for rp in recs:
        rec=json.loads(rp.read_text()); cp=(run/rec['checkpoint']).resolve()
        if not cp.is_relative_to(run.resolve()) or not cp.is_file(): raise SystemExit(f'Missing or invalid checkpoint: {cp}')
        digest=hashlib.sha256(cp.read_bytes()).hexdigest()
        if digest != rec['checkpoint_sha256']: raise SystemExit(f'Hash mismatch: {cp}')
        files.append((cp,cp.relative_to(root).as_posix()))
assert len(files)==240 and len(set(n for _,n in files))==240
output.parent.mkdir(parents=True,exist_ok=True); temp=output.with_suffix('.zip.tmp')
with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for cp,rel in files: z.write(cp,rel)
    z.writestr('docs/V3_V4_CHECKPOINTS_SHA256.json', json.dumps({rel:hashlib.sha256(cp.read_bytes()).hexdigest() for cp,rel in files},indent=2)+'\n')
temp.replace(output); print(f'240/240 SHA-256 verified checkpoints: {output} ({output.stat().st_size/2**20:.1f} MiB)')
