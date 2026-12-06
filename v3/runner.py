"""Resumable v3 cloud workflow. No changes to existing v1/v2 runs or frozen data."""
import argparse,json,os,subprocess,sys,time,traceback,zipfile
from pathlib import Path
from v2.data import ROOT,DATA,sha
from v2.train import dump

def pack():
    target=ROOT/'v3-followup-results.zip';tmp=target.with_suffix('.tmp')
    files=[p for p in (ROOT/'runs').glob('v3-*') if p.is_file()];files+= [f for p in (ROOT/'runs').glob('v3-*') if p.is_dir() for f in p.rglob('*') if f.is_file() and 'checkpoints' not in f.parts];files += [f for f in (ROOT/'v3').glob('*') if f.is_file()];files +=[ROOT/'run_followup.sh',ROOT/'START_V3_ZH.md']
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(set(files)):z.write(f,str(f.relative_to(ROOT)))
    tmp.replace(target);print('v3 results:',target,flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['full','smoke','replay','geometry','recovery','aux-memory'],default='full');a.add_argument('--workers',type=int,default=4);a.add_argument('--scan',type=int,default=24000);args=a.parse_args();assert 1<=args.workers<=8
    from v2.cloud_eval import runtime,inputs,code_hash
    rt=runtime();runs=ROOT/'runs';runs.mkdir(exist_ok=True);orig=runs/'live-full/replay_audit.json';aud=json.loads(orig.read_text());assert aud['status']=='PASS' and aud['plan']['complete'] and aud['plan']['inputs']==inputs() and aud['plan']['code_hash']==code_hash() and aud['results']['original']['passed']==5000,'Original official audit does not match frozen data/source; stop.'
    statuspath=runs/'v3-status.json';manifest=runs/'v3-manifest.json';spec={'code_hashes':{f.name:sha(f) for f in sorted((ROOT/'v3').glob('*')) if f.is_file()},'v2_code_hash':code_hash(),'data':inputs(),'runtime':rt,'prior_replay_sha256':sha(orig),'expert_calls_new':0}
    if manifest.exists():assert json.loads(manifest.read_text())==spec,'v3 sources/runtime changed; do not silently reuse run'
    else:dump(manifest,spec)
    statuses=json.loads(statuspath.read_text())['stages'] if statuspath.exists() else {}
    def update():
        required=['smoke','replay','geometry','recovery','aux-memory'];complete=all(statuses.get(k,{}).get('status')=='PASS' for k in required);dump(statuspath,{'status':'COMPLETE' if complete else 'PARTIAL','requested':args.stage,'stages':statuses,'new_expert_calls':0})
    def cmd(*a):subprocess.run([sys.executable,*map(str,a)],cwd=ROOT,check=True)
    def stage(name,fn):
        statuses[name]={'status':'RUNNING'};update();print('\n===== '+name+' =====',flush=True)
        try:fn();statuses[name]={'status':'PASS'};return True
        except Exception as ex:statuses[name]={'status':'FAILED','error':repr(ex),'traceback':traceback.format_exc()};print('STAGE FAILED',name,repr(ex),flush=True);return False
        finally:update();pack()
    cases=runs/'v3-cases.json';split=runs/'v3-geometry-split.json';replay=runs/'v3-geometry-replay.json'
    def smoke():
        if not cases.exists():cmd('-m','v3.evaluate','--kind','freeze','--out',cases)
        cmd('-m','v3.learn','--out',runs/'v3-smoke-train','--workers',1,'--smoke');cmd('-m','v3.smoke','--out',runs/'v3-smoke.json','--cases',cases)
    def failures():cmd('-m','v3.replay','--out',runs/'v3-failures','--cases',ROOT/'v3/failure_cases.json')
    def geometry():
        if not split.exists():cmd('-m','v3.geometry','--out',split,'--scan',args.scan)
        if not replay.exists():cmd('-c','from v3.geometry import audit;import sys;audit(sys.argv[1],sys.argv[2])',split,replay)
        ar=json.loads(replay.read_text());assert ar['status']=='PASS' and ar['split_sha256']==sha(split)
        cmd('-m','v3.learn','--out',runs/'v3-geometry-train','--split',split,'--workers',args.workers)
        cmd('-m','v3.evaluate','--kind','geometry','--out',runs/'v3-geometry-eval','--cases',cases,'--split',split,'--workers',args.workers)
    def recovery():cmd('-m','v3.evaluate','--kind','recovery','--out',runs/'v3-recovery-eval','--cases',cases,'--workers',args.workers)
    def aux():
        cmd('-m','v3.learn','--out',runs/'v3-aux-memory-train','--workers',args.workers);cmd('-m','v3.evaluate','--kind','aux-memory','--out',runs/'v3-aux-memory-eval','--cases',cases,'--workers',args.workers)
    ok=stage('smoke',smoke)
    if not ok:sys.exit(2)
    for name,fn in [('replay',failures),('geometry',geometry),('recovery',recovery),('aux-memory',aux)]:
        if args.stage in ('full',name):stage(name,fn)
    update();pack();print('Final v3 status:',statuspath.read_text(),flush=True)
    wanted=['smoke','replay','geometry','recovery','aux-memory'] if args.stage=='full' else ['smoke',args.stage]
    if not all(statuses.get(n,{}).get('status')=='PASS' for n in wanted):sys.exit(2)
if __name__=='__main__':main()
