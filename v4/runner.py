"""Resumable v4: do not edit V2/V3 runs, no additional expert data."""
import argparse,json,sys,traceback,zipfile,platform
from pathlib import Path
from v2.data import ROOT,sha,DATA
from v2.train import dump
from v4 import train,evaluate,selfcheck


def pack(base,profile):
    target=ROOT/f'v4-{profile}-results.zip';tmp=target.with_suffix('.tmp')
    files=[f for f in base.rglob('*') if f.is_file() and 'checkpoints' not in f.parts and f.suffix not in ('.tmp','.pyc')]
    files+=[f for f in (ROOT/'v4').glob('*') if f.is_file() and f.suffix!='.pyc'];files += [ROOT/'run_v4.sh',ROOT/'START_V4_ZH.md',ROOT/'runs/v3-geometry-split.json',ROOT/'runs/v3-geometry-replay.json',ROOT/'runs/v3-manifest.json']
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(set(files)):z.write(f,str(f.relative_to(ROOT)))
    tmp.replace(target);print('V4 result archive:',target,flush=True)


def prior():
    from v2.cloud_eval import runtime,inputs,code_hash
    rt=runtime();runs=ROOT/'runs';old=json.loads((runs/'v3-status.json').read_text());assert old['status']=='COMPLETE','V3 must have completed first'
    vm=json.loads((runs/'v3-manifest.json').read_text());assert vm['data']==inputs() and vm['v2_code_hash']==code_hash(),'V2 data or code changed'
    for name in ('learn.py','geometry.py','evaluate.py'):
        assert sha(ROOT/'v3'/name)==vm['code_hashes'][name],f'V3 dependency changed: {name}'
    orig=runs/'live-full/replay_audit.json';ar=json.loads(orig.read_text());assert ar['status']=='PASS' and ar['plan']['complete'] and sha(orig)==vm['prior_replay_sha256']
    split=runs/'v3-geometry-split.json';sr=json.loads(split.read_text());assert sr['source_hashes']==inputs() and sr['formal_geometry_disjoint']
    replay=runs/'v3-geometry-replay.json';rr=json.loads(replay.read_text());assert rr['status']=='PASS' and rr['split_sha256']==sha(split) and rr['counts']['preserve']==len(sr['train_order'])==rr['counts']['remap_then_joint'];evaluate.audit_split(sr)
    return split,{'runtime':rt,'data':inputs(),'v2_code_hash':code_hash(),'v3_manifest_sha256':sha(runs/'v3-manifest.json'),'strict_split_sha256':sha(split),'strict_replay_sha256':sha(replay),'v4_code':{p.name:sha(p) for p in sorted((ROOT/'v4').glob('*.py'))},'new_expert_calls':0}


def main():
    a=argparse.ArgumentParser();a.add_argument('--profile',choices=['smoke','core','full'],default='core');a.add_argument('--workers',type=int,default=4);a.add_argument('--scan',type=int,default=24000);args=a.parse_args();assert 1<=args.workers<=8
    split,spec=prior();base=ROOT/'runs'/f'v4-{args.profile}';base.mkdir(exist_ok=True);manifest=base/'manifest.json';spec.update(profile=args.profile,scan=args.scan)
    if manifest.exists():assert json.loads(manifest.read_text())==spec,'V4 manifest changed; keep previous run intact'
    else:dump(manifest,spec)
    status=base/'status.json';stages={};want=['selfcheck','smoke'] if args.profile=='smoke' else ['selfcheck','smoke','freeze','train','evaluate']
    def update():dump(status,{'status':'COMPLETE' if all(stages.get(s,{}).get('status')=='PASS' for s in want) else 'PARTIAL','profile':args.profile,'stages':stages,'new_expert_calls':0})
    def stage(name,fn):
        stages[name]={'status':'RUNNING'};update();print('\n===== V4 '+name+' =====',flush=True)
        try:fn();stages[name]={'status':'PASS'}
        except Exception as ex:stages[name]={'status':'FAILED','error':repr(ex),'traceback':traceback.format_exc()};print('V4 FAILED',name,repr(ex),flush=True);raise
        finally:update()
    def check():r=selfcheck.run();dump(base/'selfcheck.json',r);print(r,flush=True)
    def smoke():
        b=base/'smoke';b.mkdir(exist_ok=True);cases=b/'cases.json'
        if not cases.exists():evaluate.freeze(cases,split,smoke=True)
        train.run(b/'train',split,'smoke',min(2,args.workers));evaluate.run(b/'train',b/'eval',cases,split,min(2,args.workers),smoke=True)
    def freeze():
        if not (base/'cases.json').exists():evaluate.freeze(base/'cases.json',split,args.scan)
        else:assert json.loads((base/'cases.json').read_text())['strict_split_sha']==sha(split)
    try:
        stage('selfcheck',check);stage('smoke',smoke)
        if args.profile!='smoke':
            stage('freeze',freeze);stage('train',lambda:train.run(base/'train',split,args.profile,args.workers));stage('evaluate',lambda:evaluate.run(base/'train',base/'eval',base/'cases.json',split,args.workers))
    finally:pack(base,args.profile);print('Final v4 status:',status.read_text(),flush=True)
if __name__=='__main__':main()
