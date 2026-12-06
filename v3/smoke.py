"""Official integration sanity checks; old greedy evaluator vs new one."""
import argparse,json
from pathlib import Path
import torch
from v2.data import ROOT,sha
from v2.train import dump
from v3.evaluate import load,rollout,sequence

def run(out,cases):
    from v2.cloud_eval import runtime,inputs,code_hash
    from v2.sim import new_env,rollout as old_rollout
    rt=runtime();old=ROOT/'runs/live-full/replay_audit.json';a=json.loads(old.read_text());assert a['status']=='PASS' and a['plan']['complete'] and a['plan']['inputs']==inputs() and a['plan']['code_hash']==code_hash(),'v2 replay audit/code/data changed'
    assert a['results']['original']['passed']==5000 and all(x['status']=='PASS' for x in a['results'].values())
    spec=json.loads(Path(cases).read_text());torch.set_num_threads(1);checks=[]
    for rp in [ROOT/'runs/main-v2-curve/records/id-concat-none-f100-s0-random-std-h128.json',ROOT/'runs/main-v2-curve/records/id-film-joint-f100-s0-random-std-h128.json']:
        rec=json.loads(rp.read_text());m,v,r=load(rp.parent.parent/rec['checkpoint'],rp)
        for name in ('s6n3','s8n6'):
            e=new_env(name)
            try:
                tests=[(i,None) for i in spec['fresh'][name][:8]]+sequence(spec['sequence'][name][:8],'ABC')
                for seed,q in tests:
                    x=old_rollout(e,m,v,seed,'cpu',seq=q);y=rollout(e,m,v,seed,seq=q);assert x['actions']==y['actions'] and x['success']==y['success'] and abs(x['return']-y['return'])<1e-8,(name,seed)
                    checks.append({'tag':rec['tag'],'env':name,'seed':seed,'sequence':q is not None,'pass':True})
                # Exercise all new recovery branches in the genuine simulator.
                for mode in ('cycle','random_top2','cycle_random'):
                    seed,q=tests[-1];y=rollout(e,m,v,seed,seq=q,method=mode,p=.2);assert y['interventions']<=8;checks.append({'tag':rec['tag'],'env':name,'seed':seed,'method':mode,'pass':True})
            finally:e.close()
    # Check the newly trained recurrent smoke checkpoint if present.
    for rp in (ROOT/'runs/v3-smoke-train/records').glob('*.json'):
        r=json.loads(rp.read_text());m,v,_=load(rp.parent.parent/r['checkpoint'],rp);e=new_env('s6n3')
        try:
            for seed in spec['fresh']['s6n3'][:4]:rollout(e,m,v,seed);checks.append({'tag':r['tag'],'seed':seed,'pass':True})
        finally:e.close()
    dump(out,{'status':'PASS','checks':checks,'runtime':rt,'new_expert_calls':0});print('SMOKE PASS',len(checks),'checks',flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--cases',required=True);x=a.parse_args();run(x.out,x.cases)
