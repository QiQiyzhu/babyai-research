"""Run and resume genuine MiniGrid evaluations on an official installed runtime.
No fallback simulator, no expert generation, no synthetic success values.
"""
from __future__ import annotations
import argparse, concurrent.futures as cf, hashlib, importlib.metadata as md, json, multiprocessing as mp, os, platform, statistics, sys, time, traceback
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from .data import ROOT,DATA,read,episode_map,pair,HOLDOUT,ALL,maps,sha
from .train import dump

RUNS=['main-v2-pilot','main-v2-curve','main-v2-ablation','main-v2-diverse','main-v2-identity','main-v2-holdout20','main-v2-holdout100']
CORE=set(RUNS[:2]); ENVIRONMENTS=('s6n3','s7n4','s8n6');EXTRA=('s6n4','s7n3','s8n3')

def runtime():
    # Require genuine installed distributions. Never load runtime_source shims.
    import gymnasium as gym, minigrid
    from .sim import new_env,reset
    info={'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,'gymnasium':md.version('gymnasium'),'minigrid':md.version('minigrid'),'minigrid_path':str(Path(minigrid.__file__).resolve()),'gymnasium_path':str(Path(gym.__file__).resolve()),'device':'cpu','expert_calls':0}
    assert info['gymnasium']=='1.4.0' and info['minigrid']=='3.3.0',f'Use the frozen simulator versions, got {info}'
    assert 'runtime_source' not in info['minigrid_path'] and 'runtime_source' not in info['gymnasium_path']
    for name in ENVIRONMENTS+EXTRA:
        e=new_env(name);obs=reset(e,912345);assert obs['image'].shape==(7,7,3);e.close()
    # These are actual official environments; no fake registration.
    for eid in ('BabyAI-PutNextLocalS6N4-v0','BabyAI-UnlockLocalDist-v0'):
        e=gym.make(eid,disable_env_checker=True);obs=reset(e,912345);assert obs['image'].shape==(7,7,3);e.close()
    return info

def code_hash():
    return hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'v2').glob('*.py')))).hexdigest()

def inputs():
    return {p.name:sha(p) for p in DATA.glob('*') if p.is_file()}

def audit(out,profile,info):
    from .sim import new_env,replay_one
    p,t,s=read();e=new_env('s6n3');train=list(s['train_order']);orig=[(p,episode_map(p),list(map(int,p['ep_seeds']))),(t,episode_map(t),list(map(int,t['ep_seeds'])))];ep=orig[0][1]
    if profile=='smoke':
        orig=[(x,y,z[:20]) for x,y,z in orig];train=train[:20]
    plan={'complete':profile!='smoke','runtime':info,'inputs':inputs(),'code_hash':code_hash()}
    dest=out/'replay_audit.json'
    if dest.exists():
        v=json.loads(dest.read_text());assert v['plan']==plan,'Audit inputs changed; use a new --out';return v
    results={}
    def check(name,items):
        successes=0;failures=[];n=0
        for data,seed,sl,m,cp,tp,mirror in items:
            n+=1
            try:replay_one(e,seed,data,sl,m,cp,tp,mirror);successes+=1
            except Exception as ex:
                failures.append({'seed':int(seed),'error':repr(ex),'traceback':traceback.format_exc(limit=3)})
                if len(failures)>=20:break
            if n%500==0:print(f'[audit {name}] checked {n}, passed {successes}',flush=True)
        results[name]={'checked':n,'passed':successes,'failures':failures,'status':'PASS' if n>0 and not failures else 'FAIL'}
        print('[audit]',name,results[name]['status'],n,flush=True)
    check('original',((d,i,em[i][0],em[i][1],np.arange(6),np.arange(3),False) for d,em,seeds in orig for i in seeds))
    if results['original']['status']=='PASS':
        for mode in ('space','color','type','semantic','joint','remap'):
            def generate(mode=mode):
                rng=np.random.default_rng(3201)
                for i in train:
                    sl,m=ep[i]
                    if mode=='remap':
                        if pair(m) not in HOLDOUT:continue
                        cp,tp=maps(np.random.default_rng(83100+i),m,True,True,ALL-HOLDOUT)
                    else:cp,tp=maps(rng,m,mode in ('color','semantic','joint'),mode in ('type','semantic','joint'))
                    yield p,i,sl,m,cp,tp,mode in ('space','joint')
            check(mode,generate())
    e.close();v={'plan':plan,'results':results,'status':'PASS' if all(x['status']=='PASS' for x in results.values()) and len(results)==7 else 'FAIL','new_expert_calls':0};dump(dest,v);return v

def ok_record(r,a):
    names=['original'];aug=r['augmentation'];
    if aug!='none':names.append(aug)
    if r['protocol']=='preserve':names.append('remap')
    return all(a['results'].get(n,{}).get('status')=='PASS' for n in names)

def freeze(out,profile):
    from .sim import new_env,reset,goal_pairs,key_layout
    path=out/'cases.json';n=12 if profile=='smoke' else 300
    if path.exists():
        v=json.loads(path.read_text());assert v['profile']==profile and v['n']==n and v['inputs']==inputs() and v['code_hash']==code_hash();return v
    p,t,s=read();forbidden=set(map(int,p['ep_seeds']))|set(map(int,t['ep_seeds']));train_geom=set();e=new_env('s6n3')
    if profile=='core':
        e.close();standard=list(range(1000000,1000000+n));assert not set(standard)&(set(s['train_seeds'])|set(s['val_seeds']))
        v={'profile':profile,'n':n,'standard':standard,'inputs':inputs(),'code_hash':code_hash(),'protocol':'original seed-separated course protocol','new_expert_calls':0};dump(path,v);return v
    # Original seed-separated training distribution; geometry novelty is recorded,
    # not silently asserted. This is different from the optional strict split.
    if profile!='smoke':
        for seed in s['train_seeds']:reset(e,seed);train_geom.add(key_layout(e.unwrapped))
    ood=[];counts=Counter();per=n//3
    for seed in range(4200000,4300000):
        obs=reset(e,seed);q=pair(obs['mission']);u=e.unwrapped
        if q not in HOLDOUT or counts[q]>=per or goal_pairs(u)[q]!=1:continue
        c=sorted(x for x,k in goal_pairs(u).items() if k==1 and x not in HOLDOUT)
        if not c:continue
        h=key_layout(u);other=c[int(np.random.default_rng(seed+11).integers(len(c)))];counts[q]+=1
        ood.append({'seed':seed,'target':list(q),'seen_target':list(other),'geometry_novel':h not in train_geom,'geometry':h})
        if len(ood)==n:break
    assert len(ood)==n,counts;e.close()
    seq={};pairs=[]
    for name,start in [('s6n3',5200000),('s8n6',6200000)]:
        e=new_env(name);seq[name]=[]
        for seed in range(start,start+100000):
            reset(e,seed);c=sorted(q for q,k in goal_pairs(e.unwrapped).items() if k==1)
            if len(c)<3:continue
            np.random.default_rng(seed+19).shuffle(c);seq[name].append({'seed':seed,'targets':[list(x) for x in c[:3]],'geometry':key_layout(e.unwrapped)})
            if len(seq[name])==n:break
        assert len(seq[name])==n;e.close()
    e=new_env('s6n3');cnt=Counter()
    import itertools
    for seed in range(7200000,7300000):
        reset(e,seed);c=sorted(q for q,k in goal_pairs(e.unwrapped).items() if k==1)
        pp=[]
        for a,b in itertools.combinations(c,2):
            group='same_color' if a[0]==b[0] else 'same_type' if a[1]==b[1] else 'both_different'
            if cnt[group]<per:pp.append((a,b,group))
        if not pp:continue
        a,b,g=pp[int(np.random.default_rng(seed+19).integers(len(pp)))];cnt[g]+=1;pairs.append({'seed':seed,'targets':[list(a),list(b)],'group':g})
        if len(pairs)==n:break
    assert len(pairs)==n,cnt;e.close()
    standard=list(range(1000000,1000000+n));fresh=list(range(9100000,9100000+n));hybrid=list(range(8100000,8100000+n))
    assert not set(fresh+hybrid+[x['seed'] for x in ood+pairs+seq['s6n3']+seq['s8n6']])&forbidden
    assert not set(standard)&(set(s['train_seeds'])|set(s['val_seeds']))
    v={'profile':profile,'n':n,'standard':standard,'fresh':fresh,'ood_geometry_novel_count':sum(x['geometry_novel'] for x in ood) if profile!='smoke' else None,'ood_unique_geometry_count':len({x['geometry'] for x in ood}),'ood':ood,'sequence':seq,'pairs':pairs,'hybrid':hybrid,'inputs':inputs(),'code_hash':code_hash(),'protocol':'seed-disjoint, screened OOD separate from natural; geometry_novel recorded but NOT a strict geometry split','new_expert_calls':0};dump(path,v);return v

def make_jobs(out,a,cases,profile):
    jobs=[];blocked=[]
    for run in RUNS:
        for rp in sorted((ROOT/'runs'/run/'records').glob('*.json')):
            r=json.loads(rp.read_text());f=r['fraction'];core=run in CORE
            if profile=='smoke' and not(core and f==20 and r['seed']==0):continue
            if profile=='core' and not core:continue
            if not ok_record(r,a):blocked.append({'run':run,'tag':r['tag'],'reason':'replay validation failed'});continue
            def add(env,mode,intervention='none'):
                jobs.append({'record':str(rp.relative_to(ROOT)),'tag':r['tag'],'run':run,'env':env,'mode':mode,'intervention':intervention,'out':str(out),'casefile':str(out/'cases.json'),'profile':profile,'checkpoint_sha256':r['checkpoint_sha256']})
            for env in ENVIRONMENTS:add(env,'standard')
            if profile=='core':continue
            if core and f in (20,50,100):
                for env in EXTRA:add(env,'standard')
                for env in ('s6n3','s8n6'):add(env,'sequence')
            if core and f in (20,100):
                add('s6n3','pair')
                if r['variant']=='film':add('s6n3','branches')
            if r['protocol'] in ('strict','preserve'):
                add('s6n3','ood');add('s6n3','seen')
            if core and (f==100 or profile=='smoke'):
                add('s6n3','fresh')
                for task in ('pickup','pickup_then_goto','putnext','unlock'):add('s6n3',task)
                add('s6n3','sequence','cycle');add('s6n3','sequence','random:0.05')
    def priority(j):
        if j['mode']=='standard' and j['env'] in ENVIRONMENTS:return (0 if j['run'] in CORE else 1,ENVIRONMENTS.index(j['env']))
        if j['mode'] in ('ood','seen'):return (2,0)
        if j['mode']=='standard':return (3,0)
        if j['mode']=='sequence' and j['intervention']=='none':return (4,0)
        if j['mode'] in ('pair','branches','fresh'):return (5,0)
        return (6,0)
    jobs.sort(key=priority)
    return jobs,blocked

def job_key(j):return hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24]

def worker(j):
    from .sim import new_env,rollout
    from .model import Model
    from .hybrid import rollout_hybrid
    import gymnasium as gym
    torch.set_num_threads(1)
    out=Path(j['out']);key=job_key(j);rp=ROOT/j['record'];r=json.loads(rp.read_text());cp=rp.parent.parent/r['checkpoint'];assert sha(cp)==j['checkpoint_sha256']
    dest=out/'jobs'/key;dest.mkdir(parents=True,exist_ok=True);mf=dest/'summary.json';raw=dest/'episodes.jsonl'
    if mf.exists():
        s=json.loads(mf.read_text());assert s['job']==j and raw.exists() and sha(raw)==s['raw_sha256'];return s
    ck=torch.load(cp,map_location='cpu',weights_only=True);m=Model(**ck['model_config']);m.load_state_dict(ck['state_dict']);m.eval();v=ck['vocab'];spec=json.loads(Path(j['casefile']).read_text());mode=j['mode'];rows=[];e=None
    try:
        if mode in ('putnext','unlock'):
            e=gym.make('BabyAI-PutNextLocalS6N4-v0' if mode=='putnext' else 'BabyAI-UnlockLocalDist-v0',disable_env_checker=True)
        else:e=new_env(j['env'])
        def go(seed,label,goal=None,seq=None,pg=None,head=None):
            assert seed not in r['train_seeds'] and seed not in r['val_seeds'];x=rollout(e,m,v,seed,'cpu',goal=goal,seq=seq,intervention=j['intervention'],pair_goals=pg,head_goal=head);x['case']=label;rows.append(x)
        if mode in ('standard','fresh'):
            for seed in spec[mode]:go(seed,mode)
        elif mode in ('ood','seen'):
            for x in spec['ood']:
                go(x['seed'],mode,goal=tuple(x['target' if mode=='ood' else 'seen_target']));rows[-1]['geometry_novel']=x['geometry_novel']
        elif mode=='sequence':
            for x in spec['sequence'][j['env']]:
                a,b,c=map(tuple,x['targets']);mapping={'A':a,'B':b,'C':c}
                for order in ('AB','BA','ABC'):go(x['seed'],order,seq=[mapping[k] for k in order])
        elif mode in ('pair','branches'):
            for x in spec['pairs']:
                a,b=map(tuple,x['targets'])
                for lab,vg,hg in ([('A',a,None),('B',b,None)] if mode=='pair' else [('AA',a,a),('BB',b,b),('AB',a,b),('BA',b,a)]):
                    go(x['seed'],lab,goal=vg,pg=(a,b),head=hg);rows[-1]['group']=x['group'];rows[-1]['goal_a']=list(a);rows[-1]['goal_b']=list(b)
        elif mode in ('pickup','pickup_then_goto'):
            for x in spec['sequence']['s6n3']:
                y=rollout_hybrid(e,m,v,x['seed'],'cpu',mode,x['targets'][:1 if mode=='pickup' else 2]);y['case']=mode;rows.append(y)
        elif mode in ('putnext','unlock'):
            for seed in spec['hybrid']:
                y=rollout_hybrid(e,m,v,seed,'cpu',mode);y['case']=mode;rows.append(y)
        else:raise ValueError(mode)
    finally:
        if e:e.close()
    assert rows and all(x['seed'] not in r['train_seeds'] and x['seed'] not in r['val_seeds'] for x in rows)
    expected=spec['n']*({'sequence':3,'pair':2,'branches':4}.get(mode,1));assert len(rows)==expected,(mode,len(rows),expected)
    tmp=raw.with_suffix('.tmp');tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rows));tmp.replace(raw)
    summaries=[]
    for label in sorted({x['case'] for x in rows}):
        xs=[x for x in rows if x['case']==label];success=[x for x in xs if x['success'] is True];n=len(xs)
        row={'case':label,'n':n,'success':len(success)/n if mode!='branches' else None,'mean_return':statistics.mean(x['return'] for x in xs) if mode!='branches' else None,'median_success_steps':statistics.median(x['steps'] for x in success) if success else None,'mean_steps':statistics.mean(x['steps'] for x in xs),'timeouts':sum(x['timed_out'] for x in xs),'last8_alt_failure':sum(x.get('last8_alternating',False) and x['success'] is False for x in xs)}
        if mode in ('standard','fresh','ood','seen'):
            by=defaultdict(list)
            for x in xs:by[' '.join(x['target'])].append(x)
            row['mission_breakdown']={k:{'n':len(v),'success':statistics.mean(z['success'] for z in v)} for k,v in sorted(by.items())}
            row['initial_visible_success']={str(k):{'n':len(g),'success':statistics.mean(z['success'] for z in g) if g else None} for k in (True,False) for g in [[z for z in xs if z['initial_visible']==k]]}
        if mode=='sequence':
            counts=[sum(x['subgoals_done']>=i for x in xs) for i in range(1,len(label)+1)];row['stage_completion_counts']=counts;row['conditional_stage_success']=[a/b if b else None for a,b in zip(counts,[n]+counts[:-1])]
        if mode in ('pair','branches'):
            row['first_candidate_A']=sum(x['first_candidate']==x['goal_a'] for x in xs)/n;row['first_candidate_B']=sum(x['first_candidate']==x['goal_b'] for x in xs)/n;row['no_candidate']=sum(x['first_candidate'] is None for x in xs)/n
            if mode=='pair':row['first_candidate_correct']=sum(x['first_candidate']==x['target'] for x in xs)/n
        summaries.append(row)
    if mode=='pair':
        by=defaultdict(list)
        for x in rows:by[x['seed']].append(x)
        assert all(len(xs)==2 for xs in by.values());summaries.append({'case':'paired-both','n':len(by),'success':statistics.mean(all(x['success'] for x in xs) for xs in by.values()),'both_first_candidate_correct':statistics.mean(all(x['first_candidate']==x['target'] for x in xs) for xs in by.values())})
    ret={'job':j,'checkpoint_sha256':sha(cp),'raw_sha256':sha(raw),'episodes':len(rows),'summary':summaries,'new_expert_calls':0};dump(mf,ret);return ret

def aggregate(out,results,failed,blocked,profile):
    import csv
    groups=defaultdict(list)
    for rr in results:
        j=rr['job'];r=json.loads((ROOT/j['record']).read_text())
        for x in rr['summary']:
            k=(j['run'],r['protocol'],r['variant'],r['augmentation'],r['fraction'],r['sampler'],r['identity_init'],r['hidden'],j['env'],j['mode'],j['intervention'],x['case']);groups[k].append((r['seed'],x))
    rows=[];fields=['run','protocol','variant','augmentation','fraction','sampler','identity_init','hidden','env','mode','intervention','case']
    for k,xs in sorted(groups.items(),key=lambda x:str(x[0])):
        sr=[x['success'] for _,x in xs if x.get('success') is not None];row=dict(zip(fields,k));row.update(n_seeds=len(xs),n_cases_per_seed=xs[0][1]['n'],success_mean_pct=100*statistics.mean(sr) if sr else None,success_sd_pct=100*statistics.stdev(sr) if len(sr)>1 else None,seed_metrics=[{'seed':s,**x} for s,x in sorted(xs)]);rows.append(row)
    dump(out/'aggregate.json',rows)
    with (out/'aggregate.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields+['n_seeds','n_cases_per_seed','success_mean_pct','success_sd_pct']);w.writeheader();w.writerows({k:v for k,v in row.items() if k!='seed_metrics'} for row in rows)
    dump(out/'status.json',{'profile':profile,'completed_jobs':len(results),'failed_jobs':failed,'blocked_jobs':blocked,'episodes_completed':sum(r['episodes'] for r in results),'new_expert_calls':0,'official_runtime_required':True,'formal_geometry_disjoint':False,'status':'COMPLETE' if not failed and not blocked else 'PARTIAL'})

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--profile',choices=['smoke','core','full'],default='full');a.add_argument('--workers',type=int,default=4);args=a.parse_args();assert 1<=args.workers<=8
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True);info=runtime();info['code_hash']=code_hash();print('Official runtime:',info,flush=True);dump(out/'runtime.json',info)
    audit_data=audit(out,args.profile,info)
    if audit_data['results']['original']['status']!='PASS':raise RuntimeError('Frozen original replay mismatch: stop, do not report simulator results')
    cases=freeze(out,args.profile);jobs,blocked=make_jobs(out,audit_data,cases,args.profile);assert jobs
    plan={'profile':args.profile,'jobs':jobs,'blocked':blocked,'case_sha256':sha(out/'cases.json'),'audit_sha256':sha(out/'replay_audit.json'),'runtime':info}
    mf=out/'plan.json'
    if mf.exists():assert json.loads(mf.read_text())==plan,'Changed run plan; choose another --out'
    else:dump(mf,plan)
    print(f'Scheduled {len(jobs)} jobs, blocked {len(blocked)}. Existing completed job files will be verified and reused.',flush=True)
    results=[];failed=[]
    with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures={pool.submit(worker,j):j for j in jobs}
        for fut in cf.as_completed(futures):
            j=futures[fut]
            try:r=fut.result();results.append(r);print(f'[{len(results)}/{len(jobs)}] {j["tag"]} {j["env"]} {j["mode"]} {j["intervention"]}: '+str([(x['case'],x.get('success')) for x in r['summary']]),flush=True)
            except Exception as ex:failed.append({'job':j,'error':repr(ex),'traceback':traceback.format_exc()});dump(out/'failures.json',failed);print('FAILED',j,repr(ex),flush=True)
            if (len(results)+len(failed))%10==0:aggregate(out,results,failed,blocked,args.profile)
    aggregate(out,results,failed,blocked,args.profile);print('Final status:',(out/'status.json').read_text(),flush=True)
    if failed or blocked:sys.exit(2)
if __name__=='__main__':main()
