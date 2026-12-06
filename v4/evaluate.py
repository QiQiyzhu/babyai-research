"""V4 evaluation: official MiniGrid, fixed seeds, independent geometry audit.
No expert calls, no use of privileged map in policy. Freeze before training.
"""
import collections, concurrent.futures as cf, hashlib, json, multiprocessing as mp, statistics as stats, traceback
from pathlib import Path
import numpy as np
import torch
from v2.data import HOLDOUT, pair, sha, read
from v2.train import dump
from v2.model import preprocess_images, encode_missions
from v3.evaluate import rollout, summary
from v4.model import V4Model

ENVS=('s6n3','s7n4','s8n6')


def audit_split(split):
    p,t,s=read();h=split['source_layout_hashes'];he=split['test_expert_layout_hashes'];tr=set(split['train_seeds']);va=set(split['val_seeds']);te=set(split['test_expert_seeds']);parked=set(split['parked_seeds']);order=split['train_order'];ood=split['ood_scenes']
    assert len(tr)==len(order)==2746 and tr==set(order) and len(va)==500 and len(te)==300
    assert tr|va|parked==set(map(int,p['ep_seeds'])) and not(tr&va or tr&parked or va&parked)
    assert te==set(map(int,t['ep_seeds'])) and not te&(tr|va|parked)
    assert set(map(int,h))==set(map(int,p['ep_seeds'])) and set(map(int,he))==te
    gh=[{h[str(i)] for i in tr},{h[str(i)] for i in va},set(he.values()),{x['geometry'] for x in ood}]
    assert len(gh[1])==500 and len(gh[3])==300 and all(not a&b for i,a in enumerate(gh) for b in gh[i+1:])
    assert len(ood)==len({x['seed'] for x in ood})==300 and not {x['seed'] for x in ood}&(tr|va|te|parked)
    assert collections.Counter(tuple(x['target']) for x in ood)=={q:100 for q in HOLDOUT}
    assert all(tuple(x['seen_target']) not in HOLDOUT for x in ood)
    return set.union(*gh[:3]),gh[3]


def match_cases(candidates,old_geo,n_per=100):
    # Bipartite matching: each of 300 slots gets a distinct geometry. Order by
    # availability; prefer geometries not in the old OOD test. Selection uses
    # ONLY geometry and semantics, never performance.
    keys=sorted(candidates,key=lambda q:(len(candidates[q]),q))
    ranked={q:sorted(candidates[q],key=lambda g:(g in old_geo,candidates[q][g]['seed'],g)) for q in keys}
    slots=[q for _ in range(n_per) for q in keys];owner={};assignment={}
    def put(i,seen):
        for g in ranked[slots[i]]:
            if g in seen:continue
            seen.add(g)
            if g not in owner or put(owner[g],seen):
                owner[g]=i;assignment[i]=g;return True
        return False
    for i in range(len(slots)):
        if not put(i,set()):return None
    out=[candidates[q][assignment[i]] for i,q in enumerate(slots)]
    assert len({x['geometry'] for x in out})==len(out)
    return out


def freeze(out,split_path,scan=24000,smoke=False):
    from v2.sim import new_env,reset,key_layout,goal_pairs
    split=json.loads(Path(split_path).read_text());blocked,old_geo=audit_split(split)
    spec={'fresh':{n:list(range(17000000+i*10000,17000000+i*10000+300)) for i,n in enumerate(ENVS)},'strict_old':split['ood_scenes'],'strict_confirm':[],'strict_split_sha':sha(split_path),'selection':'model-independent fixed seeds; strict-confirm matches unique D4 geometry groups outside train/val/expert-test; old OOD groups allowed only as explicitly counted repeat geometries','new_expert_calls':0,'scan':scan}
    e=new_env('s6n3');counts=collections.Counter();candidates={q:{} for q in sorted(HOLDOUT)}
    try:
        # Verify original frozen OOD manifest against actual installed simulator.
        for x in split['ood_scenes']:
            obs=reset(e,x['seed']);q=pair(obs['mission']);h=key_layout(e.unwrapped)
            assert q==tuple(x['target']) and h==x['geometry'] and h not in blocked
            n=goal_pairs(e.unwrapped);assert n[q]==1 and n[tuple(x['seen_target'])]==1
        if not smoke:
            for i in range(scan):
                seed=18000000+i;obs=reset(e,seed);q=pair(obs['mission'])
                if q not in HOLDOUT:continue
                h=key_layout(e.unwrapped)
                if h in blocked or h in candidates[q]:continue
                counts=goal_pairs(e.unwrapped);alt=sorted(a for a,n in counts.items() if n==1 and a not in HOLDOUT)
                if counts[q]!=1 or not alt:continue
                other=alt[int(np.random.default_rng(seed+13).integers(len(alt)))];candidates[q][h]={'seed':seed,'target':list(q),'seen_target':list(other),'mission':obs['mission'],'geometry':h}
            confirm=match_cases(candidates,old_geo)
            spec['strict_confirm']=confirm or []
            spec['confirmation_status']='PASS' if confirm else 'INFEASIBLE_WITH_SCAN; original strict 300 retained; no relaxed test'
            spec['confirm_candidate_geometries']={':'.join(q):len(candidates[q]) for q in candidates}
            spec['confirm_overlap_old_geometry']=sum(x['geometry'] in old_geo for x in spec['strict_confirm'])
            spec['confirm_new_geometry_count']=len(spec['strict_confirm'])-spec['confirm_overlap_old_geometry']
        else:spec['confirmation_status']='SKIPPED_SMOKE'
    finally:e.close()
    seeds=[s for v in spec['fresh'].values() for s in v]+[x['seed'] for k in ('strict_old','strict_confirm') for x in spec[k]];p,t,_=read();assert len(seeds)==len(set(seeds)) and not (set(seeds)&(set(map(int,p['ep_seeds']))|set(map(int,t['ep_seeds']))))
    dump(out,spec);print('FROZEN',len(spec['strict_old']),len(spec['strict_confirm']),spec.get('confirmation_status'),spec.get('confirm_new_geometry_count'),flush=True);return spec


def load(rp):
    r=json.loads(Path(rp).read_text());cp=Path(rp).parent.parent/r['checkpoint'];assert sha(cp)==r['checkpoint_sha256'];ck=torch.load(cp,map_location='cpu',weights_only=True);assert ck['tag']==r['tag'] and ck['v4'];model=V4Model(**ck['model_config']);model.load_state_dict(ck['state_dict']);model.eval();return model,ck['vocab'],r

@torch.no_grad()
def attn_diagnostic(model,vocab,obs):
    x=preprocess_images(obs['image'][None]);m=torch.from_numpy(encode_missions([obs['mission']],vocab));a,b=model.attention_maps(x,m);q=pair(obs['mission']);from v2.data import COLORS,TYPES
    im=obs['image'];mask=(im[...,0]==5+TYPES.index(q[1]))&(im[...,1]==COLORS.index(q[0]));dist=np.isin(im[...,0],[5,6,7])&~mask
    def measure(w):
        w=w[0].cpu().numpy();return {'target_mass':float(w[mask].sum()),'distractor_mass':float(w[dist].sum()),'peak_is_target':bool(mask.flat[w.argmax()]),'target_cells':int(mask.sum()),'distractor_cells':int(dist.sum()),'map':w.tolist()}
    return {'visible':bool(mask.any()),'layers':[measure(a),measure(b)],'image':im.tolist(),'mission':obs['mission'],'direction':int(obs['direction'])}


def worker(j):
    from v2.sim import new_env,reset,key_layout,set_goal
    torch.set_num_threads(1);out=Path(j['out']);key=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24];dest=out/'jobs'/key;dest.mkdir(parents=True,exist_ok=True);mf=dest/'summary.json';raw=dest/'episodes.jsonl'
    if mf.exists():
        s=json.loads(mf.read_text());assert s['job']==j and sha(raw)==s['raw_sha256'];return s
    assert sha(j['cases'])==j['cases_sha'] and sha(j['split'])==j['split_sha'];spec=json.loads(Path(j['cases']).read_text());split=json.loads(Path(j['split']).read_text());model,v,r=load(j['record']);assert r['checkpoint_sha256']==j['checkpoint_sha256'];blocked=set(r['train_seeds'])|set(r['val_seeds']);e=new_env(j['env']);rows=[];diagnostics=[]
    if j['mode']=='fresh':cases=[{'seed':seed} for seed in spec['fresh'][j['env']]]
    else:
        group,which=j['mode'].rsplit('_',1);assert group in ('strict_old','strict_confirm');assert r['job']['family']=='strict';cases=spec[group];assert len(cases)==300
    cases=cases[:j['limit']]
    if j['mode']!='fresh':
        # Compare against entire frozen strict pool, not merely current fraction.
        fullblocked,_=audit_split(split)
    try:
        for i,c in enumerate(cases):
            seed=c['seed'];assert seed not in blocked;goal=None if j['mode']=='fresh' else tuple(c['target' if which=='ood' else 'seen_target']);a=rollout(e,model,v,seed,goal=goal)
            if goal is not None:assert a['geometry']==c['geometry'] and a['geometry'] not in fullblocked and tuple(a['target'])==goal
            a['method']='greedy';rows.append(a)
            # Fixed first 24 seeds only; no post-hoc cherry-picking by outcome.
            if j['env']=='s6n3' and j['mode']=='fresh' and model.variant=='attention' and i<24:
                obs=reset(e,seed);g=attn_diagnostic(model,v,obs);g['seed']=seed;g['rollout_success']=a['success'];diagnostics.append(g)
    finally:e.close()
    assert len(rows)==j['limit'];raw.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));s={'job':j,'raw_sha256':sha(raw),'episodes':len(rows),'metrics':{'greedy':summary(rows)},'new_expert_calls':0}
    if diagnostics:
        dump(dest/'attention.json',diagnostics);s['attention_sha256']=sha(dest/'attention.json')
    dump(mf,s);return s


def plan_jobs(train,out,cases,split,smoke):
    spec=json.loads(Path(cases).read_text());paths=sorted((Path(train)/'records').glob('*.json'));assert paths;plan=[]
    for rp in paths:
        r=json.loads(rp.read_text());j=r['job'];assert sha(rp.parent.parent/r['checkpoint'])==r['checkpoint_sha256'];modes=[(env,'fresh') for env in ENVS]
        if j['family']=='strict':
            modes += [('s6n3','strict_old_ood'),('s6n3','strict_old_seen')]
            if spec['strict_confirm']:modes += [('s6n3','strict_confirm_ood'),('s6n3','strict_confirm_seen')]
        if smoke:modes=modes[:1]+(modes[3:4] if j['family']=='strict' else [])
        for env,mode in modes:plan.append({'out':str(Path(out).resolve()),'record':str(rp.resolve()),'tag':r['tag'],'config':{k:j[k] for k in ('family','variant','aug','aux','memory','reset_memory','fraction','seed')},'checkpoint_sha256':r['checkpoint_sha256'],'cases':str(Path(cases).resolve()),'cases_sha':sha(cases),'split':str(Path(split).resolve()),'split_sha':sha(split),'env':env,'mode':mode,'limit':12 if smoke else 300})
    return plan


def aggregate(out,results,failures,plan):
    g=collections.defaultdict(list)
    for r in results:
        j=r['job'];cfg=j['config'].copy();seed=cfg.pop('seed');g[(json.dumps(cfg,sort_keys=True),j['env'],j['mode'])].append({'seed':seed,'metrics':r['metrics']['greedy']})
    rows=[]
    for (cfg,env,mode),v in sorted(g.items()):
        a=[x['metrics']['success']*100 for x in v];rows.append({'config':json.loads(cfg),'env':env,'mode':mode,'n_seeds':len(v),'success_mean_pct':stats.mean(a),'success_sd_pct':stats.stdev(a) if len(a)>1 else None,'seed_metrics':sorted(v,key=lambda x:x['seed'])})
    dump(out/'aggregate.json',rows);dump(out/'status.json',{'planned_jobs':len(plan),'completed_jobs':len(results),'failed_jobs':failures,'episodes_completed':sum(r['episodes'] for r in results),'new_expert_calls':0,'status':'COMPLETE' if len(results)==len(plan) and not failures else 'PARTIAL'})


def run(train,out,cases,split,workers,smoke=False):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);plan=plan_jobs(train,out,cases,split,smoke);mf=out/'plan.json';spec={'jobs':plan,'code_sha256':sha(__file__),'model_sha256':sha(Path(__file__).with_name('model.py'))}
    if mf.exists():assert json.loads(mf.read_text())==spec,'evaluation plan changed'
    else:dump(mf,spec)
    results=[];failed=[];print('EVAL planned',len(plan),'jobs',sum(j['limit'] for j in plan),'episodes',flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for f in cf.as_completed({pool.submit(worker,j):j for j in plan}):
            try:r=f.result();results.append(r);j=r['job'];print('EVAL',len(results),'/',len(plan),j['tag'],j['env'],j['mode'],round(r['metrics']['greedy']['success'],4),flush=True)
            except Exception as ex:failed.append({'error':repr(ex),'traceback':traceback.format_exc()});print('EVAL FAILURE',repr(ex),flush=True)
            if (len(results)+len(failed))%10==0:aggregate(out,results,failed,plan)
    aggregate(out,results,failed,plan);assert not failed and len(results)==len(plan)
    return results
