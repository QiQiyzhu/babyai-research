"""Official simulator evaluation. Only local observation enters the controller.
All fresh test/development seeds are distinct from the historical tests.
"""
import argparse, collections, concurrent.futures as cf, hashlib, json, multiprocessing as mp, statistics as stats, time, traceback
from pathlib import Path
import numpy as np
import torch
from v2.data import ROOT, DATA, read, pair, sha
from v2.model import Model, encode_missions, preprocess_images
from v2.train import dump
from v3.learn import Extended

ENVIRONMENTS=('s6n3','s7n4','s8n6')
ORDERS=('AB','BA','ABC')
RANDOM_GRID=(0.,.025,.05,.1,.2,.35,.5,.75,1.)
CAP=8

def freeze(out):
    from v2.sim import new_env,reset,goal_pairs,key_layout
    p,t,s=read();forbidden=set(map(int,p['ep_seeds']))|set(map(int,t['ep_seeds']));cases={'fresh':{},'dev':{},'sequence':{}}
    for i,name in enumerate(ENVIRONMENTS):cases['fresh'][name]=list(range(10000000+i*10000,10000300+i*10000))
    for i,name in enumerate(('s6n3','s8n6')):
        env=new_env(name)
        try:
            for group,start,n in [('dev',11000000+i*100000,60),('sequence',12000000+i*100000,300)]:
                selected=[]
                for seed in range(start,start+30000):
                    reset(env,seed);q=sorted(x for x,c in goal_pairs(env.unwrapped).items() if c==1)
                    if len(q)<3:continue
                    np.random.default_rng(seed+19).shuffle(q);selected.append({'seed':seed,'targets':[list(a) for a in q[:3]],'geometry':key_layout(env.unwrapped)})
                    if len(selected)==n:break
                assert len(selected)==n;cases[group][name]=selected
        finally:env.close()
    all_seeds=[s for x in cases['fresh'].values() for s in x]+[x['seed'] for name in ('dev','sequence') for xs in cases[name].values() for x in xs]
    assert len(all_seeds)==len(set(all_seeds)) and not forbidden.intersection(all_seeds)
    cases.update(new_expert_calls=0,selection='model-independent seed ranges; distinct dev/test seeds; NOT geometric isolation for standard/sequence',random_grid=RANDOM_GRID,cap=CAP)
    dump(out,cases);return cases

def load(path,record):
    r=json.loads(Path(record).read_text());cp=Path(path);assert sha(cp)==r['checkpoint_sha256'];ck=torch.load(cp,map_location='cpu',weights_only=True)
    model=Extended(**ck['model_config']) if ck.get('extended') else Model(**ck['model_config']);model.load_state_dict(ck['state_dict']);model.eval();return model,ck['vocab'],r

@torch.no_grad()
def decision(model,vocab,obs,mission,hidden):
    x=preprocess_images(obs['image'][None]);m=torch.from_numpy(encode_missions([mission],vocab));d=torch.tensor([int(obs['direction'])]);
    if isinstance(model,Extended):z,hidden=model.step(x,m,d,hidden)
    else:z=model(x,m,d)
    return z[0].numpy(),hidden

def rollout(env,model,vocab,seed,goal=None,seq=None,method='greedy',p=0.,cap=CAP,trace=False):
    from v2.sim import reset,key_layout,OrderedGoTo,set_goal,visible,local_front,ground_front,obskey
    obs=reset(env,seed);u=env.unwrapped;geom=key_layout(u);hidden=None;history=[];stage=0;stage_steps=[];ret=0.;actions=[];changes=[];trace_rows=[];first=None;early=False;term=trunc=False;rng=np.random.default_rng(seed+339100)
    if seq:
        verifier=OrderedGoTo(seq);u.instrs=verifier;u.surface=verifier.surface(u);u.mission=u.surface;verifier.reset_verifier(u);obs=u.gen_obs();clauses=obs['mission'].split(', then ');assert [pair(m) for m in clauses]==list(seq);u.max_steps=len(seq)*u.room_size**2
    else:
        if goal is not None:obs=set_goal(u,goal)
        clauses=[obs['mission']]
    initial_mission=obs['mission'];q=pair(clauses[0]);initial_visible=visible(obs,q);ever=initial_visible;cycle_events=0;opp=0
    while not(term or trunc) and len(actions)<u.max_steps:
        clause=clauses[stage] if seq else clauses[0];key=obskey(obs,clause);z,hidden=decision(model,vocab,obs,clause,hidden);a=int(np.argmax(z));greedy=a
        iscycle=history[-8:].count(key)>=3;cycle_events+=int(iscycle);trigger=False
        if len(changes)<cap:
            opp+=1
            if method in ('cycle','cycle_random'):trigger=iscycle
            elif method=='random_top2':trigger=rng.random()<p
        if trigger:
            options=[int(x) for x in np.argsort(-z[:3],kind='stable') if int(x)!=a]
            a=int(rng.choice(options)) if method=='cycle_random' else options[0]
            assert a!=greedy;changes.append(len(actions)+1)
        if trace:trace_rows.append({'step':len(actions),'pos':list(map(int,u.agent_pos)),'direction':int(u.agent_dir),'mission':clause,'visible':visible(obs,pair(clause)),'front':local_front(obs),'action':a,'greedy':greedy,'logits':z.tolist(),'cycle':iscycle})
        actions.append(a);history.append(key);obs,r,term,trunc,_=env.step(a);ret+=float(r);front=ground_front(u);local=local_front(obs)
        if first is None and front is not None:first=list(front)
        ever=ever or visible(obs,q)
        if seq and a in (0,1,2):
            assert local==front
            if front in seq[stage+1:]:early=True
            if local==seq[stage]:
                stage+=1;stage_steps.append(len(actions));hidden=None;history=[]
        if seq:assert stage==verifier.stage,'independent verifier mismatch'
    row={'seed':int(seed),'geometry':geom,'mission':initial_mission,'target':list(q),'initial_visible':initial_visible,'ever_visible':ever,'success':bool(term and ret>0),'return':ret,'steps':len(actions),'timeout':bool(trunc and not (term and ret>0)),'actions':actions,'first_object':first,'subgoals_done':stage if seq else None,'stage_steps':stage_steps,'early_future_goal_facing':early if seq else None,'interventions':len(changes),'intervention_steps':changes,'opportunities':opp,'cycle_events':cycle_events,'last8_alternating':len(actions)>=8 and set(actions[-8:])=={0,1} and all(actions[-8+i]==actions[-8+(i%2)] for i in range(8))}
    if trace:row['trace']=trace_rows;row['final_position']=list(map(int,u.agent_pos));row['final_direction']=int(u.agent_dir)
    return row

def summary(rows):
    n=len(rows);assert n>0;success=[r for r in rows if r['success']];v={'n':n,'success':len(success)/n,'mean_return':stats.mean(r['return'] for r in rows),'mean_steps':stats.mean(r['steps'] for r in rows),'median_success_steps':stats.median(r['steps'] for r in success) if success else None,'mean_interventions':stats.mean(r['interventions'] for r in rows),'intervention_rate':sum(r['interventions'] for r in rows)/max(1,sum(r['opportunities'] for r in rows)),'timeouts':sum(r['timeout'] for r in rows),'alternating_failures':sum(r['last8_alternating'] and not r['success'] for r in rows)}
    v['visibility']={str(flag):{'n':len(x),'success':stats.mean(r['success'] for r in x) if x else None} for flag in (True,False) for x in [[r for r in rows if r['initial_visible']==flag]]}
    v['mission_breakdown']={k:{'n':len(x),'success':stats.mean(r['success'] for r in x)} for k in sorted(set(' '.join(r['target']) for r in rows)) for x in [[r for r in rows if ' '.join(r['target'])==k]]}
    if rows[0]['subgoals_done'] is not None:
        k=len(rows[0]['mission'].split(', then '));c=[sum(r['subgoals_done']>=i for r in rows) for i in range(1,k+1)];v['conditional_stage_success']=[a/b if b else None for a,b in zip(c,[n]+c[:-1])];v['mean_subgoals']=stats.mean(r['subgoals_done'] for r in rows);v['early_future_goal_facing']=stats.mean(r['early_future_goal_facing'] for r in rows)
    return v

def sequence(cases,order):
    return [(x['seed'],[tuple(x['targets']['ABC'.index(a)]) for a in order]) for x in cases]

def worker(j):
    from v2.sim import new_env
    torch.set_num_threads(1);out=Path(j['out']);key=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24];dest=out/'jobs'/key;dest.mkdir(parents=True,exist_ok=True);mf=dest/'summary.json';raw=dest/'episodes.jsonl'
    if mf.exists():
        s=json.loads(mf.read_text());assert s['job']==j and sha(raw)==s['raw_sha256'];
        if j['mode']=='recovery':assert sha(dest/'development.jsonl')==s['development_sha256']
        return s
    model,v,r=load(j['checkpoint'],j['record']);spec=json.loads(Path(j['cases']).read_text());assert sha(j['cases'])==j['cases_sha'];blocked=set(r['train_seeds'])|set(r['val_seeds']);e=new_env(j['env']);rows=[];cal=[]
    def go(seed,goal=None,seq=None,method='greedy',p=0.):
        assert seed not in blocked
        a=rollout(e,model,v,seed,goal,seq,method,p);a['method']=method;return a
    try:
        if j['mode']=='fresh':rows=[go(seed) for seed in spec['fresh'][j['env']]]
        elif j['mode'] in ('ood','seen'):
            sp=json.loads(Path(j['split']).read_text());assert sha(j['split'])==j['split_sha'];htr={sp['source_layout_hashes'][str(i)] for i in r['train_seeds']};hv={sp['source_layout_hashes'][str(i)] for i in r['val_seeds']}
            for x in sp['ood_scenes']:
                a=go(x['seed'],goal=tuple(x['target' if j['mode']=='ood' else 'seen_target']));assert a['geometry']==x['geometry'] and a['geometry'] not in htr|hv;rows.append(a)
        elif j['mode']=='sequence':rows=[go(seed,seq=q) for seed,q in sequence(spec['sequence'][j['env']],j['order'])]
        elif j['mode']=='recovery':
            dev=sequence(spec['dev'][j['env']],j['order']);test=sequence(spec['sequence'][j['env']],j['order']);base=[go(seed,seq=q,method='cycle') for seed,q in dev];target=stats.mean(x['interventions'] for x in base);dev_rows=[dict(x,calibration_p=None) for x in base]
            # Choose the random probability using only realized intervention count on DEVELOPMENT maps. Never select by success or test metrics.
            for p in RANDOM_GRID:
                rs=[go(seed,seq=q,method='random_top2',p=p) for seed,q in dev];dev_rows.extend(dict(x,calibration_p=p) for x in rs);cal.append({'p':p,'mean_interventions':stats.mean(x['interventions'] for x in rs),'n':len(rs),'mean_steps':stats.mean(x['steps'] for x in rs)})
            dev_file=dest/'development.jsonl';dev_file.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in dev_rows));p=min(cal,key=lambda x:(abs(x['mean_interventions']-target),x['p']))['p'];dump(dest/'calibration.json',{'target_dev_count':target,'random_grid':cal,'selected_p':p,'common_cap':CAP,'same_replacement':'top alternative among nav actions','criterion':'closest development mean intervention count, never test success','dev_seeds':[x[0] for x in dev]})
            for method in ('greedy','cycle','random_top2','cycle_random'):
                rows.extend(go(seed,seq=q,method=method,p=p) for seed,q in test)
        else:raise ValueError(j['mode'])
    finally:e.close()
    assert len(rows)==300*(4 if j['mode']=='recovery' else 1)
    methods=sorted(set(r['method'] for r in rows));agg={m:summary([x for x in rows if x['method']==m]) for m in methods};raw.write_text(''.join(json.dumps(x,allow_nan=False)+'\n' for x in rows));s={'job':j,'raw_sha256':sha(raw),'episodes':len(rows),'metrics':agg,'new_expert_calls':0}
    if j['mode']=='recovery':s['test_count_gap']=agg['cycle']['mean_interventions']-agg['random_top2']['mean_interventions'];s['development_episodes']=len(dev_rows);s['development_sha256']=sha(dev_file)
    dump(mf,s);return s

def jobs_for(out,cases_path,kind,strict_split=None):
    p=Path(cases_path).resolve();joblist=[];splithash=sha(strict_split) if strict_split else None
    def add(rp,env,mode,order=None):
        r=json.loads(rp.read_text());cp=rp.parent.parent/r['checkpoint'];assert sha(cp)==r['checkpoint_sha256'];j={'out':str(out),'cases':str(p),'cases_sha':sha(p),'record':str(rp.resolve()),'checkpoint':str(cp.resolve()),'checkpoint_sha256':r['checkpoint_sha256'],'tag':r['tag'],'env':env,'mode':mode,'order':order,'split':str(Path(strict_split).resolve()) if strict_split else None,'split_sha':splithash};joblist.append(j)
    if kind=='recovery':
        paths=sorted((ROOT/'runs/main-v2-curve/records').glob('id-*-f100-*-random-std-h128.json'))
        assert len(paths)==12,len(paths)
        for rp in paths:
            for env in ('s6n3','s8n6'):
                for order in ORDERS:add(rp,env,'recovery',order)
    else:
        paths=sorted((ROOT/f'runs/v3-{kind}-train/records').glob('*.json'));assert len(paths)==(36 if kind=='geometry' else 69),(kind,len(paths))
        for rp in paths:
            r=json.loads(rp.read_text());assert r['job']['split_hash']==splithash
            for env in ENVIRONMENTS:add(rp,env,'fresh')
            if kind=='geometry':
                for mode in ('ood','seen'):add(rp,'s6n3',mode)
            if r['job']['fraction'] in (20,50,100):
                for env in ('s6n3','s8n6'):
                    for order in ('AB','ABC'):add(rp,env,'sequence',order)
    return joblist

def aggregate(out,results,failed,plan):
    groups=collections.defaultdict(list)
    for s in results:
        j=s['job'];r=json.loads(Path(j['record']).read_text());config=r.get('job',{'variant':r.get('variant'),'augmentation':r.get('augmentation'),'fraction':r.get('fraction'),'seed':r.get('seed')});cfg={k:v for k,v in config.items() if k in ('variant','augmentation','aug','fraction','aux','memory','reset_memory')};key=json.dumps([cfg,j['env'],j['mode'],j['order']],sort_keys=True)
        for method,m in s['metrics'].items():groups[(key,method)].append({'seed':config['seed'],'metrics':m})
    rows=[]
    for (key,method),v in sorted(groups.items()):
        cfg,env,mode,order=json.loads(key);values=[x['metrics']['success'] for x in v];counts=[x['metrics']['mean_interventions'] for x in v];rows.append({'config':cfg,'env':env,'mode':mode,'order':order,'method':method,'n_seeds':len(v),'success_mean_pct':100*stats.mean(values),'success_sd_pct':100*stats.stdev(values) if len(values)>1 else None,'mean_interventions':stats.mean(counts),'seed_metrics':sorted(v,key=lambda x:x['seed'])})
    dump(out/'aggregate.json',rows);dump(out/'status.json',{'planned_jobs':len(plan),'completed_jobs':len(results),'failed_jobs':failed,'episodes_completed':sum(s['episodes'] for s in results),'development_episodes':sum(s.get('development_episodes',0) for s in results),'new_expert_calls':0,'status':'COMPLETE' if len(results)==len(plan) and not failed else 'PARTIAL'})

def run(kind,out,cases,workers,strict_split=None):
    from v2.cloud_eval import runtime
    info=runtime();out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);plan=jobs_for(out,cases,kind,strict_split);mf=out/'plan.json';plan_doc={'runtime':info,'code_sha':sha(__file__),'jobs':plan}
    if mf.exists():assert json.loads(mf.read_text())==plan_doc,'plan changed; use new output'
    else:dump(mf,plan_doc)
    results=[];failed=[];print('EVAL',kind,len(plan),'jobs',flush=True)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for fut in cf.as_completed({pool.submit(worker,j):j for j in plan}):
            try:s=fut.result();results.append(s);j=s['job'];print('EVAL',len(results),'/',len(plan),j['tag'],j['env'],j['mode'],j['order'],{m:round(x['success'],3) for m,x in s['metrics'].items()},flush=True)
            except Exception as e:failed.append({'error':str(e),'traceback':traceback.format_exc()});print('EVAL FAILURE',e,flush=True)
            if (len(results)+len(failed))%10==0:aggregate(out,results,failed,plan)
    aggregate(out,results,failed,plan);assert not failed and len(results)==len(plan)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--kind',choices=['recovery','geometry','aux-memory','freeze'],required=True);a.add_argument('--out',required=True,type=Path);a.add_argument('--cases');a.add_argument('--split');a.add_argument('--workers',type=int,default=4);x=a.parse_args()
    if x.kind=='freeze':assert not x.out.exists();freeze(x.out)
    else:run(x.kind,x.out,x.cases,x.workers,x.split)
