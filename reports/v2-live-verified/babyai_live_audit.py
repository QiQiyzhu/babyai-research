import zipfile,json,hashlib,statistics as st,collections as C, pathlib, math
import pandas as pd
import numpy as np
from scipy.stats import t
import argparse
p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--results',required=True);p.add_argument('--out',default='strata.csv');args=p.parse_args()
ROOT=pathlib.Path(args.project); Z=zipfile.ZipFile(args.results); base='runs/live-full/'
read=lambda n:json.loads(Z.read(base+n))
a=read('aggregate.json'); plan=read('plan.json'); cases=read('cases.json'); status=read('status.json'); rt=read('runtime.json'); recs={}; group=C.defaultdict(list); rows_all=[]; failures=[]; checked_cp=set(); modes=C.Counter(); num=0; episodes=0
assert hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'v2').glob('*.py')))).hexdigest()==rt['code_hash']
assert Z.testzip() is None
for j in plan['jobs']:
 key=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()[:24]; path=f'jobs/{key}/'; summary=read(path+'summary.json'); assert summary['job']==j; b=Z.read(base+path+'episodes.jsonl');assert hashlib.sha256(b).hexdigest()==summary['raw_sha256']; rr=[json.loads(x) for x in b.splitlines()];assert len(rr)==summary['episodes'];rp=ROOT/j['record'];r=recs.setdefault(str(rp),json.loads(rp.read_text()));cp=rp.parent.parent/r['checkpoint'];assert summary['checkpoint_sha256']==j['checkpoint_sha256']==r['checkpoint_sha256'];
 if cp not in checked_cp:assert hashlib.sha256(cp.read_bytes()).hexdigest()==r['checkpoint_sha256'];checked_cp.add(cp)
 assert 1<=r['best_epoch']<=r['epochs']<=30 and r['best_val_acc']==max(x['val_acc'] for x in r['history']); assert r['new_expert_calls']==0
 assert not set(x['seed'] for x in rr)&(set(r['train_seeds'])|set(r['val_seeds']));assert len({(x['seed'],x['case']) for x in rr})==len(rr)
 for x in rr:
  assert x['steps']==len(x['actions']); assert x['success'] is None or x['success']==(x['return']>0)
  if j['mode']=='sequence': assert x['success']==(x['subgoals_done']==len(x['case']))
  if j['mode'] in ('standard','fresh','ood','seen'): assert x['success'] is not None
 modes[j['mode']]+=len(rr);num+=1;episodes+=len(rr)
 for s in summary['summary']:
  label=s['case']; sub=[x for x in rr if x['case']==label]
  if label=='paired-both':
   pp=C.defaultdict(list)
   for x in rr:pp[x['seed']].append(x)
   assert all(len(v)==2 for v in pp.values());succ=st.mean(all(x['success'] for x in v) for v in pp.values());assert abs(succ-s['success'])<1e-10;assert len(pp)==s['n'];assert abs(st.mean(all(x['first_candidate']==x['target'] for x in v) for v in pp.values())-s['both_first_candidate_correct'])<1e-10
  else:
   assert len(sub)==s['n'];assert abs(st.mean(x['steps'] for x in sub)-s['mean_steps'])<1e-10
   if j['mode']!='branches':assert abs(st.mean(x['success'] for x in sub)-s['success'])<1e-10;assert abs(st.mean(x['return'] for x in sub)-s['mean_return'])<1e-10
  k=(j['run'],r['protocol'],r['variant'],r['augmentation'],r['fraction'],r['sampler'],r['identity_init'],r['hidden'],j['env'],j['mode'],j['intervention'],label);group[k].append((r['seed'],s))
  if label!='paired-both':
   # metrics by per-episode records, compressed to summary per seed and strata
   for subset,items in [('all',sub),('novel',[x for x in sub if x.get('geometry_novel')]),('overlap',[x for x in sub if x.get('geometry_novel') is False]),('same_color',[x for x in sub if x.get('group')=='same_color']),('same_type',[x for x in sub if x.get('group')=='same_type']),('both_different',[x for x in sub if x.get('group')=='both_different'])]:
    if items:
     d=dict(zip(['run','protocol','variant','augmentation','fraction','sampler','identity','hidden','env','mode','intervention','case'],k));d.update(seed=r['seed'],subset=subset,n=len(items),sr=st.mean(x['success'] for x in items)*100 if j['mode']!='branches' else None,interventions=st.mean(x.get('interventions',0) for x in items),early_future=st.mean(bool(x.get('early_future_goal_facing')) for x in items),first_correct=st.mean(x.get('first_candidate')==x.get('target') for x in items) if j['mode']=='pair' else None,first_A=st.mean(x.get('first_candidate')==x.get('goal_a') for x in items) if j['mode']=='branches' else None,first_B=st.mean(x.get('first_candidate')==x.get('goal_b') for x in items) if j['mode']=='branches' else None)
     rows_all.append(d)
 assert len(summary['summary']) in (1,3,4)
assert num==status['completed_jobs']==690 and episodes==status['episodes_completed']==282600 and len(checked_cp)==114 and len(group)==len(a)
for v in a:
 k=tuple(v[x] for x in ['run','protocol','variant','augmentation','fraction','sampler','identity_init','hidden','env','mode','intervention','case']);g=sorted(group[k]);assert len(g)==v['n_seeds']==3;assert [dict(seed=s,**x) for s,x in g]==v['seed_metrics'];sr=[x['success']*100 for _,x in g if x['success'] is not None];
 if sr:assert abs(st.mean(sr)-v['success_mean_pct'])<1e-8 and abs(st.stdev(sr)-v['success_sd_pct'])<1e-8
print('AUDIT PASS',num,episodes,len(checked_cp),len(a),modes)
pd.DataFrame(rows_all).to_csv(args.out,index=False)
D=pd.DataFrame(a);core=D[(D.protocol=='id')&(D['mode']=='standard')&(D.sampler=='random')&(~D.identity_init)&D.augmentation.isin(['none','joint'])];
print('CORE TABLE');print(core.pivot(index=['env','fraction'],columns=['variant','augmentation'],values='success_mean_pct').round(2).to_string())
print('CORE paired augmentation delta FILM (mean, sd, CI)');
for (env,f),g in core[core.variant=='film'].groupby(['env','fraction']):
 if len(g)!=2:continue
 v={r.augmentation:np.array([s['success']*100 for s in r.seed_metrics]) for r in g.itertuples()};d=v['joint']-v['none'];half=t.ppf(.975,2)*d.std(ddof=1)/3**.5;print(env,f, np.round(d,2),round(d.mean(),2),[round(d.mean()-half,2),round(d.mean()+half,2)])
for name,fil in [('ablation',(D.run=='main-v2-ablation')|((D.run=='main-v2-pilot')&(D.variant=='film')&(D['mode']=='standard'))),('diverse',D.run=='main-v2-diverse'),('identity',D.run=='main-v2-identity'),('ood',D['mode'].isin(['ood','seen'])),('seq', (D['mode']=='sequence')&(D.fraction==100)),('fresh/hybrid',D['mode'].isin(['fresh','pickup','pickup_then_goto','putnext','unlock'])),('pair',(D['mode']=='pair')&(D.case=='paired-both'))]:
 print('\n',name);print(D[fil][['variant','augmentation','sampler','identity_init','fraction','env','mode','intervention','case','success_mean_pct','success_sd_pct']].round(2).to_string(index=False))
print('\nPAIR BOTH FIRST');print([(r.variant,r.augmentation,r.fraction,round(st.mean(x['both_first_candidate_correct'] for x in r.seed_metrics)*100,2)) for r in D[(D['mode']=='pair')&(D.case=='paired-both')].itertuples()]);
print('\nBRANCHES');print([(r.augmentation,r.fraction,r.case, *[round(st.mean(x[k] for x in r.seed_metrics)*100,2) for k in ['first_candidate_A','first_candidate_B','no_candidate']]) for r in D[D['mode']=='branches'].itertuples()]);
