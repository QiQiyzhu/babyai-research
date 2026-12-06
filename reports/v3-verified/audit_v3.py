import zipfile,json,hashlib,collections,statistics as st,math,itertools,os
import pandas as pd
Z=zipfile.ZipFile('/mnt/data/v3-followup-results.zip'); names=Z.namelist(); R=lambda f:json.loads(Z.read(f)); H=lambda x:hashlib.sha256(x).hexdigest()
assert Z.testzip() is None
m=R('runs/v3-manifest.json'); assert all(H(Z.read('v3/'+f))==h for f,h in m['code_hashes'].items())
v2=zipfile.ZipFile('/mnt/data/babyai-real-experiments.zip'); pre='babyai-real-experiments/'
for f,h in m['data'].items():
 n=next(n for n in v2.namelist() if n.endswith('/data/main-v1/'+f));assert H(v2.read(n))==h
split=R('runs/v3-geometry-split.json');g={n:{split['source_layout_hashes'][str(s)] for s in split[n+'_seeds']} for n in ('train','val')};g['ood']={s['geometry'] for s in split['ood_scenes']};g['expert']=set(split['test_expert_layout_hashes'].values());assert all(not g[a]&g[b] for a,b in itertools.combinations(g,2));assert len(g['val'])==500 and len(g['ood'])==300;print('geometry',[(k,len(v)) for k,v in g.items()],collections.Counter(tuple(x['target']) for x in split['ood_scenes']))
assert len(set(split['train_seeds'])|set(split['val_seeds'])|set(split['parked_seeds'])|set(split['test_expert_seeds']))==5000
assert R('runs/v3-geometry-replay.json')['split_sha256']==H(Z.read('runs/v3-geometry-split.json'))
rec={};T=[]
for typ in ('geometry','aux-memory'):
 base=f'runs/v3-{typ}-train'; mf=R(base+'/manifest.json'); jobs=mf['jobs'];print('train',typ,len(jobs))
 for j in jobs:
  r=R(base+'/records/'+j['tag']+'.json');assert r['job']==j and r['epochs']<=30 and r['n_val']==500 and r['new_expert_calls']==0
  assert abs(r['best_val_acc']-max(h['val_acc'] for h in r['history']))<1e-9
  assert r['best_epoch']==next(h['epoch'] for h in r['history'] if abs(h['val_acc']-r['best_val_acc'])<1e-9)
  assert r['n_train']==len(r['train_seeds']); assert not set(r['train_seeds'])&set(r['val_seeds']);rec[(typ,r['tag'])]=r
  if typ=='geometry':assert r['train_seeds']==split['train_order'][:int(2746*j['fraction']/100)] and r['val_seeds']==split['val_seeds']
  T.append(dict(group=typ,tag=r['tag'],**{k:j[k] for k in ('variant','aug','fraction','seed','aux','memory','reset_memory')},n_train=r['n_train'],n_transitions=r['n_transitions'],n_params=r['n_params'],n_remapped=r['n_remapped'],epochs=r['epochs'],best_epoch=r['best_epoch'],val_acc=r['best_val_acc'],test_acc=r['test_expert']['acc']))
D=[]; total=devtotal=0; counts={}
for typ in ('geometry','aux-memory','recovery'):
 pre3=f'runs/v3-{typ}-eval';plan=R(pre3+'/plan.json')['jobs'];paths=[n for n in names if n.startswith(pre3+'/jobs/') and n.endswith('/summary.json')];assert len(paths)==len(plan);ps={json.dumps(j,sort_keys=True) for j in plan};seen=set();ag=R(pre3+'/aggregate.json');
 agdict={(x['env'],x['mode'],x['order'],x['method'],json.dumps(x['config'],sort_keys=True)):x for x in ag}
 for path in paths:
  s=R(path);j=s['job'];key=json.dumps(j,sort_keys=True);assert key in ps and key not in seen;seen.add(key);tag=j['tag'];r=rec.get((typ,tag));cfg=r['job'] if r else None
  if r: assert j['checkpoint_sha256']==r['checkpoint_sha256'];se=r['job']['seed'];cf={k:v for k,v in cfg.items() if k in ('variant','aug','fraction','aux','memory','reset_memory')}
  else:
   v,aug,seed=tag.split('-')[1],tag.split('-')[2],int(tag.split('-')[4][1:]);se=seed;cf=dict(variant=v,augmentation=aug,fraction=100)
   p=next(n for n in v2.namelist() if n.endswith('/main-v2-curve/checkpoints/'+tag+'.pt')); assert H(v2.read(p))==j['checkpoint_sha256']
  raw=Z.read(path.replace('summary.json','episodes.jsonl'));assert H(raw)==s['raw_sha256'];rows=[json.loads(l) for l in raw.splitlines()];assert len(rows)==s['episodes'];total+=len(rows)
  for method,mx in s['metrics'].items():
   rr=[x for x in rows if x['method']==method];assert len(rr)==mx['n']==300 and len({x['seed'] for x in rr})==300; assert abs(st.mean(x['success'] for x in rr)-mx['success'])<1e-12;assert abs(st.mean(x['steps'] for x in rr)-mx['mean_steps'])<1e-9;assert abs(st.mean(x['interventions'] for x in rr)-mx['mean_interventions'])<1e-9
   assert all(x['steps']==len(x['actions']) and x['success']==(x['return']>0) for x in rr)
   a=agdict[(j['env'],j['mode'],j['order'],method,json.dumps(cf,sort_keys=True))]; sm=next(k['metrics'] for k in a['seed_metrics'] if k['seed']==se);assert sm==mx and a['n_seeds']==3
   if j['mode'] in ('ood','seen'):assert {x['geometry'] for x in rr}==g['ood'] and all(x['geometry'] not in g['train']|g['val'] for x in rr);assert collections.Counter(tuple(x['target']) for x in rr)==collections.Counter(tuple(x['target' if j['mode']=='ood' else 'seen_target']) for x in split['ood_scenes'])
   D.append(dict(group=typ,tag=tag,seed=se,variant=cf['variant'],aug=cf.get('aug',cf.get('augmentation')),fraction=cf['fraction'],aux=cf.get('aux',False),memory=cf.get('memory',False),reset=cf.get('reset_memory',False),env=j['env'],mode=j['mode'],order=j['order'] or '-',method=method,sr=100*mx['success'],sdummy=0,steps=mx['mean_steps'],interventions=mx['mean_interventions'],vis=mx['visibility']['True']['success'],invis=mx['visibility']['False']['success'],conditional=mx.get('conditional_stage_success'),n=mx['n']))
  if typ=='recovery':
   dp=path.replace('summary.json','development.jsonl');dev=Z.read(dp);assert H(dev)==s['development_sha256'];dd=[json.loads(l) for l in dev.splitlines()];assert len(dd)==s['development_episodes']==600;devtotal+=len(dd);cal=R(path.replace('summary.json','calibration.json')); assert cal['selected_p']==min(cal['random_grid'],key=lambda x:(abs(x['mean_interventions']-cal['target_dev_count']),x['p']))['p'];assert set(x['seed'] for x in dd).isdisjoint(x['seed'] for x in rows)
 counts[typ]=len(paths);print('audited',typ,len(paths),flush=True)
print('totals',counts,total,devtotal); assert total==299700 and devtotal==43200
out='/mnt/data/babyai-v3-review';os.makedirs(out,exist_ok=True);df=pd.DataFrame(D);tf=pd.DataFrame(T);df.to_csv(out+'/seed_metrics.csv',index=False);tf.to_csv(out+'/training_metrics.csv',index=False)
print('geom counts',tf[tf.group=='geometry'].groupby('fraction')[['n_train','n_transitions','n_remapped']].first())
for group in ['geometry','aux-memory','recovery']:
 d=df[df.group==group];print('\n',group)
 if group=='geometry':print(d[(d['mode']=='ood')].groupby(['fraction','variant','aug']).sr.agg(['mean','std']).round(2).to_string());print('100 geometry',d[d.fraction.eq(100)].groupby(['variant','aug','env','mode','order']).sr.mean().round(2).to_string())
 elif group=='aux-memory':
  print(d[d['mode'].eq('fresh')].groupby(['fraction','aux','memory','reset','env']).sr.agg(['mean','std']).round(2).to_string());print('seq',d[d['mode'].eq('sequence')].groupby(['fraction','aux','memory','reset','env','order']).sr.mean().round(2).to_string());print('params',tf[tf.group.eq(group)].groupby(['aux','memory','reset_memory']).n_params.unique().to_string());print('invisible',d[(d['mode']=='fresh')&(d['fraction'].isin([20,100]))].groupby(['fraction','aux','memory','reset','env']).invis.mean().mul(100).round(2).to_string());print('training',tf[tf.group.eq(group)].groupby(['fraction','aux','memory','reset_memory']).test_acc.agg(['mean','std']).round(4).to_string())
 else:
  print(d[(d.variant=='film')&(d.aug=='joint')].groupby(['env','order','method'])[['sr','steps','interventions']].mean().round(2).to_string());print('all jobs win', (d.pivot(index=['tag','env','order','seed'],columns='method',values='sr')['cycle']>d.pivot(index=['tag','env','order','seed'],columns='method',values='sr')['random_top2']).value_counts().to_dict());print('global',d.groupby('method')[['sr','steps','interventions']].mean().round(3).to_string())
