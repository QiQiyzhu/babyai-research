"""Strict geometry protocol on frozen experts and independently generated test maps."""
import argparse, collections, json, random
from pathlib import Path
import numpy as np
from v2.data import DATA, HOLDOUT, read, episode_map, pair, sha, take
from v2.train import dump

def prepare(path, scan=24000):
    from v2.sim import new_env, reset, key_layout, check_original, goal_pairs
    p,t,s=read(); ep=episode_map(p); et=episode_map(t)
    e=new_env('s6n3'); groups=collections.defaultdict(list); hsrc={}; test_h={}
    try:
        for seed,(sl,m) in ep.items():
            check_original(reset(e,seed),p,sl,m); h=key_layout(e.unwrapped);hsrc[seed]=h;groups[h].append(seed)
        for seed,(sl,m) in et.items():
            check_original(reset(e,seed),t,sl,m);test_h[seed]=key_layout(e.unwrapped)
        blocked=set(test_h.values()); candidates={q:{} for q in sorted(HOLDOUT)}
        for seed in range(8400000,8400000+scan):
            obs=reset(e,seed);q=pair(obs['mission'])
            if q not in HOLDOUT:continue
            h=key_layout(e.unwrapped)
            if h in blocked or h in candidates[q]:continue
            counts=goal_pairs(e.unwrapped);alt=sorted(a for a,n in counts.items() if n==1 and a not in HOLDOUT)
            if not alt or counts[q]!=1:continue
            other=alt[int(np.random.default_rng(seed+13).integers(len(alt)))];candidates[q][h]={'seed':seed,'target':list(q),'seen_target':list(other),'mission':obs['mission'],'geometry':h}
        eligible={h:[i for i in g if pair(ep[i][1]) not in HOLDOUT] for h,g in groups.items() if h not in blocked}
        eligible={h:g for h,g in eligible.items() if g};best=None
        for attempt in range(12):
            rng=random.Random(4600+attempt);used=set(blocked);ood=[];remaining=len(eligible)
            ranked={q:sorted(candidates[q],key=lambda h:(len(groups.get(h,[])),rng.random())) for q in sorted(HOLDOUT)}
            try:
                for _ in range(100):
                    for q in sorted(HOLDOUT):
                        h=next(h for h in ranked[q] if h not in used and (h not in eligible or remaining>500));used.add(h);remaining-=h in eligible;ood.append(candidates[q][h])
            except StopIteration:continue
            vg=sorted(sorted(set(eligible)-used),key=lambda h:(len(groups[h]),rng.random()))[:500]
            if len(vg)!=500:continue
            val=[min(eligible[h]) for h in vg];reserved=used|set(vg);train=sorted(i for i,h in hsrc.items() if h not in reserved)
            if best is None or len(train)>len(best[0]):best=(train,val,ood)
        if best is None:
            dump(path.with_name('geometry-infeasible.json'),{'status':'INFEASIBLE_FOR_SCAN','source_groups':len(groups),'val_eligible_groups':len(eligible),'candidate_counts':{str(q):len(v) for q,v in candidates.items()},'scan':scan,'new_expert_calls':0});raise RuntimeError('Could not obtain 500 unique val and 300 balanced unique test geometries; no relaxed result')
        train,val,ood=best;order=train.copy();random.Random(2026).shuffle(order)
        Htr={hsrc[i] for i in train};Hv={hsrc[i] for i in val};Ho={x['geometry'] for x in ood};He=set(test_h.values())
        assert len(val)==len(Hv)==500 and len(ood)==len(Ho)==300 and not (Htr&Hv or Htr&Ho or Hv&Ho or Htr&He or Hv&He or Ho&He)
        assert train and set(train).isdisjoint(val) and collections.Counter(tuple(x['target']) for x in ood)=={q:100 for q in HOLDOUT}
        parked=sorted(set(ep)-set(train)-set(val));assert len(train)+len(val)+len(parked)+len(et)==5000
        out={'protocol':'strict D4 occupancy + start pose, original test-expert reserved separately; preserve remap train only','train_seeds':train,'train_order':order,'val_seeds':val,'parked_seeds':parked,'test_expert_seeds':list(et),'source_layout_hashes':{str(k):v for k,v in hsrc.items()},'test_expert_layout_hashes':{str(k):v for k,v in test_h.items()},'ood_scenes':ood,'train_unique_geometry':len(Htr),'val_unique_geometry':len(Hv),'ood_unique_geometry':len(Ho),'test_expert_unique_geometry':len(He),'scan':scan,'new_expert_calls':0,'formal_geometry_disjoint':True,'source_hashes':{f.name:sha(f) for f in DATA.glob('*') if f.is_file()}}
        dump(path,out);print('STRICT GEOMETRY',len(train),'train',len(val),'val',len(parked),'parked',len(ood),'fresh OOD',flush=True);return out
    finally:e.close()

def datasets(split,frac):
    p,t,s=read();order=split['train_order'];seeds=order[:int(len(order)*frac/100)];tr,remap=take(p,seeds,'preserve');va,_=take(p,split['val_seeds'],'strict')
    assert len(tr['ep_steps'])==len(seeds) and len(va['ep_steps'])==len(split['val_seeds']);assert not set(seeds)&set(split['val_seeds']);assert not (set(seeds)|set(split['val_seeds']))&set(t['ep_seeds']);return tr,va,t,remap

def audit(path, out):
    from v2.sim import new_env,replay_one,reset,key_layout,goal_pairs
    from v2.data import maps,ALL,transform
    split=json.loads(Path(path).read_text());p,t,s=read();ep=episode_map(p);et=episode_map(t);e=new_env('s6n3');rng=np.random.default_rng(55532);passed=collections.Counter()
    try:
        for i in split['train_order']:
            sl,m=ep[i];cp,tp=np.arange(6),np.arange(3)
            if pair(m) in HOLDOUT:cp,tp=maps(np.random.default_rng(83100+i),m,True,True,ALL-HOLDOUT)
            replay_one(e,i,p,sl,m,cp,tp,False);passed['preserve']+=1
            _,_,_,new=transform(p['images'][sl],p['dirs'][sl],p['acts'][sl],m,cp,tp)
            assert pair(new) not in HOLDOUT
            cp2,tp2=maps(rng,new,True,True,ALL-HOLDOUT);replay_one(e,i,p,sl,m,cp2[cp],tp2[tp],True);passed['remap_then_joint']+=1
            if passed['preserve']%500==0:print('geometry replay',dict(passed),flush=True)
        for data,em,seeds,label in ((p,ep,split['val_seeds'],'val'),(t,et,split['test_expert_seeds'],'test_expert')):
            for i in seeds:
                sl,m=em[i];replay_one(e,i,data,sl,m,np.arange(6),np.arange(3),False);passed[label]+=1
        for x in split['ood_scenes']:
            obs=reset(e,x['seed']);assert key_layout(e.unwrapped)==x['geometry'] and pair(obs['mission'])==tuple(x['target']);passed['ood_reset']+=1
        assert passed['preserve']==len(split['train_order'])==passed['remap_then_joint'] and passed['val']==500 and passed['test_expert']==300 and passed['ood_reset']==300
        dump(out,{'status':'PASS','split_sha256':sha(path),'counts':dict(passed),'new_expert_calls':0});print('geometry replay PASS',dict(passed),flush=True)
    finally:e.close()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--scan',type=int,default=24000);x=a.parse_args();assert not x.out.exists();prepare(x.out,x.scan)
