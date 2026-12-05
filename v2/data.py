"""Frozen dataset handling: episode-level, train-only symmetry augmentation.
Never calls BabyAIBot. NPZ contains object arrays; load only trusted project data.
"""
import hashlib,json,os
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/main-v1'
COLORS=('red','green','blue','purple','yellow','grey')
TYPES=('key','ball','box')
HOLDOUT={('red','key'),('green','box'),('yellow','ball')}
ALL={(c,t) for c in COLORS for t in TYPES}
FRACTIONS=(20,35,50,65,100)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pair(m):
    w=str(m).split()
    if len(w)!=5 or w[:2]!=['go','to'] or w[2] not in ('a','the') or (w[3],w[4]) not in ALL:raise ValueError(f'Unsupported mission {m!r}')
    return w[3],w[4]

def read():
    with np.load(DATA/'demos_s6n3_pool4700.npz',allow_pickle=True) as x:p={k:x[k] for k in x.files}
    with np.load(DATA/'test_expert_s6n3_300.npz',allow_pickle=True) as x:t={k:x[k] for k in x.files}
    s=json.loads((DATA/'splits.json').read_text());return p,t,s

def episode_map(p):
    pos=0;out={}
    for seed,n,m in zip(p['ep_seeds'],p['ep_steps'],p['ep_mission']):
        i=int(seed);n=int(n);assert i not in out and n>0
        rows=slice(pos,pos+n);assert all(str(x)==str(m) for x in p['missions'][rows]);pair(m)
        out[i]=(rows,str(m));pos+=n
    assert pos==len(p['acts']);return out

def transform(images,dirs,acts,mission,cp,tp,mirror=False):
    """Global permutations of distractors, with exact mission and action mapping.
    Local MiniGrid observations are x-first. World X reflection swaps E/W.
    No changes to walls, unseen, empty, direction-independent state channel.
    """
    assert sorted(cp.tolist())==list(range(6)) and sorted(tp.tolist())==list(range(3))
    a=images.copy();mask=np.isin(images[...,0],(5,6,7))
    a[...,1][mask]=cp[images[...,1][mask]]
    a[...,0][mask]=5+tp[images[...,0][mask]-5]
    c,t=pair(mission);w=mission.split();w[3]=COLORS[int(cp[COLORS.index(c)])];w[4]=TYPES[int(tp[TYPES.index(t)])]
    d=dirs.copy();y=acts.copy()
    if mirror:
        a=np.flip(a,axis=1).copy();d=(2-d)%4;y=np.where(acts==0,1,np.where(acts==1,0,acts)).astype(acts.dtype)
    return a,d,y,' '.join(w)

def maps(rng,mission,color,type_,allowed=None,target=None):
    c,t=pair(mission)
    # choose legal permutations without changing the target article or equivalence relations
    for _ in range(300):
        cp=rng.permutation(6) if color else np.arange(6);tp=rng.permutation(3) if type_ else np.arange(3)
        q=(COLORS[cp[COLORS.index(c)]],TYPES[tp[TYPES.index(t)]])
        if (allowed is None or q in allowed) and (target is None or q==target):return cp,tp
    # deterministic feasible mapping fallback (swap desired attributes)
    choices=sorted(q for q in (ALL if allowed is None else allowed) if (color or q[0]==c) and (type_ or q[1]==t) and (target is None or q==target))
    if not choices:raise ValueError('No allowed transformation')
    q=choices[int(rng.integers(len(choices)))];cp=np.arange(6);tp=np.arange(3)
    i,j=COLORS.index(c),COLORS.index(q[0]);cp[i],cp[j]=cp[j],cp[i]
    i,j=TYPES.index(t),TYPES.index(q[1]);tp[i],tp[j]=tp[j],tp[i]
    return cp,tp

def spatial_key(image):
    # Observation-based proxy, not proof of unique full maps.
    return np.where(np.isin(image[...,0],(5,6,7)),5,image[...,0]).astype('uint8').tobytes()

def order_diverse(p,order):
    ep=episode_map(p);buckets=defaultdict(list)
    for s in order:
        sl,_=ep[s];buckets[spatial_key(p['images'][sl.start])].append(s)
    # bucket order and within-bucket order inherit frozen random train_order
    return [b[i] for i in range(max(map(len,buckets.values()))) for b in buckets.values() if i<len(b)]

def take(p,seeds,protocol='id'):
    ep=episode_map(p);out={k:[] for k in ('images','dirs','acts','missions','ep_seeds','ep_mission','ep_steps')};remaps=[]
    for seed in seeds:
        sl,m=ep[int(seed)];a,d,y=p['images'][sl],p['dirs'][sl],p['acts'][sl]
        if protocol=='strict' and pair(m) in HOLDOUT:continue
        if protocol=='preserve' and pair(m) in HOLDOUT:
            cp,tp=maps(np.random.default_rng(83100+int(seed)),m,True,True,ALL-HOLDOUT)
            old=m;a,d,y,m=transform(a,d,y,m,cp,tp);remaps.append({'seed':int(seed),'old':old,'new':m,'cp':cp.tolist(),'tp':tp.tolist()})
        out['images'].append(a);out['dirs'].append(d);out['acts'].append(y);out['missions'].extend([m]*len(y));out['ep_seeds'].append(int(seed));out['ep_mission'].append(m);out['ep_steps'].append(len(y))
    for k in ('images','dirs','acts'):out[k]=np.concatenate(out[k])
    for k in ('missions','ep_seeds','ep_mission','ep_steps'):out[k]=np.array(out[k])
    return out,remaps

def epoch_data(base,rng,aug,protocol='id',prob=.5):
    """One version per episode per epoch, no increased sample count."""
    imgs=base['images'].copy();dirs=base['dirs'].copy();acts=base['acts'].copy();ms=base['missions'].astype(object).copy();counts=Counter();pos=0
    spatial=aug in ('space','joint');color=aug in ('color','semantic','joint');type_=aug in ('type','semantic','joint')
    allowed=None if protocol=='id' else ALL-HOLDOUT
    for m,n in zip(base['ep_mission'],base['ep_steps']):
        n=int(n);sl=slice(pos,pos+n);pos+=n
        s=spatial and rng.random()<prob;sem=(color or type_) and rng.random()<prob
        if not (s or sem):counts['original']+=1;continue
        cp,tp=maps(rng,str(m),color and sem,type_ and sem,allowed)
        a,d,y,new=transform(imgs[sl],dirs[sl],acts[sl],str(m),cp,tp,s)
        imgs[sl],dirs[sl],acts[sl],ms[sl]=a,d,y,new
        counts['joint' if s and sem else 'space' if s else 'semantic']+=1
    assert pos==len(acts) and sum(counts.values())==len(base['ep_steps'])
    if allowed is not None:assert not any(pair(m) in HOLDOUT for m in ms)
    return imgs,dirs,acts,ms,dict(counts)

def prepare(frac,protocol='id',sampler='random'):
    p,t,s=read();split=os.environ.get('BABYAI_V2_SPLIT');s=json.loads(Path(split).read_text()) if split else s;order=list(s['train_order']);ep=episode_map(p)
    assert set(order)==set(s['train_seeds']);assert not set(order)&set(s['val_seeds']);assert not (set(order)|set(s['val_seeds']))&set(t['ep_seeds'])
    assert len(order)+len(s['val_seeds'])+len(t['ep_seeds'])==5000
    if sampler=='diverse':order=order_diverse(p,order)
    if protocol=='strict':order=[i for i in order if pair(ep[i][1]) not in HOLDOUT]
    seeds=order[:int(len(order)*frac/100)]
    train,remaps=take(p,seeds,protocol)
    val,_=take(p,s['val_seeds'],'strict' if protocol!='id' else 'id')
    return train,val,t,remaps

if __name__=='__main__':
    p,t,s=read();ep=episode_map(p);assert set(np.unique(p['acts']))=={0,1,2}
    out={'source_hashes':{f.name:sha(f) for f in DATA.glob('*') if f.is_file()},'expert_episodes':5000,'new_expert_calls':0,'status':'array-level checks only; simulator replay still required','checks':[],'fractions':{}}
    for f in FRACTIONS:
        tr,v,t,rem=prepare(f);out['fractions'][str(f)]={'episodes':len(tr['ep_steps']),'transitions':len(tr['acts']),'target_pairs':len(set(map(pair,tr['ep_mission']))),'initial_layouts':len({spatial_key(tr['images'][i]) for i in np.r_[0,np.cumsum(tr['ep_steps'])[:-1]]})}
    rng=np.random.default_rng(3201);n=0
    for seed in s['train_order']:
        sl,m=ep[seed];a,d,y=p['images'][sl],p['dirs'][sl],p['acts'][sl];cp,tp=maps(rng,m,True,True);b,e,z,q=transform(a,d,y,m,cp,tp,True);aa,dd,yy,mm=transform(b,e,z,q,np.argsort(cp),np.argsort(tp),True)
        assert np.array_equal(a,aa) and np.array_equal(d,dd) and np.array_equal(y,yy) and m==mm
        c,o=pair(m);c2,o2=pair(q);orig=(a[...,0]==5+TYPES.index(o))&(a[...,1]==COLORS.index(c));new=(b[...,0]==5+TYPES.index(o2))&(b[...,1]==COLORS.index(c2));assert np.array_equal(np.flip(orig,axis=1),new)
        n+=len(a)
    out['checks'].append({'name':'inverse transform and visible target mask correspondence','episodes':len(s['train_order']),'transitions':n,'passed':True})
    tr,va,te,re=prepare(100,'preserve');assert len(tr['ep_steps'])==4200 and len(re)==695 and len(va['ep_steps'])==406
    assert not any(pair(m) in HOLDOUT for m in tr['ep_mission'])
    for mode in ('space','color','type','semantic','joint'):
        a,d,y,m,counts=epoch_data(tr,np.random.default_rng(11),mode,'preserve',1.0);assert len(y)==len(tr['acts']);out['checks'].append({'name':mode+' heldout whitelist','passed':True,'episodes':sum(counts.values())})
    out['preserve']={'train_episodes':len(tr['ep_steps']),'remapped':len(re),'val_episodes':len(va['ep_steps']),'test_expert_heldout':sum(pair(m) in HOLDOUT for m in te['ep_mission'])}
    print(json.dumps(out,indent=2));
