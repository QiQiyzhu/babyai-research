"""Matched training for v4. Reuses V3 episode-causal batching and labels."""
import concurrent.futures as cf, json, multiprocessing as mp, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from v2.data import DATA,COLORS,TYPES,HOLDOUT,pair,epoch_data,sha,prepare
from v2.model import build_vocab
from v2.train import dump
from v3.geometry import datasets
from v3.learn import DS,data,measure
from v4.model import build


def jobs_for(out,split,profile):
    out=Path(out).resolve();split=Path(split).resolve();jobs=[]
    def add(family,f,seed,variant,aug,aux=False,memory=False,reset=False):
        strict=family=='strict';tag=f'{family}-{variant}-{aug}-a{int(aux)}-m{int(memory)}-r{int(reset)}-f{f}-s{seed}'
        jobs.append(dict(out=str(out),tag=tag,family=family,fraction=f,seed=seed,variant=variant,aug=aug,aux=aux,memory=memory,reset_memory=reset,split=str(split) if strict else None,split_hash=sha(split) if strict else None,epochs=2 if profile=='smoke' else 30))
    if profile=='smoke':
        for variant in ('concat','film','attention'):add('fusion',20,0,variant,'joint')
        for a,m,r in ((False,False,False),(True,True,False),(True,True,True)):add('strict',20,0,'film','joint',a,m,r)
    else:
        for f in ([20,35,50,65,100] if profile=='full' else [20,50,100]):
            for seed in (0,1,2):
                for variant in ('concat','film','attention'):
                    for aug in ('none','joint'):add('fusion',f,seed,variant,aug)
        for f in (20,50,100):
            for seed in (0,1,2):
                for a,m,r in ((False,False,False),(True,False,False),(False,True,False),(True,True,False),(True,True,True)):
                    add('strict',f,seed,'film','joint',a,m,r)
    return jobs

def worker(j):
    torch.set_num_threads(1);seed=j['seed'];torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    out=Path(j['out']);tag=j['tag'];cp=out/'checkpoints'/f'{tag}.pt';rp=out/'records'/f'{tag}.json'
    if rp.exists():
        r=json.loads(rp.read_text());assert r['job']==j and sha(cp)==r['checkpoint_sha256'];return r
    if j['split']:
        assert sha(j['split'])==j['split_hash'];tr,va,te,rem=datasets(json.loads(Path(j['split']).read_text()),j['fraction']);proto='preserve'
        assert not any(pair(m) in HOLDOUT for m in tr['ep_mission']) and not any(pair(m) in HOLDOUT for m in va['ep_mission'])
    else:tr,va,te,rem=prepare(j['fraction'],'id','random');proto='id'
    vocab=build_vocab(['go to a '+c+' '+t for c in COLORS for t in TYPES]+['go to the red ball'])
    cfg={'n_words':len(vocab)+1,'variant':j['variant'],'aux':j['aux'],'memory':j['memory'],'reset_memory':j['reset_memory']}
    model=build(vocab,j['variant'],seed,j['aux'],j['memory'],j['reset_memory']);opt=torch.optim.Adam(model.parameters(),lr=.002)
    val=data(va,vocab);test=data(te,vocab);raw=data(tr,vocab);order=torch.Generator().manual_seed(seed);rng=np.random.default_rng(230000+seed)
    history=[];best=-1;bad=0;state=None;updates=0;start=time.monotonic()
    for epoch in range(1,j['epochs']+1):
        if j['aug']=='joint':a,d,y,m,count=epoch_data(tr,rng,'joint',proto,.5);ds=DS(a,d,y,m,tr['ep_steps'],vocab)
        else:ds=raw;count={'original':len(tr['ep_steps'])}
        model.train();ce=auxloss=0.;n=len(ds.y)
        for ix in torch.randperm(n,generator=order).split(64):
            x,m,d,l,y,q=ds.batch(ix,model.memory and not model.reset_memory);z,h=model.batch(x,m,d,l);action=F.cross_entropy(z,y);loc=-(q*F.log_softmax(h,dim=1)).sum(1).mean() if h is not None else action.new_zeros(())
            loss=action+.2*loc;opt.zero_grad(set_to_none=True);loss.backward();opt.step();ce+=float(action.detach())*len(ix);auxloss+=float(loc.detach())*len(ix);updates+=1
        v=measure(model,val);history.append({'epoch':epoch,'train_loss':ce/n,'train_aux_loss':auxloss/n,'val_loss':v['loss'],'val_acc':v['acc'],'val_loc_acc':v['loc_acc'],'updates':updates,'transforms':count})
        if v['acc']>best+1e-9:best=v['acc'];best_epoch=epoch;bad=0;state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        else:
            bad+=1
            if bad>=5:break
    model.load_state_dict(state);cp.parent.mkdir(parents=True,exist_ok=True)
    tmp=cp.with_suffix('.tmp');torch.save({'model_config':cfg,'vocab':vocab,'state_dict':state,'tag':tag,'extended':True,'v4':True},tmp);tmp.replace(cp)
    r={'job':j,'tag':tag,'n_train':len(tr['ep_steps']),'n_transitions':len(tr['acts']),'n_val':len(va['ep_steps']),'train_seeds':tr['ep_seeds'].tolist(),'val_seeds':va['ep_seeds'].tolist(),'n_remapped':len(rem),'checkpoint':str(cp.relative_to(out)),'checkpoint_sha256':sha(cp),'n_params':sum(x.numel() for x in model.parameters()),'epochs':len(history),'best_epoch':best_epoch,'best_val_acc':best,'val':measure(model,val),'test_expert':measure(model,test),'history':history,'seconds':round(time.monotonic()-start,2),'new_expert_calls':0}
    dump(rp,r);return r

def run(out,split,profile,workers):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);jobs=jobs_for(out,split,profile)
    manifest={'jobs':jobs,'data':{f.name:sha(f) for f in DATA.glob('*') if f.is_file()},'torch':torch.__version__,'numpy':np.__version__,'code':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},'selection':'validation action accuracy only','max_epochs':2 if profile=='smoke' else 30,'lr':.002,'batch_size':64,'patience':5,'aux_weight':.2,'new_expert_calls':0}
    mf=out/'manifest.json'
    if mf.exists():assert json.loads(mf.read_text())==manifest,'training manifest changed; use a new run'
    else:dump(mf,manifest)
    results=[]
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for f in cf.as_completed([pool.submit(worker,j) for j in jobs]):
            r=f.result();results.append(r);print('TRAIN',len(results),'/',len(jobs),r['tag'],'val',round(r['best_val_acc'],4),'expert',round(r['test_expert']['acc'],4),'params',r['n_params'],flush=True)
    assert len(results)==len(jobs) and len({r['tag'] for r in results})==len(jobs)
    dump(out/'complete.json',{'jobs':len(jobs),'new_expert_calls':0,'profile':profile})
    return results
