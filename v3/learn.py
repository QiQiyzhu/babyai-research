"""Auxiliary target prediction + causal recurrent memory; matched BC batches."""
import argparse, concurrent.futures as cf, json, math, multiprocessing as mp, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from v2.data import DATA,COLORS,TYPES,pair,epoch_data,sha,prepare
from v2.model import Model,build_vocab,encode_missions,preprocess_images
from v2.train import dump,new_model
from v3.geometry import datasets

class Extended(Model):
    def __init__(self,n_words,variant='film',aux=False,memory=False,reset_memory=False):
        super().__init__(n_words,variant=variant);self.aux=aux;self.memory=memory;self.reset_memory=reset_memory;assert not reset_memory or memory
        if aux:self.target_conv=nn.Conv2d(32,1,1);self.target_none=nn.Linear(100,1)
        if memory:self.gru=nn.GRU(100,64,batch_first=True);self.memory_proj=nn.Linear(64,100)
    def features(self,x,m,d):
        l=self.encode_language(m);h=F.relu(self.conv1(x));h=self.conv2(h);h=F.relu(self._film(self.film2,h,l) if self.variant=='film' else h);h=self.conv3(h);h=F.relu(self._film(self.film3,h,l) if self.variant=='film' else h);f=torch.cat([self.proj(h),l,F.one_hot(d,4).float()],-1);return f,h
    def step(self,x,m,d,hidden=None):
        f,h=self.features(x,m,d)
        if self.memory:
            v,hidden=self.gru(f[:,None],None if self.reset_memory else hidden);f=f+self.memory_proj(v[:,0])
        return self.head(f),hidden
    def batch(self,x,m,d,lengths=None):
        if lengths is None:
            f,h=self.features(x,m,d)
            if self.memory:
                assert self.reset_memory
                z,_=self.gru(f[:,None]);f=f+self.memory_proj(z[:,0])
        else:
            B,T=x.shape[:2];f,h=self.features(x.flatten(0,1),m.flatten(0,1),d.flatten(0,1));f=f.reshape(B,T,100);h=h.reshape(B,T,32,7,7);idx=torch.arange(B,device=x.device);last=lengths-1;z,_=self.gru(f);f=f[idx,last]+self.memory_proj(z[idx,last]);h=h[idx,last]
        logits=self.head(f);heat=torch.cat([self.target_conv(h).flatten(1),self.target_none(f)],-1) if self.aux else None;return logits,heat

def labels(a,missions):
    ids=[pair(m) for m in missions];c=np.array([COLORS.index(q[0]) for q in ids]);t=np.array([5+TYPES.index(q[1]) for q in ids]);mask=((a[...,0]==t[:,None,None])&(a[...,1]==c[:,None,None])).reshape(-1,49);n=mask.sum(1);out=np.zeros((len(a),50),np.float32);out[:,:49]=mask/np.maximum(n[:,None],1);out[:,49]=n==0;return torch.from_numpy(out)

class DS:
    def __init__(self,a,d,y,m,steps,vocab):
        self.x=preprocess_images(a);self.m=torch.from_numpy(encode_missions(m,vocab));self.d=torch.from_numpy(d.astype('int64'));self.y=torch.from_numpy(y.astype('int64'));self.q=labels(a,m);self.start=np.repeat(np.r_[0,np.cumsum(steps)[:-1]],steps);assert len(self.start)==len(y)
    def batch(self,ix,memory):
        ix=np.asarray(ix);y=self.y[ix];q=self.q[ix]
        if not memory:return self.x[ix],self.m[ix],self.d[ix],None,y,q
        lens=ix-self.start[ix]+1;offset=np.arange(int(lens.max()))[None,:];rows=np.minimum(self.start[ix,None]+offset,ix[:,None]);return self.x[rows],self.m[rows],self.d[rows],torch.from_numpy(lens),y,q

def data(d,vocab):return DS(d['images'],d['dirs'],d['acts'],d['missions'],d['ep_steps'],vocab)
@torch.no_grad()
def measure(model,ds):
    model.eval();n=len(ds.y);good=0;loss=0.;loc=0;locloss=0.
    for ix in np.array_split(np.arange(n),max(1,math.ceil(n/128))):
        x,m,d,l,y,q=ds.batch(ix,model.memory and not model.reset_memory);z,h=model.batch(x,m,d,l);good+=int((z.argmax(1)==y).sum());loss+=float(F.cross_entropy(z,y,reduction='sum'))
        if h is not None:loc+=int((q.gather(1,h.argmax(1)[:,None])>0).sum());locloss+=float(-(q*F.log_softmax(h,dim=1)).sum())
    return {'acc':good/n,'loss':loss/n,'n':n,'loc_acc':loc/n if model.aux else None,'loc_loss':locloss/n if model.aux else None}

def worker(j):
    torch.set_num_threads(1);seed=j['seed'];torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    out=Path(j['out']);tag=j['tag'];cp=out/'checkpoints'/f'{tag}.pt';rp=out/'records'/f'{tag}.json'
    if rp.exists():
        r=json.loads(rp.read_text());assert r['job']==j and sha(cp)==r['checkpoint_sha256'];return r
    if j['split']:
        assert sha(j['split'])==j['split_hash'];tr,va,te,rem=datasets(json.loads(Path(j['split']).read_text()),j['fraction']);proto='preserve'
    else:tr,va,te,rem=prepare(j['fraction'],'id','random');proto='id'
    vocab=build_vocab(['go to a '+c+' '+t for c in COLORS for t in TYPES]+['go to the red ball']);cfg={'n_words':len(vocab)+1,'variant':j['variant'],'aux':j['aux'],'memory':j['memory'],'reset_memory':j.get('reset_memory',False)}
    base=new_model(vocab,j['variant'],seed,False);torch.manual_seed(seed+932);model=Extended(**cfg);missing,unexpected=model.load_state_dict(base.state_dict(),strict=False);assert not unexpected and all(k.startswith(("target_","gru.","memory_proj.")) for k in missing)
    # Reset auxiliary and recurrent modules with independent streams so auxiliary
    # presence does not perturb recurrent initialization across paired arms.
    with torch.random.fork_rng(devices=[]):
        if model.aux:
            torch.manual_seed(seed+933);model.target_conv.reset_parameters();model.target_none.reset_parameters()
        if model.memory:
            torch.manual_seed(seed+934);model.gru.reset_parameters();model.memory_proj.reset_parameters()
    opt=torch.optim.Adam(model.parameters(),lr=.002);val=data(va,vocab);test=data(te,vocab);raw=data(tr,vocab);order=torch.Generator().manual_seed(seed);rng=np.random.default_rng(230000+seed);history=[];best=-1;bad=0;state=None;updates=0
    for epoch in range(1,j['epochs']+1):
        if j['aug']=='joint':a,d,y,m,count=epoch_data(tr,rng,'joint',proto,.5);ds=DS(a,d,y,m,tr['ep_steps'],vocab)
        else:ds=raw;count={'original':len(tr['ep_steps'])}
        model.train();ce=0.;auxloss=0.;n=len(ds.y)
        for ix in torch.randperm(n,generator=order).split(64):
            x,m,d,l,y,q=ds.batch(ix,model.memory and not model.reset_memory);z,h=model.batch(x,m,d,l);action=F.cross_entropy(z,y);loc=-(q*F.log_softmax(h,dim=1)).sum(1).mean() if h is not None else action.new_zeros(());loss=action+.2*loc;opt.zero_grad(set_to_none=True);loss.backward();opt.step();ce+=float(action.detach())*len(ix);auxloss+=float(loc.detach())*len(ix);updates+=1
        v=measure(model,val);history.append({'epoch':epoch,'train_loss':ce/n,'train_aux_loss':auxloss/n,'val_loss':v['loss'],'val_acc':v['acc'],'val_loc_acc':v['loc_acc'],'updates':updates,'transforms':count})
        if v['acc']>best+1e-9:best=v['acc'];best_epoch=epoch;bad=0;state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        else:
            bad+=1
            if bad>=5:break
    model.load_state_dict(state);cp.parent.mkdir(parents=True,exist_ok=True);torch.save({'model_config':cfg,'vocab':vocab,'state_dict':state,'tag':tag,'extended':True},cp)
    r={'job':j,'tag':tag,'n_train':len(tr['ep_steps']),'n_transitions':len(tr['acts']),'n_val':len(va['ep_steps']),'train_seeds':tr['ep_seeds'].tolist(),'val_seeds':va['ep_seeds'].tolist(),'n_remapped':len(rem),'checkpoint':str(cp.relative_to(out)),'checkpoint_sha256':sha(cp),'n_params':sum(x.numel() for x in model.parameters()),'epochs':len(history),'best_epoch':best_epoch,'best_val_acc':best,'val':measure(model,val),'test_expert':measure(model,test),'history':history,'new_expert_calls':0};dump(rp,r);return r

def run(out,split=None,workers=3,smoke=False):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);jobs=[]
    for frac in ([20] if smoke else ([20,50,100] if split else [20,35,50,65,100])):
        arms=[('concat','none',False,False),('film','none',False,False),('concat','joint',False,False),('film','joint',False,False)] if split else [('film','joint',False,False),('film','joint',True,False),('film','joint',False,True),('film','joint',True,True)]
        if smoke:arms=[('film','joint',True,True)]
        arms=[(*arm,False) for arm in arms]
        if not smoke and not split and frac in (20,50,100):arms.append(('film','joint',False,True,True))
        for variant,aug,aux,mem,reset_mem in arms:
            for seed in ([0] if smoke else [0,1,2]):
                tag=f'{variant}-{aug}-aux{int(aux)}-mem{int(mem)}-reset{int(reset_mem)}-f{frac}-s{seed}';jobs.append(dict(out=str(out),split=str(Path(split).resolve()) if split else None,split_hash=sha(split) if split else None,tag=tag,seed=seed,variant=variant,aug=aug,aux=aux,memory=mem,reset_memory=reset_mem,fraction=frac,epochs=2 if smoke else 30))
    manifest={'jobs':jobs,'data':{f.name:sha(f) for f in DATA.glob('*') if f.is_file()},'torch':torch.__version__,'code_sha256':sha(__file__),'selection':'validation action accuracy only','smoke':smoke};mf=out/'manifest.json'
    if mf.exists():assert json.loads(mf.read_text())==manifest,'manifest changed'
    else:dump(mf,manifest)
    with cf.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for f in cf.as_completed([pool.submit(worker,j) for j in jobs]):
            r=f.result();print('TRAIN',r['tag'],r['best_val_acc'],r['test_expert']['acc'],flush=True)
    dump(out/'complete.json',{'jobs':len(jobs),'new_expert_calls':0,'smoke':smoke})

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--split');a.add_argument('--workers',type=int,default=3);a.add_argument('--smoke',action='store_true');x=a.parse_args();run(x.out,x.split,x.workers,x.smoke)
