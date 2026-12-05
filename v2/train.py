"""Reproducible offline BC experiment runner. No simulator imports or expert calls."""
from __future__ import annotations
import argparse,concurrent.futures as cf,hashlib,json,math,os,platform,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from .data import DATA,ROOT,COLORS,TYPES,HOLDOUT,ALL,FRACTIONS,read,prepare,pair,epoch_data,sha,spatial_key
from .model import Model,build_vocab,encode_missions,preprocess_images

def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def tensors(a,d,y,m,vocab):return (preprocess_images(a),torch.from_numpy(encode_missions(m,vocab)),torch.from_numpy(d.astype('int64')),torch.from_numpy(y.astype('int64')))
def td(d,vocab):return tensors(d['images'],d['dirs'],d['acts'],d['missions'],vocab)
@torch.no_grad()
def measure(model,ds,device,subset=None):
    model.eval();indices=np.arange(len(ds[-1])) if subset is None else np.flatnonzero(subset)
    if not len(indices):return {'n':0,'acc':None,'loss':None}
    good=0;loss=0.
    for ix in np.array_split(indices,max(1,math.ceil(len(indices)/512))):
        x,m,d,y=(v[ix].to(device) for v in ds);z=model(x,m,d);good+=int((z.argmax(-1)==y).sum());loss+=float(F.cross_entropy(z,y,reduction='sum'))
    return {'n':len(indices),'acc':good/len(indices),'loss':loss/len(indices)}
def new_model(vocab,variant,seed,identity,hidden=128):
    # Exact shared common-layer initialization from an independent concat instance.
    torch.manual_seed(seed);base=Model(len(vocab)+1,hidden=hidden,variant='concat')
    if variant=='concat':return base
    torch.manual_seed(seed+100000);model=Model(len(vocab)+1,hidden=hidden,variant=variant);model.load_state_dict(base.state_dict(),strict=False)
    if identity:
        for layer in (model.film2,model.film3):torch.nn.init.zeros_(layer.weight);torch.nn.init.zeros_(layer.bias)
    return model

def worker(job):
    protocol,variant,aug,frac,seed,sampler,identity,hidden,out,device,threads=job
    torch.set_num_threads(threads);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.startswith('cuda'):torch.cuda.manual_seed_all(seed);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    tag=f'{protocol}-{variant}-{aug}-f{frac}-s{seed}-{sampler}-'+('identity' if identity else 'std')+f'-h{hidden}'
    out=Path(out);rp=out/'records'/f'{tag}.json';cp=out/'checkpoints'/f'{tag}.pt'
    if rp.exists() and cp.exists():
        r=json.loads(rp.read_text());assert r['checkpoint_sha256']==sha(cp);return r
    tr,va,te,remaps=prepare(frac,protocol,sampler)
    # fixed environment vocabulary declared from the task grammar, not from test labels
    vocab=build_vocab(['go to a '+c+' '+t for c in COLORS for t in TYPES]+['go to the red ball'])
    val=td(va,vocab);test=td(te,vocab);raw=td(tr,vocab)
    model=new_model(vocab,variant,seed,identity,hidden).to(device);opt=torch.optim.Adam(model.parameters(),lr=.002)
    order_rng=torch.Generator().manual_seed(seed);aug_rng=np.random.default_rng(230000+seed)
    best=-1.;best_epoch=0;bad=0;state=None;hist=[];updates=0;start=time.monotonic()
    for epoch in range(1,31):
        if aug=='none':ds=raw;count={'original':len(tr['ep_steps'])}
        else:
            x,d,y,m,count=epoch_data(tr,aug_rng,aug,protocol,.5);ds=tensors(x,d,y,m,vocab)
        model.train();loss=0.;n=len(ds[-1]);order=torch.randperm(n,generator=order_rng)
        for ix in order.split(64):
            x,m,d,y=(v[ix].to(device) for v in ds);opt.zero_grad(set_to_none=True);l=F.cross_entropy(model(x,m,d),y);l.backward();opt.step();loss+=float(l.detach())*len(ix);updates+=1
        v=measure(model,val,device);hist.append({'epoch':epoch,'train_loss':loss/n,'val_loss':v['loss'],'val_acc':v['acc'],'updates':updates,'episode_transforms':count})
        if v['acc']>best+1e-9:
            best=v['acc'];best_epoch=epoch;bad=0;state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}
        else:
            bad+=1
            if bad>=5:break
    model.load_state_dict(state);model.eval()
    # expert test is action prediction only, never used for model/augmentation selection
    ood=np.array([pair(m) in HOLDOUT for m in te['missions']]);test_result=measure(model,test,device);test_seen=measure(model,test,device,~ood);test_held=measure(model,test,device,ood)
    cp.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':state,'vocab':vocab,'model_config':{'variant':variant,'n_words':len(vocab)+1,'emb':32,'vis':64,'hidden':hidden},'tag':tag},cp)
    r={'tag':tag,'protocol':protocol,'variant':variant,'augmentation':aug,'fraction':frac,'seed':seed,'sampler':sampler,'identity_init':identity,'hidden':hidden,'n_params':sum(p.numel() for p in model.parameters()),'n_train_episodes':len(tr['ep_steps']),'n_train_transitions':len(tr['acts']),'n_val_episodes':len(va['ep_steps']),'n_val_transitions':len(va['acts']),'n_test_expert_episodes':len(te['ep_steps']),'train_seeds':tr['ep_seeds'].tolist(),'val_seeds':va['ep_seeds'].tolist(),'remaps':remaps,'best_epoch':best_epoch,'best_val_acc':best,'test_expert':test_result,'test_expert_seen':test_seen,'test_expert_heldout':test_held,'epochs':len(hist),'updates':updates,'history':hist,'new_expert_calls':0,'split_sha256':sha(os.environ.get('BABYAI_V2_SPLIT',DATA/'splits.json')),'seconds':round(time.monotonic()-start,2),'checkpoint':str(cp.relative_to(out)),'checkpoint_sha256':sha(cp),'status':'offline training; no closed-loop result'}
    dump(rp,r);return r

def main():
    a=argparse.ArgumentParser();a.add_argument('--run',default='main-v2-pilot');a.add_argument('--fractions',type=int,nargs='+',default=[20]);a.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a.add_argument('--protocol',choices=['id','strict','preserve'],default='id');a.add_argument('--arms',nargs='+',default=['concat:none','film:none','concat:joint','film:joint']);a.add_argument('--samplers',nargs='+',choices=['random','diverse'],default=['random']);a.add_argument('--workers',type=int,default=3);a.add_argument('--threads',type=int,default=1);a.add_argument('--device',default='cpu');a.add_argument('--split',help='Geometry-audited split JSON created by v2.sim prepare');args=a.parse_args();assert set(args.fractions)<=set(FRACTIONS)
    if args.split:
        path=str(Path(args.split).resolve());os.environ['BABYAI_V2_SPLIT']=path
        split=json.loads(Path(path).read_text());assert len(split['train_seeds'])==4200 and len(split['val_seeds'])==500 and 'source_layout_hashes' in split
        hashes=split['source_layout_hashes'];assert not {hashes[str(i)] for i in split['train_seeds']}&{hashes[str(i)] for i in split['val_seeds']}
    else:os.environ.pop('BABYAI_V2_SPLIT',None)
    out=ROOT/'runs'/args.run;out.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for f in args.fractions:
        for arm in args.arms:
            variant,aug,*extra=arm.split(':');assert variant in ('concat','film') and aug in ('none','space','color','type','semantic','joint');identity='identity' in extra;hidden=167 if 'matched' in extra else 128
            for sampler in args.samplers:
                for seed in args.seeds:jobs.append((args.protocol,variant,aug,f,seed,sampler,identity,hidden,str(out),args.device,args.threads))
    spec={'jobs':[list(x[:8]) for x in jobs],'data_hashes':{p.name:sha(p) for p in DATA.glob('*') if p.is_file()},'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'expert_budget':5000,'new_expert_calls':0,'training':{'epochs_max':30,'patience':5,'lr':.002,'batch':64,'checkpoint':'val action accuracy only','common_init':'shared','p_space':.5,'p_semantic':.5},'status':'offline; no simulator validation; do not substitute action accuracy for success rate'}
    if args.split:spec['geometry_split_sha256']=sha(path)
    mf=out/'manifest.json'
    if mf.exists():assert json.loads(mf.read_text())==spec,'Use a new run id for changed configuration'
    else:dump(mf,spec)
    results=[];print(f'{len(jobs)} conditions',flush=True)
    if args.workers==1:
        for job in jobs:
            r=worker(job);results.append(r);print(r['tag'],r['best_val_acc'],r['test_expert']['acc'],r['seconds'],flush=True)
    else:
        import multiprocessing as mp
        with cf.ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
            for fut in cf.as_completed([pool.submit(worker,j) for j in jobs]):
                r=fut.result();results.append(r);print(r['tag'],r['best_val_acc'],r['test_expert']['acc'],r['seconds'],flush=True)
    assert len(results)==len(jobs) and len({r['tag'] for r in results})==len(jobs)
    dump(out/'complete.json',{'conditions':len(results),'records':sorted(r['tag'] for r in results),'new_expert_calls':0,'status':'offline complete'})
if __name__=='__main__':main()
