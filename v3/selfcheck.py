"""Offline structural tests on the actual frozen trajectories; no simulator scores."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from v3.learn import Extended,data,labels
from v2.data import prepare,COLORS,TYPES,DATA,sha,read,epoch_data,ALL,HOLDOUT,pair
from v2.model import build_vocab
from v2.train import new_model,dump

def run(out):
    torch.set_num_threads(1);torch.manual_seed(0)
    v=build_vocab(['go to a '+c+' '+t for c in COLORS for t in TYPES]+['go to the red ball']);tr,va,te,rem=prepare(20);ds=data(tr,v);m=Extended(len(v)+1,aux=True,memory=True);m.eval();ix=np.array([0,1,2,3,4,21,111]);x,t,d,l,y,q=ds.batch(ix,True);z,h=m.batch(x,t,d,l);assert torch.allclose(q.sum(1),torch.ones(len(ix)))
    for i in range(len(ix)):
        hid=None
        for k in range(l[i]):p,hid=m.step(x[i:i+1,k],t[i:i+1,k],d[i:i+1,k],hid)
        assert torch.allclose(p,z[i:i+1],atol=1e-6)
    a=Extended(len(v)+1);b=new_model(v,'film',0,False);a.load_state_dict(b.state_dict());x,t,d,_,y,q=ds.batch(ix,False);assert torch.equal(a(x,t,d),b(x,t,d))
    reset=Extended(len(v)+1,memory=True,reset_memory=True);z,_=reset.batch(x,t,d);p,hid=reset.step(x,t,d,None);assert torch.allclose(p,z);p2,_=reset.step(x,t,d,hid);assert torch.allclose(p,p2)
    actual=labels(tr['images'],tr['missions']);assert (actual>=0).all() and torch.allclose(actual.sum(1),torch.ones(len(actual)))
    trh,_,_,_=prepare(20,'preserve');im,di,act,mi,cnt=epoch_data(trh,np.random.default_rng(221),'joint','preserve');assert all(pair(x) not in HOLDOUT for x in mi);assert len(act)==len(trh['acts']);assert torch.allclose(labels(im,mi).sum(1),torch.ones(len(act)))
    ret={'status':'PASS','data_sha256':{f.name:sha(f) for f in DATA.glob('*') if f.is_file()},'n_train_episodes':len(tr['ep_steps']),'n_train_transitions':len(tr['acts']),'torch':torch.__version__,'checks':['visible target label probability mass sums to 1','causal prefix and streaming step logits agree','raw forward bitwise equal to existing model','same-capacity reset memory ignores prior hidden state','held-out combinations excluded from remapped augmentation','transitions unchanged'],'real_simulator_evaluated':False};dump(out,ret);print(json.dumps(ret,indent=2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);x=a.parse_args();run(x.out)
