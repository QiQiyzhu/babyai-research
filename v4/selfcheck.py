"""Deterministic local checks. Never claim these are closed-loop results."""
import torch
from v2.data import COLORS,TYPES
from v2.model import build_vocab
from v4.model import build
from v3.learn import Extended
from v2.train import new_model


def run():
    torch.set_num_threads(1);v=build_vocab(['go to a '+c+' '+t for c in COLORS for t in TYPES]+['go to the red ball']);seed=0
    c,f,a=[build(v,k,seed,False,False,False) for k in ('concat','film','attention')]
    sizes={k:sum(p.numel() for p in m.parameters()) for k,m in [('concat',c),('film',f),('attention',a)]}
    assert sizes['film']==sizes['attention'] and sizes['film']-sizes['concat']==4224
    for name,p in c.state_dict().items():assert torch.equal(p,f.state_dict()[name]) and torch.equal(p,a.state_dict()[name]),name
    torch.manual_seed(41);x=torch.rand(3,3,7,7);m=torch.randint(1,len(v)+1,(3,5));d=torch.tensor([0,1,3]);z,_=a.batch(x,m,d);assert z.shape==(3,7);z.square().mean().backward()
    for gate in (a.attn2,a.attn3):assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())
    with torch.no_grad():
        for w in a.attention_maps(x,m):assert w.shape==(3,7,7) and torch.allclose(w.sum((1,2)),torch.ones(3),atol=1e-6)
        old=new_model(v,'film',seed,False);assert torch.equal(f.step(x,m,d)[0],old(x,m,d))
        full=build(v,'film',seed,True,True,False);reset=build(v,'film',seed,True,True,True);assert all(torch.equal(w,reset.state_dict()[k]) for k,w in full.state_dict().items())
        # The reset variant has identical weights but must discard hidden state.
        zz,h=reset.step(x,m,d);zz2,_=reset.step(x,m,d,h);assert torch.equal(zz,zz2)
        x2=x[:,None].repeat(1,3,1,1,1);m2=m[:,None].repeat(1,3,1);d2=d[:,None].repeat(1,3);lens=torch.tensor([1,2,3]);zb,hb=full.batch(x2,m2,d2,lens)
        for i,l in enumerate(lens.tolist()):
            h=None
            for t in range(l):z,h=full.step(x2[i:i+1,t],m2[i:i+1,t],d2[i:i+1,t],h)
            assert torch.allclose(z[0],zb[i],atol=1e-6,rtol=1e-5)
        assert hb.shape==(3,50)
    return {'status':'PASS','params':sizes,'shared_init':True,'attention_weights_and_gradients':True,'original_film_equivalence':True,'gru_reset_and_causal_prefix':True,'scope':'tensor checks, not simulator integration'}
