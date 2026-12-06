"""Parameter-matched language-conditioned spatial attention and V3 extensions.
Attention is a replacement for FiLM, not an extra stack on top of FiLM.
The flattened spatial representation, language encoder and action head stay fixed.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from v3.learn import Extended
from v2.train import new_model

class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.query=nn.Linear(32,32)
        self.key=nn.Conv2d(32,32,1)
    def weights(self,h,l):
        score=(self.key(h)*self.query(l)[:,:,None,None]).sum(1)/math.sqrt(32)
        return score.flatten(1).softmax(1).reshape_as(score)
    def forward(self,h,l):
        a=self.weights(h,l)
        # Uniform attention is identity; a residual path retains obstacle information.
        return h*(.5+.5*h.shape[-2]*h.shape[-1]*a[:,None])

class V4Model(Extended):
    def __init__(self,n_words,variant='film',aux=False,memory=False,reset_memory=False):
        assert variant in ('concat','film','attention')
        super().__init__(n_words,variant='concat' if variant=='attention' else variant,aux=aux,memory=memory,reset_memory=reset_memory)
        self.variant=variant
        if variant=='attention':
            self.attn2=SpatialGate();self.attn3=SpatialGate()
    def features(self,x,m,d):
        if self.variant!='attention':return super().features(x,m,d)
        l=self.encode_language(m)
        h=F.relu(self.conv1(x));h=F.relu(self.attn2(self.conv2(h),l));h=F.relu(self.attn3(self.conv3(h),l))
        f=torch.cat([self.proj(h),l,F.one_hot(d,4).float()],-1)
        return f,h
    def attention_maps(self,x,m):
        assert self.variant=='attention'
        l=self.encode_language(m);h=self.conv2(F.relu(self.conv1(x)))
        a=self.attn2.weights(h,l);h=self.conv3(F.relu(self.attn2(h,l)));b=self.attn3.weights(h,l)
        return a,b

def build(vocab,variant,seed,aux,memory,reset_memory):
    base=new_model(vocab,'concat' if variant=='attention' else variant,seed,False)
    torch.manual_seed(seed+932)
    model=V4Model(len(vocab)+1,variant,aux,memory,reset_memory)
    missing,unexpected=model.load_state_dict(base.state_dict(),strict=False)
    assert not unexpected and all(k.startswith(('target_','gru.','memory_proj.','attn2.','attn3.')) for k in missing)
    with torch.random.fork_rng(devices=[]):
        if aux:
            torch.manual_seed(seed+933);model.target_conv.reset_parameters();model.target_none.reset_parameters()
        if memory:
            torch.manual_seed(seed+934);model.gru.reset_parameters();model.memory_proj.reset_parameters()
        if variant=='attention':
            torch.manual_seed(seed+100000)
            for gate in (model.attn2,model.attn3):gate.query.reset_parameters();gate.key.reset_parameters()
    return model
