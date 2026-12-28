"""Full-prefix B150 model for the two Figure 2 gate trajectories.

Uses the same model implementation as the pinned archive adapter.
Training-only EMA buffers are intentionally absent.
"""
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


class Norm(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(c.hidden_size))
        self.eps=c.rms_norm_eps
    def forward(self,x):
        y=x.float()
        return (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+self.eps)).to(x.dtype)*self.weight

class Policy(nn.Module):
    def __init__(self,c):
        super().__init__()
        shape=(c.layers,c.loops,c.heads,c.loops)
        self.theta_k=nn.Parameter(torch.zeros(shape))
        self.theta_v=nn.Parameter(torch.zeros(shape))
        self.register_buffer('legal',torch.ones(c.loops,c.loops,dtype=torch.bool).tril())
    def read(self,layer,r,banks,kind):
        logits=(self.theta_k if kind==0 else self.theta_v)[layer,r]
        alpha=logits.masked_fill(~self.legal[r],-torch.inf).softmax(-1)
        return sum(alpha[:,s][None,:,None,None]*bank[kind] for s,bank in enumerate(banks))

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.c=c
        self.attn_in_norm=Norm(c)
        self.mlp_in_norm=Norm(c)
        self.attention=nn.Module()
        self.mlp=nn.Module()
        d,f=c.hidden_size,c.ffn_hidden_size
        for name in ('q_proj','k_proj','v_proj','o_proj'):
            setattr(self.attention,name,nn.Linear(d,d,bias=False))
        self.mlp.gate=nn.Linear(d,f,bias=False)
        self.mlp.up=nn.Linear(d,f,bias=False)
        self.mlp.down=nn.Linear(f,d,bias=False)

    def forward(self,x,cos,sin,mask,policy,index,r,banks):
        b,t,d=x.shape
        def heads(y):
            return y.view(b,t,self.c.heads,self.c.head_dim).transpose(1,2)
        def rope(y):
            a,z=y.chunk(2,-1)
            return y*cos+torch.cat((-z,a),-1)*sin
        a=self.attention
        y=self.attn_in_norm(x)
        q=rope(heads(a.q_proj(y)))
        banks.append((rope(heads(a.k_proj(y))),heads(a.v_proj(y))))
        k,v=(policy.read(index,r,banks,j) for j in (0,1))
        scores=(q@k.transpose(-2,-1))/math.sqrt(self.c.head_dim)
        # Each row has at least its own token.
        y=scores.masked_fill(~mask,-torch.inf).softmax(-1)@v
        x=x+a.o_proj(y.transpose(1,2).reshape(b,t,d))
        y=self.mlp_in_norm(x)
        return x+self.mlp.down(F.silu(self.mlp.gate(y))*self.mlp.up(y))

class SoftBank(nn.Module):
    def __init__(self,config):
        super().__init__()
        c=self.config=SimpleNamespace(**config)
        if (c.architecture,c.layers,c.loops,c.heads,c.head_dim,c.hidden_size,c.ffn_hidden_size,c.vocab_size,c.context_length,c.gate_temperature)!=( 'R4_SOFT_BANK_150M',12,4,12,64,768,3072,50257,4096,1.0):
            raise ValueError('expected B150 model')
        self.embedding=nn.Embedding(c.vocab_size,c.hidden_size)
        self.layers=nn.ModuleList(Block(c) for _ in range(c.layers))
        self.output_norm=Norm(c)
        self.update_norm=Norm(c)
        self.policy=Policy(c)
        freq=1.0/(10000.0**(torch.arange(0,c.head_dim,2).float()/c.head_dim))
        self.register_buffer('inv_freq',freq,persistent=False)

    def forward(self,input_ids,segment_ids=None,position_ids=None):
        x=self.embedding(input_ids)
        t=x.size(1)
        if not 0<t<=self.config.context_length:
            raise ValueError('context length')
        seq=torch.arange(t,device=x.device)
        if segment_ids is None:
            segment_ids=torch.zeros_like(input_ids)
        if position_ids is None:
            position_ids=seq.expand_as(input_ids)
        mask=((seq[:,None]>=seq[None,:]) & (segment_ids[:,:,None]==segment_ids[:,None,:]))[:,None]
        phase=position_ids.float().unsqueeze(-1)*self.inv_freq
        angles=torch.cat((phase,phase),-1)[:,None]
        cos,sin=angles.cos(),angles.sin()
        banks=[[] for _ in self.layers]
        for r in range(self.config.loops):
            start=x
            for j,layer in enumerate(self.layers):
                x=layer(x,cos,sin,mask,self.policy,j,r,banks[j])
            if r+1<self.config.loops:
                x=start+self.update_norm(x-start)
        return F.linear(self.output_norm(x),self.embedding.weight)
