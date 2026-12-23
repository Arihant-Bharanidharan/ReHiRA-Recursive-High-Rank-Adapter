"""Four parallel causal residual branches. The integrated predictor is identical at all X."""
import copy, math
import torch
from torch import nn
from torch.nn import functional as F

class Projection(nn.Linear):
    def adapt(self,kind,rank):
        self.kind = kind
        self.weight.requires_grad_(False)
        self.left = nn.Parameter(self.weight.new_zeros(self.out_features,rank))
        self.right = nn.Parameter(self.weight.new_empty(rank,self.in_features))
        nn.init.normal_(self.right,std=0.1 if kind=='mul' else 0.01)

    def actual(self):
        if not hasattr(self,'kind'):
            return self.weight
        delta = self.left@self.right
        return self.weight*(1+delta) if self.kind=='mul' else self.weight+delta

    def forward(self,x):
        if getattr(self,'kind',None)=='add':
            return F.linear(x,self.weight,self.bias)+F.linear(F.linear(x,self.right),self.left)
        return F.linear(x,self.actual(),self.bias)

    @torch.no_grad()
    def merge(self):
        self.weight.copy_(self.actual())
        self.left.zero_()
        nn.init.normal_(self.right,std=0.1 if self.kind=='mul' else 0.01)

class Branch(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.qkv = Projection(d,3*d)
        self.out = Projection(d,d)
        self.ff = nn.Sequential(nn.LayerNorm(d),Projection(d,4*d),nn.GELU(),Projection(4*d,d))

    def forward(self,x):
        n,t,d = x.size()
        q,k,v = [a.view(n,t,4,d//4).transpose(1,2) for a in self.qkv(self.norm(x)).chunk(3,-1)]
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h = x + self.out(y.transpose(1,2).reshape(n,t,d))
        return h+self.ff(h)

class Local(nn.Module):
    def __init__(self,d,length):
        super().__init__()
        self.body = nn.ModuleList([Branch(d) for _ in range(4)])
        self.io = nn.ModuleDict(dict(emb=nn.Embedding(256,d),pos=nn.Embedding(length,d),
                                     norm=nn.LayerNorm(d),head=nn.Linear(d,256)))
    def embed(self,x):
        return self.io.emb(x)+self.io.pos.weight[:x.shape[1]]
    def read(self,h):
        return self.io.head(self.io.norm(h))
    def forward(self,x):
        h = self.embed(x)
        return self.read(torch.stack([b(h) for b in self.body]).mean(0))

def create(d,t,x,method,device):
    assert x in (1,2,4)
    model = Local(d,t).to(device)
    total = sum(p.numel() for p in model.parameters())
    groups = []
    for i in range(x):
        group = Local.__new__(Local)
        nn.Module.__init__(group)
        group.io = copy.deepcopy(model.io)
        group.body = model.body[i*4//x:(i+1)*4//x]
        if method not in ('dense','direct'):
            for m in group.body.modules():
                if isinstance(m,Projection):
                    m.adapt('add' if method in ('lora','relora') else 'mul',8)
        groups.append(group)
    return nn.ModuleList(groups),total

@torch.no_grad()
def reconcile(groups,method,opts):
    # Adapters are folded into their own branch. Local Adam moments for those
    # factors are discarded. IO averaging retains each worker's own moments.
    if method in ('recursive','rehira','relora'):
        for g,opt in zip(groups,opts):
            for m in g.body.modules():
                if isinstance(m,Projection):
                    m.merge()
                    for p in (m.left,m.right):
                        opt.state.pop(p,None)
    for ps in zip(*(g.io.parameters() for g in groups)):
        nodes = list(ps)
        while len(nodes)>1:
            nodes = [(a+b)*0.5 for a,b in zip(nodes[::2],nodes[1::2])]
        for p in ps:
            p.copy_(nodes[0])

def integrated(groups,x):
    h = groups[0].embed(x)
    return groups[0].read(torch.stack([b(h) for g in groups for b in g.body]).mean(0))
