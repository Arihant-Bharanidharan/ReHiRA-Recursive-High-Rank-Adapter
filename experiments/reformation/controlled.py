"""Stages A-F on small controlled systems.

Each fragment is a masked update to one parent parameter vector.  The final
object is always the same parent module.  Distinct local batches expose the
error term e_i in the Phase IV brief.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reformation"
OUT.mkdir(parents=True, exist_ok=True)


class Linear(nn.Module):
    def __init__(self): super().__init__(); self.l = nn.Linear(4, 4, bias=True)
    def forward(self, x): return self.l(x)


class MultiLinear(nn.Module):
    def __init__(self):
        super().__init__(); self.a=nn.Linear(4,6); self.b=nn.Linear(6,3)
    def forward(self,x): return self.b(self.a(x))


class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.a=nn.Linear(4,8); self.b=nn.Linear(8,3)
    def forward(self,x): return self.b(F.gelu(self.a(x)))


class Residual(nn.Module):
    def __init__(self):
        super().__init__(); self.a=nn.Linear(4,4); self.b=nn.Linear(4,4)
    def forward(self,x): return x+self.b(F.relu(self.a(x)))


class Attention(nn.Module):
    def __init__(self):
        super().__init__(); self.q=nn.Linear(8,8); self.k=nn.Linear(8,8); self.v=nn.Linear(8,8); self.o=nn.Linear(8,8)
    def forward(self,x):
        q=self.q(x); k=self.k(x); v=self.v(x)
        # Explicit attention keeps second derivatives available on CPU.
        scores=q@k.transpose(-1,-2)/(q.shape[-1]**0.5)
        t=x.shape[-2]; mask=torch.ones(t,t,dtype=torch.bool,device=x.device).tril()
        scores=scores.masked_fill(~mask,torch.finfo(scores.dtype).min)
        return self.o(F.softmax(scores,dim=-1)@v)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(16,8); self.att=Attention(); self.ff=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,8)); self.head=nn.Linear(8,16)
    def forward(self,x):
        h=self.emb(x); h=h+self.att(h); return self.head(h+self.ff(h))


def loss_fn(model, x, y, classification):
    z=model(x)
    if classification: return F.cross_entropy(z, y)
    return F.mse_loss(z, y)


def parameter_vector(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def unpack(model, vector):
    out, i = {}, 0
    for name, p in model.named_parameters():
        n=p.numel(); out[name]=vector[i:i+n].view_as(p); i += n
    return out


def functional_loss(model, vector, x, y, classification):
    z = functional_call(model, unpack(model, vector), (x,))
    if classification:
        return F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1))
    return F.mse_loss(z, y)


def stage(name, model, classification, x, y, seed=41, fragments=2):
    torch.manual_seed(seed); model=type(model)()
    v=parameter_vector(model).requires_grad_()
    n=v.numel(); masks=[]; edges=torch.linspace(0,n,fragments+1).long()
    for i in range(fragments):
        m=torch.zeros(n,dtype=torch.bool); m[edges[i]:edges[i+1]]=True; masks.append(m)
    dense_loss=functional_loss(model,v,x,y,classification)
    dense_grad=torch.autograd.grad(dense_loss,v,create_graph=True)[0]
    # Distinct local batches: one parent state, no peer predictor.
    local_grads=[]
    for i,m in enumerate(masks):
        xl=x.roll(i+1,0); yl=y.roll(i+1,0) if y.ndim else y
        local_grads.append(torch.autograd.grad(functional_loss(model,v,xl,yl,classification),v,retain_graph=True)[0].detach())
    lr=0.05
    reconstructed=v.detach()-lr*sum(g*m for g,m in zip(local_grads,masks))
    dense_update=v.detach()-lr*dense_grad.detach()
    update_error=(reconstructed-dense_update).norm()/dense_update.norm().clamp_min(1e-12)
    align=[]
    for g in local_grads:
        align.append(float(F.cosine_similarity(g[masks[len(align)]][None], dense_grad.detach()[masks[len(align)]][None]).item()))
    # Exact Hessian for the small systems, partitioned into diagonal/off-diagonal blocks.
    hessian=torch.autograd.functional.hessian(lambda q:functional_loss(model,q,x,y,classification),v.detach())
    off=torch.zeros_like(hessian); diag=torch.zeros_like(hessian)
    for i,mi in enumerate(masks):
        for j,mj in enumerate(masks):
            block=torch.outer(mi,mj)
            if i==j: diag += hessian*block
            else: off += hessian*block
    return {"stage":name,"parameters":n,"fragments":fragments,"dense_loss":float(dense_loss),
            "reconstructed_loss":float(functional_loss(model,reconstructed,x,y,classification)),
            "relative_update_error":float(update_error),"gradient_alignment":align,
            "gradient_magnitude_ratio":[float(g[m].norm()/dense_grad.detach()[m].norm().clamp_min(1e-12)) for g,m in zip(local_grads,masks)],
            "hessian_offdiag_fro_ratio":float(off.norm()/hessian.norm().clamp_min(1e-12)),
            "hessian_diag_fro_ratio":float(diag.norm()/hessian.norm().clamp_min(1e-12)),
            "tokens_or_examples":int(x.numel())}


def main():
    torch.set_num_threads(2); torch.manual_seed(41)
    rows=[]
    rows.append(stage("A_linear",Linear(),False,torch.randn(8,4),torch.randn(8,4)))
    rows.append(stage("B_multilayer_linear",MultiLinear(),False,torch.randn(8,4),torch.randn(8,3)))
    rows.append(stage("C_nonlinear_mlp",MLP(),False,torch.randn(8,4),torch.randn(8,3)))
    rows.append(stage("D_residual",Residual(),False,torch.randn(8,4),torch.randn(8,4)))
    rows.append(stage("E_attention",Attention(),False,torch.randn(4,5,8),torch.randn(4,5,8)))
    rows.append(stage("F_transformer",Transformer(),True,torch.randint(0,16,(4,5)),torch.randint(0,16,(4,5))))
    (OUT/"controlled_stages.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print(json.dumps({"stages":len(rows),"max_update_error":max(r["relative_update_error"] for r in rows),"max_offdiag":max(r["hessian_offdiag_fro_ratio"] for r in rows)},indent=2))


if __name__ == "__main__": main()
