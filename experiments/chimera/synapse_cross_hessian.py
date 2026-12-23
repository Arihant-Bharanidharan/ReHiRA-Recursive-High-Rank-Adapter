"""Finite-difference cross-fragment Hessian-vector probe on 867K H01."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,screen_overlap,synapse_benchmark as syn,torch
from torch.nn import functional as F
from types import MethodType
OUT=ROOT/'results'/'chimera';PATH=OUT/'SYNAPSE_CROSS_HESSIAN_867K_V2.jsonl';SEEDS=(17,37,73);MODE='H01_overlap16_cycle32';EPS=1e-2
def differentiable_forward(self,ids):
    h=self.io.emb(ids)+self.io.pos.weight[:ids.size(1)];n,t,d=h.shape;width=d*4
    count=torch.zeros(width,device=h.device,dtype=h.dtype)
    for lo,hi in self.regions:count[lo:hi]+=1
    for layer,blocks in zip(self.att,self.parts):
        ln,qkv,proj,norm=layer
        q,k,v=[a.view(n,t,4,d//4).transpose(1,2) for a in qkv(ln(h)).chunk(3,-1)]
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h=h+proj(y.transpose(1,2).reshape(n,t,d));z=norm(h)
        vals=[]
        for key in range(3):
            acc=None
            for block,(lo,hi) in zip(blocks,self.regions):
                p=block[key];padding=(lo,width-hi) if p.ndim==1 else (0,0,lo,width-hi)
                piece=F.pad(p,padding);acc=piece if acc is None else acc+piece
            vals.append(acc/count.view((-1,)+(1,)*(acc.ndim-1)))
        a,b,c=vals;h=h+F.gelu(F.linear(z,a,b))@c+layer.postbias
    return self.io.head(self.io.norm(h))
def grad_b(m,xb,bparams):
    m.zero_grad(set_to_none=True);logits=differentiable_forward(m,xb[:,:-1]);target=xb[:,1:]
    loss=F.cross_entropy(logits.reshape(-1,256),target.reshape(-1),ignore_index=0);loss.backward()
    return torch.cat([p.grad.detach().reshape(-1).double().cpu() for p in bparams]),float(loss.item())
def main():
    done={(r['task'],r['seed']) for r in map(json.loads,PATH.read_text().splitlines())} if PATH.exists() else set()
    for task in syn.TASKS:
      for seed in SEEDS:
        if (task,seed) in done:continue
        _,val,_=syn.dataset(task,seed);xb=val[0][:4];m=screen_overlap.make_model(128,16).to(common.D)
        m.forward=MethodType(differentiable_forward,m)
        st=torch.load(syn.CK/f'{task}_{MODE}_{seed}.pt',map_location=common.D,weights_only=False);m.load_state_dict(st['model'])
        direction_seed=seed+777+19*sum(map(ord,task));torch.manual_seed(direction_seed)
        aparams=[p for layer in m.parts for p in layer[0]];bparams=[p for layer in m.parts for p in layer[1]]
        originals=[p.detach().clone() for p in aparams];directions=[torch.randn_like(p) for p in aparams]
        rms=torch.sqrt(sum((v.double().square().sum() for v in directions))/sum(v.numel() for v in directions))
        directions=[v/rms.to(v.dtype) for v in directions]
        _,base_loss=grad_b(m,xb,bparams)
        grads=[]
        for sign in (1.,-1.):
            with torch.no_grad():
                for p,orig,v in zip(aparams,originals,directions):p.copy_(orig+sign*EPS*v)
            g,_=grad_b(m,xb,bparams);grads.append(g)
        with torch.no_grad():
            for p,orig in zip(aparams,originals):p.copy_(orig)
        hv=(grads[0]-grads[1])/(2*EPS);baseg,_=grad_b(m,xb,bparams)
        row={'task':task,'seed':seed,'stage':'867K','direction':'fragment0 parameters to fragment1 gradients','direction_seed':direction_seed,'epsilon':EPS,
             'direction_rms':1.0,'cross_fragment_hvp_l2':float(torch.linalg.vector_norm(hv).item()),
             'fragment1_gradient_l2':float(torch.linalg.vector_norm(baseg).item()),
             'relative_cross_hvp_to_gradient':float(torch.linalg.vector_norm(hv).item()/torch.linalg.vector_norm(baseg).clamp_min(1e-30).item()),
             'base_loss':base_loss,'method':'central finite-difference directional mixed-Hessian probe on one held-out batch; approximate and direction-dependent'}
        with PATH.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps({'task':task,'seed':seed,'relative_cross_hvp_to_gradient':row['relative_cross_hvp_to_gradient']}),flush=True)
        del m,st;torch.cuda.empty_cache()
if __name__=='__main__':main()
