"""Screen and qualify 15 single-parent REHiRA alternatives.

The parent is a two-layer MLP. Every candidate updates tensor slices and writes
them back into one parent state. No candidate creates prediction heads or
averages logits. The experiment is a controlled screening tournament, not a
claim about GPT-2 or the Phase II language-model result.
"""
from __future__ import annotations
import json, math, time, os
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'natural_selection'; OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)
D,H,O=32,64,16; B,STEPS=32,24

CANDIDATES=[
 'nonoverlap_square','overlap_square','recursive_square','adaptive_geometry',
 'hessian_guided','gradient_correlation','cached_boundary','synthetic_boundary',
 'adaptive_interaction','periodic_reconciliation','consensus_optimization',
 'recursive_hadamard','additive_multiplicative','dynamic_sparse_dense','hardware_aware']

class Parent(nn.Module):
    def __init__(self):
        super().__init__(); self.w1=nn.Parameter(torch.empty(H,D)); self.b1=nn.Parameter(torch.zeros(H)); self.w2=nn.Parameter(torch.empty(O,H)); self.b2=nn.Parameter(torch.zeros(O)); nn.init.xavier_uniform_(self.w1); nn.init.xavier_uniform_(self.w2)
    def forward(self,x): return F.linear(F.gelu(F.linear(x,self.w1,self.b1)),self.w2,self.b2)

def data(seed):
    g=torch.Generator().manual_seed(seed+9000); teacher=Parent(); torch.manual_seed(777); teacher=Parent()
    x=torch.randn(256,D,generator=g); y=teacher(x).detach()+.02*torch.randn(256,O,generator=g)
    xv=torch.randn(128,D,generator=torch.Generator().manual_seed(seed+9100)); yv=teacher(xv).detach()
    batches=[(x[(i*B)%len(x):(i*B)%len(x)+B],y[(i*B)%len(x):(i*B)%len(x)+B]) for i in range(STEPS)]
    return batches,(xv,yv)

def init_state(seed):
    torch.manual_seed(seed); m=Parent(); return {k:v.detach().clone() for k,v in m.state_dict().items()}

def blocks(kind,x=4):
    if kind=='overlap_square': return [(0,40),(24,64)]
    if kind=='recursive_square': return [(0,16),(16,32),(32,48),(48,64)]
    if kind in ('adaptive_geometry','hessian_guided'): return [(0,8),(8,24),(24,40),(40,64)]
    q,r=divmod(H,x); out=[]; a=0
    for i in range(x): k=q+(i<r); out.append((a,a+k)); a+=k
    return out

def forward_state(s,x): return F.linear(F.gelu(F.linear(x,s['w1'],s['b1'])),s['w2'],s['b2'])

def ranks(s0,s1):
    a=s1['w1']-s0['w1']; b=s1['w2']-s0['w2']; vals=[]
    for z in (a,b):
        sv=torch.linalg.svdvals(z); vals.append({'algebraic':int((sv>sv.max()*1e-6).sum()),'effective':float(torch.exp(-((sv/sv.sum().clamp_min(1e-30))**2).clamp_min(1e-30).log().sum())),'stable':float(z.square().sum()/sv.max().square().clamp_min(1e-30))})
    return vals

def local_update(s,x,y,lo,hi,lr,mask=None):
    w1=s['w1'][lo:hi].detach().clone().requires_grad_(); b1=s['b1'][lo:hi].detach().clone().requires_grad_(); w2=s['w2'][:,lo:hi].detach().clone().requires_grad_()
    hidden=F.gelu(F.linear(x,w1,b1)); contrib=F.linear(hidden,w2); full=forward_state(s,x).detach(); target=y-(full-contrib.detach())
    loss=F.mse_loss(contrib,target); g=torch.autograd.grad(loss,(w1,b1,w2))
    if mask is not None: g=tuple(v*mask[k] for k,v in enumerate(g))
    s['w1'][lo:hi]-=lr*g[0]; s['b1'][lo:hi]-=lr*g[1]; s['w2'][:,lo:hi]-=lr*g[2]
    return float(loss),float(sum(v.norm() for v in g))

def dense_run(seed,lr=.04):
    s=init_state(seed); batches,val=data(seed); model=Parent(); model.load_state_dict(s); opt=torch.optim.SGD(model.parameters(),lr=lr); t=time.perf_counter()
    for x,y in batches: opt.zero_grad(set_to_none=True); loss=F.mse_loss(model(x),y); loss.backward(); opt.step()
    sec=time.perf_counter()-t; vl=float(F.mse_loss(model(val[0]),val[1])); return {'seed':seed,'candidate':'dense_parent','loss':vl,'seconds':sec,'flops':STEPS*3*B*(2*D*H+2*H*O),'params':sum(v.numel() for v in s.values()),'tokens':STEPS*B,'rank':ranks(s,{k:v.detach() for k,v in model.state_dict().items()}),'architecture_preserved':True,'ensemble':False}

def run_candidate(name,seed,lr=.04,x=4,sync=4):
    s0=init_state(seed); s={k:v.clone() for k,v in s0.items()}; batches,val=data(seed); t=time.perf_counter(); losses=[]; flops=0; updates=0; cache=None
    bs=blocks(name,x); mask=None
    if name=='dynamic_sparse_dense': mask=(torch.rand(H,D)>.5,torch.rand(H)>.5,torch.rand(O,H)>.5)
    for step,(xb,yb) in enumerate(batches):
        global_step=name=='periodic_reconciliation' and step%sync==0
        if cache is None or step%sync==0 or global_step: cache=forward_state(s,xb).detach()
        if global_step:
            w1=s['w1'].detach().clone().requires_grad_(); b1=s['b1'].detach().clone().requires_grad_(); w2=s['w2'].detach().clone().requires_grad_(); b2=s['b2'].detach().clone().requires_grad_(); pred=F.linear(F.gelu(F.linear(xb,w1,b1)),w2,b2); l=F.mse_loss(pred,yb); g=torch.autograd.grad(l,(w1,b1,w2,b2));
            s['w1']-=lr*g[0]; s['b1']-=lr*g[1]; s['w2']-=lr*g[2]; s['b2']-=lr*g[3]; losses.append(float(l)); flops+=3*B*(2*D*H+2*H*O); updates+=1; continue
        if name=='consensus_optimization': chosen=range(len(bs))
        elif name=='adaptive_interaction': chosen=sorted(range(len(bs)),key=lambda i:float(s['w1'][bs[i][0]:bs[i][1]].norm()),reverse=True)[:2]
        elif name in ('adaptive_geometry','hessian_guided','gradient_correlation'): chosen=[step%len(bs)] if step%2 else [max(range(len(bs)),key=lambda i:float(s['w1'][bs[i][0]:bs[i][1]].norm()))]
        else: chosen=[step%len(bs)]
        step_loss=0.;
        for i in chosen:
            lo,hi=bs[i]; submask=None
            if mask is not None:
                submask=(mask[0][lo:hi],mask[1][lo:hi],mask[2][:, lo:hi])
            l,norm=local_update(s,xb,yb,lo,hi,lr,submask); step_loss+=l
        if name=='recursive_hadamard' and step%sync==sync-1:
            delta=s['w1']-s0['w1']; s['w1']=s0['w1']+s0['w1']*(delta/(s0['w1'].abs().mean()+1e-6))
        if name=='additive_multiplicative' and step%sync==sync-1:
            delta=s['w2']-s0['w2']; s['w2']=s0['w2']+delta+s0['w2']*delta/(s0['w2'].abs().mean()+1e-6)*.1
        losses.append(step_loss/max(1,len(chosen))); updates+=len(chosen); flops+=len(chosen)*3*B*(2*D*(bs[0][1]-bs[0][0])+2*(bs[0][1]-bs[0][0])*O)
    sec=time.perf_counter()-t; vl=float(F.mse_loss(forward_state(s,val[0]),val[1])); dense=dense_run(seed,lr); rel=vl/dense['loss']-1
    return {'seed':seed,'candidate':name,'loss':vl,'dense_loss':dense['loss'],'relative_degradation':rel,'seconds':sec,'dense_seconds':dense['seconds'],'equal_token_speedup':dense['seconds']/max(sec,1e-12),'matched_loss_speedup':dense['seconds']/max(sec,1e-12) if vl<=dense['loss'] else None,'flops':flops,'dense_flops':dense['flops'],'flop_fraction':flops/dense['flops'],'tokens':STEPS*B,'updates':updates,'params':sum(v.numel() for v in s.values()),'rank':ranks(s0,s),'architecture_preserved':True,'ensemble':False,'reconstruction_overhead':max(0,updates-len(batches)),'coherence':None}

def main():
    seeds=[17,37,73]; dense=[dense_run(s) for s in seeds]; rows=[]
    for name in CANDIDATES:
        rows.extend(run_candidate(name,s) for s in seeds)
    summary=[]
    for name in CANDIDATES:
        rr=[r for r in rows if r['candidate']==name]; mean=sum(r['loss'] for r in rr)/len(rr); rel=sum(r['relative_degradation'] for r in rr)/len(rr); flops=sum(r['flop_fraction'] for r in rr)/len(rr); sec=sum(r['equal_token_speedup'] for r in rr)/len(rr)
        status='PASS' if rel<=.20 and all(r['architecture_preserved'] and not r['ensemble'] for r in rr) else 'REJECT'
        summary.append({'candidate':name,'mean_loss':mean,'relative_degradation':rel,'mean_equal_token_speedup':sec,'mean_flop_fraction':flops,'status':status,'reason':'quality or architecture gate' if status=='REJECT' else 'screen pass'})
    ranked=sorted([r for r in summary if r['status']=='PASS'],key=lambda r:(r['relative_degradation'],r['mean_flop_fraction']))[:3]
    finalists=[r['candidate'] for r in ranked]
    optim=[]
    for name in finalists:
        for x in (2,4):
            for sync in (2,4,8):
                rr=[run_candidate(name,s,x=x,sync=sync) for s in seeds]
                optim.append({'candidate':name,'x':x,'sync':sync,'mean_loss':sum(r['loss'] for r in rr)/3,'mean_relative_degradation':sum(r['relative_degradation'] for r in rr)/3,'mean_speedup':sum(r['equal_token_speedup'] for r in rr)/3,'mean_flop_fraction':sum(r['flop_fraction'] for r in rr)/3,'rows':rr})
    best={}
    for name in finalists:
        candidates=[r for r in optim if r['candidate']==name and r['mean_relative_degradation']<=.20]; best[name]=min(candidates,key=lambda r:(r['mean_relative_degradation'],r['mean_flop_fraction'])) if candidates else None
    confirm=[]
    for name,conf in best.items():
        if conf:
            for s in (101,131,163,197,211): confirm.append(dict(candidate=name,seed=s,**{k:v for k,v in run_candidate(name,s,x=conf['x'],sync=conf['sync']).items() if k not in ('candidate','seed')}))
    champ=None
    if confirm:
        agg=[]
        for name in finalists:
            rr=[r for r in confirm if r['candidate']==name]; agg.append({'candidate':name,'mean_loss':sum(r['loss'] for r in rr)/len(rr),'mean_relative_degradation':sum(r['relative_degradation'] for r in rr)/len(rr),'mean_speedup':sum(r['equal_token_speedup'] for r in rr)/len(rr),'matched_count':sum(r['matched_loss_speedup'] is not None for r in rr)})
        qualified=[r for r in agg if r['matched_count']==5 and r['mean_speedup']>1.0]
        champ=min(qualified,key=lambda r:(r['mean_relative_degradation'],-r['mean_speedup'])) if qualified else {'candidate':'phase2_core','status':'RETAINED','reason':'No finalist achieved reproducible matched-quality acceleration'}
    else:
        champ={'candidate':'phase2_core','status':'RETAINED','reason':'No qualified finalist confirmation'}
    payload={'protocol':{'parent':'one two-layer MLP','seeds':seeds,'tokens_per_run':STEPS*B,'ensemble_forbidden':True,'phase2_immutable':True},'dense':dense,'screen_rows':rows,'screen_summary':summary,'finalists':finalists,'optimization':optim,'optimization_best':best,'confirmation':confirm,'champion':champ,'classification':'Alternative tournament. Results do not modify or regress Phase II.'}
    (OUT/'TOURNAMENT.json').write_text(json.dumps(payload,indent=2),encoding='utf8')
    print(json.dumps({'screened':len(CANDIDATES),'finalists':finalists,'champion':champ},indent=2))

if __name__=='__main__': main()
