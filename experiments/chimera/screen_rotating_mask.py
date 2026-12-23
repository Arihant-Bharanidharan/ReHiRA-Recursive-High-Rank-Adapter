"""H05 rotating support screen with cumulative parameter coverage diagnostics."""
from __future__ import annotations
import gc, json, math, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src')); sys.path.insert(0,str(ROOT/'experiments'/'convergence'))
import common,serial,torch
from torch.nn import functional as F
OUT=ROOT/'results'/'chimera'

def rank_stats(delta):
    a=delta.detach().to(torch.float64)
    assert torch.isfinite(a).all()
    s=torch.linalg.svdvals(a)
    if s.numel()==0 or s[0].item()==0: return {'algebraic_rank':0,'effective_rank':0.0,'delta_norm':0.0}
    tol=torch.finfo(torch.float64).eps*max(a.shape)*s[0]
    r=int((s>tol).sum().item())
    p=s/s.sum().clamp_min(torch.finfo(torch.float64).tiny)
    er=float(torch.exp(-(p*p.clamp_min(torch.finfo(torch.float64).tiny).log()).sum()).item())
    return {'algebraic_rank':r,'effective_rank':er,'delta_norm':float(torch.linalg.vector_norm(a).item())}

def run(seed,data,steps=24,density=0.5):
    start=common.begin(seed)
    model=serial.Model(128,2,'direct')
    opt=common.optim(model.parameters())
    batches,val=common.batches(data,seed,steps)
    target=model.parts[0][0][0]
    before=target.detach().clone()
    covered={id(p):torch.zeros(p.numel(),device=p.device,dtype=torch.bool) for layer in model.parts for block in layer for p in block}
    active_coverage={id(p):torch.zeros(p.numel(),device=p.device,dtype=torch.bool) for layer in model.parts for block in layer for p in block}
    history=[]; loss=None; mask_time=0.
    for i,b in enumerate(batches):
        j=i%2; phase=(i//2)%2
        opt.zero_grad(set_to_none=True)
        loss=common.ce(model(b[:,:-1],j),b)
        loss.backward()
        selected=[]
        for layer in model.parts:
          for p in layer[j]:
            if p.grad is None: continue
            idx=torch.arange(p.numel(),device=p.device).reshape(p.shape)
            # Alternating complementary supports make every entry eligible over
            # two uses of its fragment. Cardinality is exact up to one element.
            mask=((idx.flatten()+phase)%2==0).reshape_as(p)
            if density<0.5:
                stride=max(2,round(1/density)); mask=((idx.flatten()+phase)%stride==0).reshape_as(p)
            p.grad.mul_(mask)
            covered[id(p)] |= mask.flatten()
            selected.append((p,mask,p.detach().clone(),
                {k:v.detach().clone() for k,v in opt.state.get(p,{}).items() if torch.is_tensor(v)}))
        t0=common.clock(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        with torch.no_grad():
            for p,mask,old,state_old in selected:
                p.copy_(torch.where(mask,p,old))
                for k,vold in state_old.items():
                    if k in opt.state[p] and torch.is_tensor(opt.state[p][k]) and opt.state[p][k].shape==p.shape:
                        opt.state[p][k].copy_(torch.where(mask,opt.state[p][k],vold))
        mask_time+=common.clock()-t0
        if (i+1)%8==0 or i+1==len(batches):
            with torch.no_grad(): lv=common.ce(model(val[:,:-1]),val).item()
            history.append({'step':i+1,'loss':lv,'elapsed':common.clock()-start})
    torch.cuda.synchronize(); end=common.clock()
    cov=[float(x.float().mean().item()) for x in covered.values()]
    if min(cov)<0.999999:
        names={id(p):n for n,p in model.named_parameters()}
        bad=[(names.get(k,'?'),float(v.float().mean().item()),v.numel()) for k,v in covered.items()
             if float(v.float().mean().item())<0.999999]
        raise AssertionError({'min':min(cov),'uncovered':bad[:12]})
    stats=rank_stats(target.detach()-before)
    return {'seed':seed,'mode':'H05_rotating_mask_50pct','d':128,'params':sum(p.numel() for p in model.parameters()),
        'steps':steps,'tokens':common.B*common.T*steps,'loss':lv,'seconds':end-start,'mask_update_s':mask_time,
        'mask_density_per_active_fragment_update':density,'cumulative_ffn_parameter_coverage_min':min(cov),
        'cumulative_ffn_parameter_coverage_mean':sum(cov)/len(cov),'target_weight_update_rank':stats,
        'history':history,**common.memory()}

def profile(data,seed=37):
    # Profiler pass is separate from unprofiled timing. Dense graph and rotating
    # mask graph have identical matrix dimensions by construction.
    rows=[]
    for label,masked in [('phase_ii_direct',False),('rotating_mask',True)]:
        torch.manual_seed(seed)
        model=serial.Model(128,2,'direct').to('cuda')
        batch,_=common.batches(data,seed,2)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA],with_flops=True,record_shapes=True) as prof:
            for i,b in enumerate(batch):
                model.zero_grad(set_to_none=True)
                loss=common.ce(model(b[:,:-1],i%2),b); loss.backward()
                if masked:
                    for layer in model.parts:
                        for p in layer[i%2]:
                            if p.grad is not None:
                                z=torch.arange(p.numel(),device=p.device).reshape_as(p)
                                p.grad.mul_((z.flatten()+i%2).remainder(2).eq(0).reshape_as(p))
        torch.cuda.synchronize()
        events=[]
        for e in prof.key_averages(group_by_input_shape=True):
            if e.flops or ('mm' in e.key or 'addmm' in e.key or 'bmm' in e.key):
                events.append({'operator':e.key,'input_shapes':e.input_shapes,'calls':e.count,'profiler_flops':e.flops})
        rows.append({'label':label,'profiler_flops':sum(e['profiler_flops'] for e in events),
            'matrix_events':sum(e['calls'] for e in events),'events':events})
    return rows

def main():
    data=common.corpus('verse')
    path=OUT/'H05_rotating_mask.jsonl'
    done={json.loads(s)['seed'] for s in path.read_text().splitlines()} if path.exists() else set()
    for seed in (17,37,73):
        if seed in done: continue
        row=run(seed,data)
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
    prof=OUT/'H05_sparse_profiler.json'
    if not prof.exists(): prof.write_text(json.dumps(profile(data),indent=2,allow_nan=False),encoding='utf-8')

if __name__=='__main__': main()
