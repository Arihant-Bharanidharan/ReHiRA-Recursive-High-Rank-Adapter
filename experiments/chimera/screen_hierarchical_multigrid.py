"""H03/H04/H10 explicit single-parent adaptations for the persistent queue.

H03 uses an occasional detached peer-fragment activation consistency penalty.
H04 applies an identity-preserving two-level block-average correction to the
active fragment gradient. H10 combines both and counts both costs.
"""
from __future__ import annotations
import gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'))
import common,serial,torch
OUT=ROOT/'results'/'chimera'

def coarse_prolong(g):
    if g.ndim==2 and g.shape[0]%2==0 and g.shape[1]%2==0:
        c=g.reshape(g.shape[0]//2,2,g.shape[1]//2,2).mean((1,3))
        return c.repeat_interleave(2,0).repeat_interleave(2,1)
    if g.ndim==1 and g.numel()%2==0:
        return g.reshape(-1,2).mean(1).repeat_interleave(2)
    return g

def run(seed,data,mode,steps=24,lambda_align=0.02,lambda_coarse=0.25):
    start=common.begin(seed);m=serial.Model(128,2,'direct');opt=common.optim(m.parameters())
    batches,val=common.batches(data,seed,steps);w0=m.parts[0][0][0].detach().clone()
    hist=[];align_s=coarse_s=0.;overhead_steps=0
    for i,b in enumerate(batches):
        j=i%2;opt.zero_grad(set_to_none=True)
        z,h=m(b[:,:-1],j,return_boundary=True);loss=common.ce(z,b)
        if mode in ('H03_hierarchical_interaction','H10_hierarchical_multigrid') and (i+1)%8==0:
            t0=common.clock()
            with torch.no_grad(): _,peer=m(b[:,:-1],1-j,return_boundary=True)
            loss=loss+lambda_align*torch.nn.functional.mse_loss(h,peer)
            align_s+=common.clock()-t0;overhead_steps+=1
        loss.backward()
        if mode in ('H04_multigrid','H10_hierarchical_multigrid'):
            t0=common.clock()
            with torch.no_grad():
                for layer in m.parts:
                    for p in layer[j]:
                        if p.grad is not None:
                            g=p.grad;g.add_(coarse_prolong(g),alpha=lambda_coarse)
            coarse_s+=common.clock()-t0
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (i+1)%8==0 or i+1==steps:
            with torch.no_grad():lv=common.ce(m(val[:,:-1]),val).item()
            hist.append({'step':i+1,'loss':lv,'elapsed':common.clock()-start})
    torch.cuda.synchronize();end=common.clock()
    delta=m.parts[0][0][0].detach()-w0
    s=torch.linalg.svdvals(delta.double());tol=torch.finfo(torch.float64).eps*max(delta.shape)*s[0]
    rank=int((s>tol).sum().item());q=s/s.sum().clamp_min(torch.finfo(torch.float64).tiny)
    er=float(torch.exp(-(q*q.clamp_min(torch.finfo(torch.float64).tiny).log()).sum()).item())
    return {'seed':seed,'mode':mode,'d':128,'params':sum(p.numel() for p in m.parameters()),
      'steps':steps,'tokens':common.B*common.T*steps,'loss':lv,'seconds':end-start,
      'alignment_extra_forward_steps':overhead_steps,'alignment_seconds':align_s,'coarse_correction_seconds':coarse_s,
      'update_rank':rank,'update_effective_rank':er,'history':hist,**common.memory()}

def profile(data,seed=37):
    rows=[]
    for mode in ('phase_ii_direct','H03_hierarchical_interaction','H04_multigrid','H10_hierarchical_multigrid'):
        torch.manual_seed(seed);m=serial.Model(128,2,'direct').to('cuda');batches,_=common.batches(data,seed,8)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                with_flops=True,record_shapes=True) as prof:
            for i,b in enumerate(batches):
                j=i%2;m.zero_grad(set_to_none=True);z,h=m(b[:,:-1],j,return_boundary=True);loss=common.ce(z,b)
                if mode in ('H03_hierarchical_interaction','H10_hierarchical_multigrid') and (i+1)%8==0:
                    with torch.no_grad():_,peer=m(b[:,:-1],1-j,return_boundary=True)
                    loss=loss+0.02*torch.nn.functional.mse_loss(h,peer)
                loss.backward()
                if mode in ('H04_multigrid','H10_hierarchical_multigrid'):
                    with torch.no_grad():
                        for layer in m.parts:
                            for p in layer[j]:
                                if p.grad is not None:p.grad.add_(coarse_prolong(p.grad),alpha=0.25)
        torch.cuda.synchronize()
        ev=[e for e in prof.key_averages(group_by_input_shape=True) if e.key in ('aten::mm','aten::addmm','aten::bmm')]
        rows.append({'mode':mode,'matrix_events':sum(e.count for e in ev),'matrix_profiler_flops':sum(e.flops for e in ev),
          'operators':[{'name':e.key,'calls':e.count,'shapes':e.input_shapes,'flops':e.flops} for e in ev]})
    return rows

def main():
    data=common.corpus('verse');path=OUT/'H03_H04_H10.jsonl'
    done={(r['mode'],r['seed']) for r in (json.loads(s) for s in path.read_text().splitlines())} if path.exists() else set()
    for mode in ('H03_hierarchical_interaction','H04_multigrid','H10_hierarchical_multigrid'):
        for seed in (17,37,73):
            if (mode,seed) in done:continue
            row=run(seed,data,mode)
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
    prof=OUT/'H03_H04_H10_profiler.json'
    if not prof.exists():prof.write_text(json.dumps(profile(data),indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
