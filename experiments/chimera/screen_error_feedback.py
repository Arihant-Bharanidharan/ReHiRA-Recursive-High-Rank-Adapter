"""H07 Top-k gradient error-feedback adaptation, with separate profiler pass."""
from __future__ import annotations
import gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'))
import common,serial,torch
from screen_rotating_mask import rank_stats
OUT=ROOT/'results'/'chimera'

def compress_gradients(model,residuals,keep_fraction=0.5):
    kept=total=0
    for p in model.parameters():
        if p.grad is None: continue
        r=residuals.setdefault(id(p),torch.zeros_like(p))
        u=p.grad+r
        n=u.numel();k=max(1,int(n*keep_fraction))
        idx=u.detach().abs().flatten().topk(k,sorted=False).indices
        q=torch.zeros_like(u).flatten();q[idx]=u.flatten()[idx];q=q.view_as(u)
        r.copy_(u-q);p.grad.copy_(q)
        kept+=k;total+=n
    return kept,total

def run(seed,data,steps=24):
    start=common.begin(seed);model=serial.Model(128,2,'direct');opt=common.optim(model.parameters())
    batches,val=common.batches(data,seed,steps);residuals={};initial=model.parts[0][0][0].detach().clone()
    history=[];compress_s=0.;kept=total=0
    for i,b in enumerate(batches):
        j=i%2;opt.zero_grad(set_to_none=True)
        loss=common.ce(model(b[:,:-1],j),b);loss.backward()
        t0=common.clock();a,n=compress_gradients(model,residuals);compress_s+=common.clock()-t0;kept+=a;total+=n
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (i+1)%8==0 or i+1==steps:
            with torch.no_grad():lv=common.ce(model(val[:,:-1]),val).item()
            history.append({'step':i+1,'loss':lv,'elapsed':common.clock()-start})
    torch.cuda.synchronize();end=common.clock()
    stats=rank_stats(model.parts[0][0][0].detach()-initial)
    return {'seed':seed,'mode':'H07_topk_error_feedback_adamw','d':128,'params':sum(p.numel() for p in model.parameters()),
        'tokens':common.B*common.T*steps,'steps':steps,'loss':lv,'seconds':end-start,'compression_s':compress_s,
        'kept_gradient_fraction':kept/max(total,1),'residual_norm':float(sum(x.square().sum() for x in residuals.values()).sqrt().item()),
        'target_weight_update_rank':stats,'history':history,**common.memory()}

def profile(data,seed=37):
    rows=[]
    for label,compress in [('phase_ii_direct',False),('topk_error_feedback',True)]:
        torch.manual_seed(seed);m=serial.Model(128,2,'direct').to('cuda');batch,_=common.batches(data,seed,2);res={}
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                with_flops=True,record_shapes=True) as prof:
            for i,b in enumerate(batch):
                m.zero_grad(set_to_none=True);common.ce(m(b[:,:-1],i%2),b).backward()
                if compress:compress_gradients(m,res)
        torch.cuda.synchronize();events=[]
        for e in prof.key_averages(group_by_input_shape=True):
            if e.key in ('aten::mm','aten::addmm','aten::bmm'):
                events.append({'operator':e.key,'input_shapes':e.input_shapes,'calls':e.count,'profiler_flops':e.flops})
        rows.append({'label':label,'matrix_events':sum(x['calls'] for x in events),
            'matrix_profiler_flops':sum(x['profiler_flops'] for x in events),'events':events})
    return rows

def main():
    data=common.corpus('verse');path=OUT/'H07_error_feedback.jsonl'
    done={json.loads(s)['seed'] for s in path.read_text().splitlines()} if path.exists() else set()
    for seed in (17,37,73):
        if seed in done:continue
        row=run(seed,data)
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
    p=OUT/'H07_matrix_profiler.json'
    if not p.exists():p.write_text(json.dumps(profile(data),indent=2,allow_nan=False),encoding='utf-8')
if __name__=='__main__':main()
