"""Subsample branches by routing successive minibatches to disjoint groups."""
import random,json,time,math,sys,gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from rehira import OUT,DATA,save
from rehira.metrics import memory,clock
from baselines import create,reconcile,integrated

cfg = json.loads(Path('configs/pilot.json').read_text())
B,T = cfg['batch'],cfg['sequence']
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False

def ce(z,y):
    return F.cross_entropy(z.flatten(0,1),y.reshape(-1))

def corpus():
    data = torch.from_numpy(np.frombuffer((DATA/'input.txt').read_bytes(),dtype=np.uint8).copy()).long()
    cut = int(len(data)*.9)
    indices = torch.linspace(cut,len(data)-T-1,16).long()
    return data[:cut].to(dev),data[indices[:,None]+torch.arange(T+1)].to(dev)

def trial(train,val,seed,d,x,method,budget,steps):
    torch.manual_seed(seed)
    if dev=='cuda':
        torch.cuda.reset_peak_memory_stats()
    begin = clock()
    groups,total = create(d,T,x,method,dev)
    opts = [torch.optim.AdamW((p for p in g.parameters() if p.requires_grad),
             lr=0.001,weight_decay=0.01,foreach=False) for g in groups]
    g = groups[0]
    active = sum(p.numel() for p in g.parameters() if p.requires_grad)
    resident = sum(p.numel() for p in groups.parameters())
    starts = torch.randint(len(train)-T,(steps,B),generator=torch.Generator().manual_seed(seed+100))
    starts = starts.to(dev)
    span = torch.arange(T+1,device=dev)
    setup = clock()-begin
    merge = evaluation = 0.
    history = []
    for i in range(steps):
        j = i%x
        batch = train[starts[i,:,None]+span]
        opts[j].zero_grad(set_to_none=True)
        loss = ce(groups[j](batch[:,:-1]),batch[:,1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(groups[j].parameters(),1.)
        opts[j].step()
        if (i+1)%8==0 or i+1==steps:
            m = clock()
            reconcile(groups,method,opts)
            e = clock()
            merge += e-m
            with torch.no_grad():
                lv = ce(integrated(groups,val[:,:-1]),val[:,1:]).item()
            now = clock()
            evaluation += now-e
            history.append(dict(tokens=(i+1)*B*T,loss=lv,elapsed=now-begin))
    wall = clock()-begin
    assert math.isfinite(lv)
    # Dense-equivalent active forward/backward matmul estimate without adapters.
    n = 4//x
    base = steps*B*T*(6*(12*d*d*n+d*256)+12*n*T*d)
    return dict(seed=seed,width=d,x=x,method=method,budget=budget,steps=steps,
          params=total,active_trainable=active,resident=resident,tokens=steps*B*T,
          seconds=wall,setup=setup,merge=merge,evaluation=evaluation,history=history,
          val_loss=lv,throughput=steps*B*T/wall,base_mm_estimate=base,**memory())

def main():
    assert (OUT/'phase0.json').exists() and (OUT/'svd.json').exists(), 'Run phase zero first'
    train,val = corpus()
    results = []
    jobs = []
    for seed in cfg['seeds']:
        for d in cfg['widths']:
            for budget,steps in [('fixed',cfg['fixed_steps']),('proportional',4*round((d/144)**2))]:
                pairs = [('dense',1),('rehira',2)]
                if budget=='fixed' and d==144:
                    pairs += [('lora',1),('relora',1),('hira',1),('recursive',1),
                              ('direct',2),('direct',4),('rehira',4)]
                for method,x in pairs:
                    jobs.append((seed,d,x,method,budget,steps))
    random.Random(98).shuffle(jobs)
    trial(train,val,7,144,1,'dense','warmup',4)
    start = clock()
    for job in jobs:
        try:
            result = trial(train,val,*job)
            print(job,round(result['val_loss'],4),round(result['seconds'],3),flush=True)
            results.append(result)
        except torch.cuda.OutOfMemoryError:
            results.append(dict(failure='OOM',job=job))
            gc.collect()
            torch.cuda.empty_cache()
        save('pretraining.json',results)
    save('phase1.json',dict(seconds=clock()-start,jobs=len(results)))

if __name__=='__main__':
    main()
