"""H06 one-local-step SCAFFOLD adaptation over shared parameters and two FFN shards."""
from __future__ import annotations
import copy,gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'))
import common,serial,torch
OUT=ROOT/'results'/'chimera'

def make_integrated(locals_,shared):
    merged=serial.Model(128,2,'direct').to('cuda')
    with torch.no_grad():
        dst=dict(merged.named_parameters());srcs=[dict(m.named_parameters()) for m in locals_]
        for name,p in dst.items():
            if name.startswith('parts.'):
                branch=int(name.split('.')[2]);p.copy_(srcs[branch][name])
            else:p.copy_(shared[name])
    return merged

def run(seed,data,steps=24,lr=0.01):
    start=common.begin(seed);base=serial.Model(128,2,'direct');locals_=[base,copy.deepcopy(base)]
    pmap=[dict(m.named_parameters()) for m in locals_]
    shared_names=[n for n in pmap[0] if not n.startswith('parts.')]
    global_shared={n:pmap[0][n].detach().clone() for n in shared_names}
    c=[{n:torch.zeros_like(global_shared[n]) for n in shared_names} for _ in range(2)]
    cglobal={n:torch.zeros_like(global_shared[n]) for n in shared_names}
    batches,val=common.batches(data,seed,steps);hist=[];sync_s=correction_s=val_s=0.;client_losses=[]
    rounds=steps//2
    for r in range(rounds):
        local_y=[];c_old=[{n:v.clone() for n,v in ci.items()} for ci in c]
        for j in (0,1):
            m=locals_[j];ps=pmap[j]
            with torch.no_grad():
                for n in shared_names:ps[n].copy_(global_shared[n])
            b=batches[2*r+j];m.zero_grad(set_to_none=True)
            loss=common.ce(m(b[:,:-1],j),b);loss.backward();client_losses.append(float(loss.detach().item()))
            t0=common.clock()
            # SCAFFOLD correction g_i - c_i + c on shared consensus variables.
            for n in shared_names:ps[n].grad.add_(cglobal[n]-c[j][n])
            correction_s+=common.clock()-t0
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
            x_before={n:global_shared[n].clone() for n in shared_names}
            with torch.no_grad():
                for n,p in ps.items():
                    if p.grad is not None:p.add_(p.grad,alpha=-lr)
                y={n:ps[n].detach().clone() for n in shared_names}
                # Option-II control update using the actual local displacement.
                for n in shared_names:c[j][n].add_(cglobal[n],alpha=-1.).add_(x_before[n]-y[n],alpha=1/lr)
            local_y.append(y)
        t0=common.clock()
        with torch.no_grad():
            for n in shared_names:
                global_shared[n].copy_((local_y[0][n]+local_y[1][n])*0.5)
                cglobal[n].copy_((c[0][n]+c[1][n])*0.5)
        sync_s+=common.clock()-t0
        if (r+1)%4==0 or r+1==rounds:
            t0=common.clock();merged=make_integrated(locals_,global_shared)
            with torch.no_grad():lv=common.ce(merged(val[:,:-1]),val).item()
            val_s+=common.clock()-t0;del merged
            hist.append({'step':2*(r+1),'loss':lv,'elapsed':common.clock()-start})
    torch.cuda.synchronize();end=common.clock()
    return {'seed':seed,'mode':'H06_SCAFFOLD_shared_consensus','d':128,'parent_params':867328,
      'stored_parameters_two_replicas':1734656,'steps':steps,'tokens':common.B*common.T*steps,
      'loss':lv,'seconds':end-start,'lr':lr,'control_bytes':sum(v.numel()*v.element_size() for dct in [cglobal,*c] for v in dct.values()),
      'control_correction_seconds':correction_s,'shared_consensus_seconds':sync_s,'validation_integration_seconds':val_s,
      'mean_local_loss':sum(client_losses)/len(client_losses),'history':hist,**common.memory()}

def run_sgd_control(seed,data,mode,steps=24,lr=0.01):
    start=common.begin(seed);x=1 if mode=='dense_sgd' else 2
    m=serial.Model(128,x,'dense' if x==1 else 'direct');opt=torch.optim.SGD(m.parameters(),lr=lr)
    batches,val=common.batches(data,seed,steps);hist=[]
    for i,b in enumerate(batches):
        opt.zero_grad(set_to_none=True);j=None if x==1 else i%2
        loss=common.ce(m(b[:,:-1],j),b);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if (i+1)%8==0 or i+1==steps:
            with torch.no_grad():lv=common.ce(m(val[:,:-1]),val).item()
            hist.append({'step':i+1,'loss':lv,'elapsed':common.clock()-start})
    torch.cuda.synchronize();end=common.clock()
    return {'seed':seed,'mode':mode,'d':128,'params':sum(p.numel() for p in m.parameters()),'steps':steps,
      'tokens':common.B*common.T*steps,'loss':lv,'seconds':end-start,'lr':lr,'history':hist,**common.memory()}

def main():
    data=common.corpus('verse');p=OUT/'H06_scaffold.jsonl'
    done={(r['mode'],r['seed']) for r in (json.loads(s) for s in p.read_text().splitlines())} if p.exists() else set()
    for mode in ('dense_sgd','phase_ii_direct_sgd','H06_SCAFFOLD_shared_consensus'):
      for seed in (17,37,73):
        if (mode,seed) in done:continue
        row=run_sgd_control(seed,data,mode) if mode!='H06_SCAFFOLD_shared_consensus' else run(seed,data)
        with p.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
if __name__=='__main__':main()
