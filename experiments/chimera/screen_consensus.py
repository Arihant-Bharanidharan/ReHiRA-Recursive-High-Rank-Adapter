"""H02 ADMM-consensus adaptation over two fragment-local parent replicas."""
from __future__ import annotations
import copy,gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT); sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'))
import common,serial,torch
from torch.nn import functional as F
OUT=ROOT/'results'/'chimera'

def run(seed,data,steps=24,rho=0.01,cycle=8):
    start=common.begin(seed)
    base=serial.Model(128,2,'direct')
    local=[base,copy.deepcopy(base)]
    opts=[common.optim(m.parameters()) for m in local]
    shared_names=[n for n,p in base.named_parameters() if not n.startswith('parts.')]
    params=[dict(m.named_parameters()) for m in local]
    z={n:params[0][n].detach().clone() for n in shared_names}
    dual=[{n:torch.zeros_like(z[n]) for n in shared_names} for _ in range(2)]
    batches,val=common.batches(data,seed,steps)
    histories=[]; sync_s=penalty_s=val_s=0.;loss_value=None; primal=0.
    for i,b in enumerate(batches):
        j=i%2;m=local[j];opt=opts[j];opt.zero_grad(set_to_none=True)
        logits=m(b[:,:-1],j)
        loss=common.ce(logits,b)
        t0=common.clock()
        penalty=[]
        for n in shared_names:
            q=params[j][n]-z[n]+dual[j][n]
            penalty.append(q.square().mean())
        penalty_value=torch.stack(penalty).mean()*rho/2
        loss=loss+penalty_value
        penalty_s+=common.clock()-t0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step();loss_value=float(loss.detach().item())
        if (i+1)%cycle==0 or i+1==len(batches):
            t0=common.clock()
            with torch.no_grad():
                resid=[]
                for n in shared_names:
                    p0,p1=params[0][n],params[1][n]
                    znew=(p0+dual[0][n]+p1+dual[1][n])*0.5
                    dual[0][n].add_(p0-znew);dual[1][n].add_(p1-znew)
                    z[n].copy_(znew)
                    resid.append((p0-znew).square().mean()+(p1-znew).square().mean())
                primal=float(torch.stack(resid).mean().sqrt().item())
            sync_s+=common.clock()-t0
            # Integrate one parent using consensus shared parameters and each
            # replica's uniquely owned FFN fragment.
            merged=serial.Model(128,2,'direct').to(common.D)
            with torch.no_grad():
                target=dict(merged.named_parameters())
                state0=dict(local[0].named_parameters());state1=dict(local[1].named_parameters())
                for n in target:
                    if n.startswith('parts.'):
                        branch=int(n.split('.')[2]); src=state0 if branch==0 else state1
                        target[n].copy_(src[n])
                    else: target[n].copy_(z[n])
                lv=common.ce(merged(val[:,:-1]),val).item()
            del merged
            histories.append({'step':i+1,'loss':lv,'elapsed':common.clock()-start,'consensus_primal_rms':primal})
    torch.cuda.synchronize();end=common.clock()
    return {'seed':seed,'mode':'H02_ADMM_consensus','d':128,'x':2,'parent_params':sum(p.numel() for p in base.parameters()),
      'stored_params_two_replicas':sum(p.numel() for m in local for p in m.parameters()),
      'steps':steps,'tokens':common.B*common.T*steps,'loss':histories[-1]['loss'],'seconds':end-start,
      'rho':rho,'sync_cycle':cycle,'penalty_seconds':penalty_s,'consensus_sync_seconds':sync_s,
      'final_consensus_primal_rms':primal,'history':histories,**common.memory()}

def main():
    data=common.corpus('verse');path=OUT/'H02_consensus.jsonl'
    done={json.loads(s)['seed'] for s in path.read_text().splitlines()} if path.exists() else set()
    for seed in (17,37,73):
        if seed in done:continue
        try: row=run(seed,data)
        except torch.cuda.OutOfMemoryError as e:
            row={'seed':seed,'failure':'CUDA OOM','detail':str(e)};gc.collect();torch.cuda.empty_cache()
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
if __name__=='__main__':main()
