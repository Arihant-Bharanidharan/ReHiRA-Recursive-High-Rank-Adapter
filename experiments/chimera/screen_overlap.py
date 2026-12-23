"""CHIMERA H01 pilot: overlapping channel fragments with exact single-parent inference.

This runner imports the existing Phase II model implementation unchanged.  The
only candidate-side change duplicates 32 boundary FFN channels and averages
their parameter copies at every eight-step reconciliation.  Inference first
averages boundary parameter copies and then executes one dense parent FFN.
"""
from __future__ import annotations
import json, math, sys, time, gc
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments' / 'convergence'))
import common
import serial
import torch
from torch import nn
from torch.nn import functional as F

OUT = ROOT / 'results' / 'chimera'
OUT.mkdir(parents=True, exist_ok=True)
PHASE2 = ROOT / 'experiments' / 'convergence' / 'serial.py'

def as_dense(model, blocks=None):
    """Materialize the unique parent FFN channel parameters by overlap averaging."""
    blocks = model.parts[0] if blocks is None else blocks
    ranges = model.regions
    width = model.d*4
    vals = []
    for k in range(3):
        shape = (width,) + tuple(blocks[0][k].shape[1:])
        acc = torch.zeros(shape, device=blocks[0][k].device, dtype=blocks[0][k].dtype)
        count = torch.zeros(width, device=acc.device, dtype=acc.dtype)
        for b, (lo,hi) in zip(blocks, ranges):
            acc[lo:hi] += b[k].detach()
            count[lo:hi] += 1
        vals.append(acc / count.view((-1,) + (1,)*(acc.ndim-1)))
    return vals

def overlap_forward(self, ids, j=None, return_boundary=False):
    h = self.io.emb(ids) + self.io.pos.weight[:ids.size(1)]
    n,t,d = h.shape
    for m, blocks in zip(self.att, self.parts):
        ln,qkv,proj,norm = m
        q,k,v = [a.view(n,t,4,d//4).transpose(1,2) for a in qkv(ln(h)).chunk(3,-1)]
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        h = h + proj(y.transpose(1,2).reshape(n,t,d))
        z = norm(h)
        if j is None:
            p = as_dense(self, blocks)
            u = F.gelu(F.linear(z,p[0],p[1])) @ p[2]
        else:
            p = blocks[j]
            u = F.gelu(F.linear(z,p[0],p[1])) @ p[2]
        h = h + u + m.postbias
    logits = self.io.head(self.io.norm(h))
    return (logits,h) if return_boundary else logits

@torch.no_grad()
def reconcile_overlap(model, opt):
    # Average duplicated channel parameters and Adam moments at every boundary.
    for a,b in model.parts:
      (alo, ahi),(blo, bhi) = model.regions
      for k in range(3):
        pa,pb = a[k],b[k]
        lo,hi = max(alo,blo),min(ahi,bhi)
        avg = (pa[lo-alo:hi-alo] + pb[lo-blo:hi-blo]) * 0.5
        pa[lo-alo:hi-alo].copy_(avg)
        pb[lo-blo:hi-blo].copy_(avg)
        sa,sb = opt.state.get(pa,{}),opt.state.get(pb,{})
        for key in ('exp_avg','exp_avg_sq'):
            if key in sa and key in sb:
                mavg = (sa[key][lo-alo:hi-alo] + sb[key][lo-blo:hi-blo]) * 0.5
                sa[key][lo-alo:hi-alo].copy_(mavg)
                sb[key][lo-blo:hi-blo].copy_(mavg)

def make_model(d, overlap=64):
    m = serial.Model(d,2,'direct')
    assert overlap > 0 and overlap % 2 == 0 and overlap < 2*d
    mid=2*d
    starts=[0,mid-overlap//2]; ends=[mid+overlap//2,4*d]
    newparts=[]
    for blocks in m.parts:
        canonical=as_dense(m,blocks)
        newparts.append(nn.ModuleList([
            nn.ParameterList([nn.Parameter(canonical[k][lo:hi].clone()) for k in range(3)])
            for lo,hi in zip(starts,ends)]))
    m.parts=nn.ModuleList(newparts)
    m.regions=list(zip(starts,ends))
    m.forward = overlap_forward.__get__(m, serial.Model)
    return m

def run(seed,data,d=144,steps=24,overlap=64,cycle=8,label='H01_overlap_reconcile'):
    start=common.begin(seed)
    model=make_model(d,overlap)
    opt=common.optim(model.parameters())
    batches,val=common.batches(data,seed,steps)
    setup=common.clock()-start
    history=[]; loss=None; merge_s=val_s=0.
    for i,b in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        j=i%2
        loss=common.ce(model(b[:,:-1],j),b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (i+1)%cycle==0 or i+1==len(batches):
            t0=common.clock(); reconcile_overlap(model,opt); merge_s+=common.clock()-t0
            t0=common.clock()
            with torch.no_grad(): lv=common.ce(model(val[:,:-1]),val).item()
            now=common.clock(); val_s+=now-t0
            history.append({'step':i+1,'elapsed':now-start,'loss':lv})
    torch.cuda.synchronize()
    end=common.clock()
    info=common.memory()
    parent_params=sum(p.numel() for p in serial.Model(d,1,'dense').parameters())
    return {'seed':seed,'d':d,'x':2,'mode':label,'steps':steps,
        'params_inference':parent_params,
        'stored_params':sum(p.numel() for p in model.parameters()),
        'loss':lv,'tokens':common.B*common.T*steps,'seconds':end-start,
        'setup':setup,'merge':merge_s,'validation':val_s,'history':history,
        'overlap_channels':overlap,'reconcile_cycle':cycle,
        'parameter_coverage':'all parent FFN channels plus duplicated overlap',**info}

def run_controls(seed,d=128,steps=24):
    data=common.corpus('verse')
    rows=[]
    for mode,x in [('dense',1),('direct',2)]:
        rows.append(serial.run(data,seed,d,x,mode,steps))
    path=OUT/'controls_867k.jsonl'
    for row in rows:
        row['control_label']='optimised_dense_parent' if row['mode']=='dense' else 'protected_phase_ii_mode'
        with path.open('a',encoding='utf-8') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)

def main():
    # Three paired seeds. Append after each run for resumability.
    path=OUT/'H01_867k_v2.jsonl'
    done={json.loads(s)['seed'] for s in path.read_text().splitlines()} if path.exists() else set()
    data=common.corpus('verse')
    if not done:
        # Warm CUDA context and kernels outside all recorded runs.
        torch.manual_seed(991)
        warm=make_model(128)
        opt=common.optim(warm.parameters())
        batch,_=common.batches(data,991,2)
        for b in batch:
            opt.zero_grad(set_to_none=True)
            common.ce(warm(b[:,:-1],0),b).backward()
            opt.step()
        torch.cuda.synchronize()
        del warm,opt,batch
        gc.collect(); torch.cuda.empty_cache()
    for seed in (17,37,73):
        if seed in done: continue
        try:
            row=run(seed,data,d=128)
        except torch.cuda.OutOfMemoryError as e:
            row={'seed':seed,'failure':'CUDA OOM','detail':str(e)}
            gc.collect(); torch.cuda.empty_cache()
        with path.open('a',encoding='utf-8') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps(row),flush=True)
    run_controls_path=OUT/'controls_867k.jsonl'
    done_controls={json.loads(s)['seed'] for s in run_controls_path.read_text().splitlines()} if run_controls_path.exists() else set()
    for seed in (17,37,73):
        if seed not in done_controls: run_controls(seed)
    sweep=OUT/'H01_geometry_sweep.jsonl'
    existing={(r['overlap_channels'],r['reconcile_cycle'],r['seed']) for r in
        (json.loads(s) for s in sweep.read_text().splitlines())} if sweep.exists() else set()
    if len(existing) < 18:
        torch.manual_seed(991)
        warm=make_model(128,16)
        opt=common.optim(warm.parameters())
        batch,_=common.batches(data,991,1)
        opt.zero_grad(set_to_none=True)
        common.ce(warm(batch[0][:,:-1],0),batch[0]).backward()
        opt.step(); torch.cuda.synchronize()
        del warm,opt,batch
        gc.collect(); torch.cuda.empty_cache()
    for overlap in (16,32):
        for cycle in (8,16,32):
            for seed in (17,37,73):
                if (overlap,cycle,seed) in existing: continue
                row=run(seed,data,d=128,overlap=overlap,cycle=cycle,label='H01_geometry_sweep')
                with sweep.open('a',encoding='utf-8') as f: f.write(json.dumps(row,allow_nan=False)+'\n')
                print(json.dumps(row),flush=True)

if __name__=='__main__': main()
