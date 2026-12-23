"""Resumable representation diagnostics on the existing SYNAPSE checkpoints."""
from __future__ import annotations
import json, sys, os
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common, serial, screen_overlap, synapse_benchmark as syn
OUT=ROOT/'results'/'chimera'; STAGE=sys.argv[1] if len(sys.argv)>1 else '867k'
PATH=OUT/('SYNAPSE_REPRESENTATIONS_25M_V2.jsonl' if STAGE=='25m' else 'SYNAPSE_REPRESENTATIONS.jsonl')
MODES=(('smaller_dense_19m','phase_ii_direct_x2_25m','H01_overlap16_cycle32_25m') if STAGE=='25m' else syn.MODES[1:])
TASKS=syn.TASKS; SEEDS=(17,37,73); D=720 if STAGE=='25m' else 128; SMALL=632 if STAGE=='25m' else 112

def cka(a,b):
    a=a.double();b=b.double();a=a-a.mean(0,keepdim=True);b=b-b.mean(0,keepdim=True)
    ga=a@a.T;gb=b@b.T
    ga-=ga.mean(0,keepdim=True);ga-=ga.mean(1,keepdim=True);gb-=gb.mean(0,keepdim=True);gb-=gb.mean(1,keepdim=True)
    den=torch.linalg.vector_norm(ga)*torch.linalg.vector_norm(gb)
    return float(((ga*gb).sum()/den.clamp_min(1e-30)).item())

def erank(x):
    # MX450 FP64 SVD is unusually slow. The right Gram matrix has identical
    # nonzero singular values and is diagonalised on CPU in FP64.
    z=x.detach().to(device='cpu',dtype=torch.float64)
    gram=z.T@z
    eig=torch.linalg.eigvalsh(gram).clamp_min(0)
    s=torch.sqrt(eig[eig>0])
    if not s.numel(): return 0.,0
    tol=max(x.shape)*torch.finfo(torch.float64).eps*s.max()
    p=s/s.sum();return float(torch.exp(-(p*torch.log(p.clamp_min(1e-300))).sum()).item()),int((s>tol).sum().item())

def construct(mode,seed):
    torch.manual_seed(seed)
    if STAGE!='25m': return syn.model_for(mode,seed).to(common.D)
    if mode=='H01_overlap16_cycle32_25m': return screen_overlap.make_model(D,16).to(common.D)
    if mode=='phase_ii_direct_x2_25m': return serial.Model(D,2,'direct').to(common.D)
    return serial.Model(SMALL if mode=='smaller_dense_19m' else D,1,'dense').to(common.D)
def capture(model,mode,xb):
    vals=[];hooks=[]
    for layer in model.att:
        hooks.append(layer[3].register_forward_hook(lambda _m,_i,o,vals=vals: vals.append(o.detach())))
    with torch.no_grad():
        if mode in ('phase_ii_direct_x2','H01_overlap16_cycle32'): model(xb,None)
        else:model(xb)
    for h in hooks:h.remove()
    return vals

def main():
    done={(r['task'],r['seed'],r['mode']) for r in map(json.loads,PATH.read_text().splitlines())} if PATH.exists() else set()
    for task in TASKS:
      for seed in SEEDS:
        _,val,_=syn.dataset(task,seed)
        xb=val[0][:8]
        dense_mode='dense_parent_25m' if STAGE=='25m' else 'dense_867k'
        dense=construct(dense_mode,seed)
        dense_ck=(syn.CK/f'25m_{task}_{dense_mode}_{seed}.pt') if STAGE=='25m' else syn.CK/f'{task}_{dense_mode}_{seed}.pt'
        ds=torch.load(dense_ck,map_location=common.D,weights_only=False);dense.load_state_dict(ds['model'])
        da=capture(dense,dense_mode,xb)
        for mode in MODES:
          if (task,seed,mode) in done:continue
          ck=(syn.CK/f'25m_{task}_{mode}_{seed}.pt') if STAGE=='25m' else syn.CK/f'{task}_{mode}_{seed}.pt';m=construct(mode,seed)
          state=torch.load(ck,map_location=common.D,weights_only=False);m.load_state_dict(state['model'])
          aa=capture(m,mode,xb)
          layer_cka=[cka(x.reshape(-1,x.shape[-1])[:512],y.reshape(-1,y.shape[-1])[:512]) for x,y in zip(da,aa)]
          # Weight-change rank relative to the same seed's untrained parent initialization.
          init=construct(mode,seed)
          ranks=[]
          for layer_i in range(4):
            # Materialize unique parent rows, averaging overlap copies before differencing.
            base=screen_overlap.as_dense(init,init.parts[layer_i])[0]
            trained=screen_overlap.as_dense(m,m.parts[layer_i])[0]
            delta=trained-base
            re,alg=erank(delta);ranks.append({'effective_rank':re,'algebraic_rank':alg,'shape':list(delta.shape)})
          row={'stage':STAGE,'task':task,'seed':seed,'mode':mode,'reference':dense_mode,'checkpoint_step':state['step'],
               'layer_linear_CKA':layer_cka,'mean_linear_CKA':sum(layer_cka)/len(layer_cka),
               'ffn_input_update_effective_rank_by_layer':ranks,
               'effective_rank_method':'FP64 CPU eigvalsh of reconstructed parent delta Gram matrix',
               'interpretation':'activation similarity and one-projection update-rank diagnostics only; not capability proof'}
          with PATH.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
          print(json.dumps({'task':task,'seed':seed,'mode':mode,'mean_linear_CKA':row['mean_linear_CKA']},allow_nan=False),flush=True)
          del m,init,state,aa;torch.cuda.empty_cache()
        del dense,ds,da;torch.cuda.empty_cache()
if __name__=='__main__':main()
