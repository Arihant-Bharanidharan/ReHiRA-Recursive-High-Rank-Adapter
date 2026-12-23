"""Overlap-local gradient agreement for trained 867K H01 checkpoints."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,screen_overlap,synapse_benchmark as syn,torch
from torch.nn import functional as F
OUT=ROOT/'results'/'chimera';PATH=OUT/'SYNAPSE_FRAGMENT_GRADIENTS_867K.jsonl';SEEDS=(17,37,73);MODE='H01_overlap16_cycle32'
def loss(model,xb,j):
    logits=model(xb[:,:-1],j);target=xb[:,1:];return F.cross_entropy(logits.reshape(-1,256),target.reshape(-1),ignore_index=0)
def main():
    done={(r['task'],r['seed']) for r in map(json.loads,PATH.read_text().splitlines())} if PATH.exists() else set()
    for task in syn.TASKS:
      for seed in SEEDS:
        if (task,seed) in done:continue
        _,val,_=syn.dataset(task,seed);xb=val[0][:8]
        m=screen_overlap.make_model(128,16).to(common.D)
        st=torch.load(syn.CK/f'{task}_{MODE}_{seed}.pt',map_location=common.D,weights_only=False);m.load_state_dict(st['model'])
        vectors=[];norms=[]
        for j in (0,1):
            m.zero_grad(set_to_none=True);loss(m,xb,j).backward();pieces=[]
            lo,hi=m.regions[1][0],m.regions[0][1]
            for blocks in m.parts:
                b=blocks[j];start=m.regions[j][0]
                for k in range(3):pieces.append(b[k].grad[lo-start:hi-start].detach().reshape(-1).double().cpu())
            g=torch.cat(pieces);vectors.append(g);norms.append(float(torch.linalg.vector_norm(g).item()))
        a,b=vectors;cos=float(torch.dot(a,b)/(torch.linalg.vector_norm(a)*torch.linalg.vector_norm(b)).clamp_min(1e-30))
        row={'task':task,'seed':seed,'mode':MODE,'overlap_channels':16,'overlap_gradient_coordinates':a.numel(),'fragment_gradient_cosine_on_overlap':cos,'fragment_gradient_norms':norms,
             'scope':'same-batch overlap-local FFN gradients from the two local branch forwards; not a full cross-fragment Hessian or global gradient-alignment estimate'}
        with PATH.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps({'task':task,'seed':seed,'overlap_gradient_cosine':cos}),flush=True)
        del m,st;torch.cuda.empty_cache()
if __name__=='__main__':main()
