"""Feature activation-correlation preservation on 25.337M SYNAPSE checkpoints."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,serial,screen_overlap,synapse_benchmark as syn,torch
OUT=ROOT/'results'/'chimera';PATH=OUT/'SYNAPSE_ACTIVATION_CORRELATION_25M.jsonl';D=720;SEEDS=(17,37,73)
MODES=('phase_ii_direct_x2_25m','H01_overlap16_cycle32_25m')
def model(mode,seed):
    torch.manual_seed(seed)
    if mode=='H01_overlap16_cycle32_25m':return screen_overlap.make_model(D,16).to(common.D)
    if mode=='dense_parent_25m':return serial.Model(D,1,'dense').to(common.D)
    return serial.Model(D,2,'direct').to(common.D)
def acts(m,xb):
    out=[];hooks=[]
    for block in m.att:hooks.append(block[3].register_forward_hook(lambda _m,_i,o,out=out:out.append(o.detach())))
    with torch.no_grad():m(xb)
    for h in hooks:h.remove()
    return out
def corr(a):
    x=a.reshape(-1,a.shape[-1])[:512].to(device='cpu',dtype=torch.float64);x=x-x.mean(0,keepdim=True)
    cov=x.T@x;scale=torch.sqrt(torch.diag(cov).clamp_min(1e-30));return cov/(scale[:,None]*scale[None,:]).clamp_min(1e-30)
def main():
    done={(r['task'],r['seed'],r['mode']) for r in map(json.loads,PATH.read_text().splitlines())} if PATH.exists() else set()
    for task in syn.TASKS:
      for seed in SEEDS:
        _,val,_=syn.dataset(task,seed);xb=val[0][:8];dense=model('dense_parent_25m',seed)
        st=torch.load(syn.CK/f'25m_{task}_dense_parent_25m_{seed}.pt',map_location=common.D,weights_only=False);dense.load_state_dict(st['model']);da=acts(dense,xb)
        dc=[corr(x) for x in da]
        for mode in MODES:
          if (task,seed,mode) in done:continue
          m=model(mode,seed);st=torch.load(syn.CK/f'25m_{task}_{mode}_{seed}.pt',map_location=common.D,weights_only=False);m.load_state_dict(st['model']);aa=acts(m,xb)
          sims=[];deltas=[]
          for a,b in zip(dc,aa):
            cc=corr(b);sims.append(float(torch.nn.functional.cosine_similarity(a.reshape(1,-1),cc.reshape(1,-1)).item()));deltas.append(float(torch.linalg.matrix_norm(a-cc).item()/torch.linalg.matrix_norm(a).clamp_min(1e-30).item()))
          row={'stage':'25.337M','task':task,'seed':seed,'mode':mode,'reference':'dense_parent_25m','layer_correlation_matrix_cosine':sims,'mean_matrix_cosine':sum(sims)/len(sims),'layer_relative_frobenius_error':deltas,'mean_relative_frobenius_error':sum(deltas)/len(deltas),'sampled_token_positions_per_layer':512}
          with PATH.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
          print(json.dumps({'task':task,'seed':seed,'mode':mode,'mean_matrix_cosine':row['mean_matrix_cosine']}),flush=True)
          del m,st,aa;torch.cuda.empty_cache()
        del dense,da,dc;torch.cuda.empty_cache()
if __name__=='__main__':main()
