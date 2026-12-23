"""Stage B queue for promising H01 geometry versus paired dense and Phase II."""
import json,os,sys,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,serial,screen_overlap,torch
OUT=ROOT/'results'/'chimera';DATA=common.corpus('verse');D=364;STEPS=24

def main():
    path=OUT/'stage_b_6_589m.jsonl'
    done={(r['seed'],r['mode']) for r in (json.loads(s) for s in path.read_text().splitlines())} if path.exists() else set()
    # Warm CUDA outside measured configurations.
    torch.manual_seed(991);warm=serial.Model(D,1,'dense').to('cuda');x=torch.randint(0,256,(4,64),device='cuda')
    common.ce(warm(x[:,:-1]),x).backward();torch.cuda.synchronize();del warm,x;gc.collect();torch.cuda.empty_cache()
    for seed in (101,131,163):
        jobs=[('dense',None),('phase_ii_direct_x2',None),('H01_overlap16_reconcile32',(16,32))]
        for mode,geom in jobs:
            if (seed,mode) in done:continue
            if mode=='dense': row=serial.run(DATA,seed,D,1,'dense',STEPS)
            elif mode=='phase_ii_direct_x2': row=serial.run(DATA,seed,D,2,'direct',STEPS)
            else: row=screen_overlap.run(seed,DATA,d=D,steps=STEPS,overlap=geom[0],cycle=geom[1],label=mode)
            row['stage']='B_6589384';row['comparison_seed']=seed
            with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
            print(json.dumps(row),flush=True)
if __name__=='__main__':main()
