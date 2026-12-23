"""Resumable 6.589M relational benchmark using the SYNAPSE held-out generators."""
from __future__ import annotations
import gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'experiments'/'convergence'));sys.path.insert(0,str(ROOT/'experiments'/'chimera'))
import common,serial,screen_overlap,synapse_benchmark as syn,torch
from torch.nn import functional as F
OUT=ROOT/'results'/'chimera';CK=OUT/'synapse_checkpoints';CK.mkdir(exist_ok=True)
STAGE=sys.argv[1] if len(sys.argv)>1 else '6m'
SEEDS=(17,37,73); STEPS=48; BATCH=4
D,SMALL_D=(720,632) if STAGE=='25m' else (364,320)
SUFFIX='25m' if STAGE=='25m' else '6m'
MODES=(f'dense_parent_{SUFFIX}',f'smaller_dense_{"19m" if SUFFIX=="25m" else "5m"}',f'phase_ii_direct_x2_{SUFFIX}',f'H01_overlap16_cycle32_{SUFFIX}')

def make(mode,seed):
    torch.manual_seed(seed)
    d=SMALL_D if mode.startswith('smaller_dense_') else D
    if mode.startswith('H01_overlap16_cycle32_'): return screen_overlap.make_model(D,16).to(common.D)
    if mode.startswith('phase_ii_direct_x2_'): return serial.Model(D,2,'direct').to(common.D)
    return serial.Model(d,1,'dense').to(common.D)

def eval_one(model,mode,data):
    xb,pos,yb=data;logits=model(xb[:,:-1],None) if mode.startswith(('phase_ii','H01')) else model(xb[:,:-1])
    target=xb[:,1:];raw=F.cross_entropy(logits.reshape(-1,256),target.reshape(-1),reduction='none').reshape_as(target)
    mask=target!=0;loss=(raw*mask).sum()/mask.sum().clamp_min(1)
    idx=torch.arange(len(xb),device=xb.device);acc=(logits[idx,(pos-1).clamp_min(0)].argmax(-1)==yb).float().mean()
    return float(loss.item()),float(acc.item())

def one(task,mode,seed):
    train,val,manifest=syn.dataset(task,seed);model=make(mode,seed);opt=common.optim(model.parameters())
    key=f'{SUFFIX}_{task}_{mode}_{seed}';ck=CK/(key+'.pt');start=common.begin(seed);step=0;hist=[]
    if ck.exists():
        st=torch.load(ck,map_location=common.D,weights_only=False);model.load_state_dict(st['model']);opt.load_state_dict(st['optimizer']);step=st['step'];hist=st['history']
    gen=torch.Generator().manual_seed(seed+3100+sum(map(ord,task)));indices=torch.randint(128,(STEPS,BATCH),generator=gen)
    for i in range(step,STEPS):
        j=i%2 if mode.startswith(('phase_ii','H01')) else None;ids=indices[i].to(common.D);xb=train[0][ids];pos=train[1][ids];yb=train[2][ids]
        opt.zero_grad(set_to_none=True)
        # Keep relational answer scoring outside the next-token objective.
        logits=model(xb[:,:-1],j) if j is not None else model(xb[:,:-1]);target=xb[:,1:]
        lm=F.cross_entropy(logits.reshape(-1,256),target.reshape(-1),ignore_index=0)
        lm.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        if mode.startswith('H01') and ((i+1)%32==0 or i+1==STEPS):screen_overlap.reconcile_overlap(model,opt)
        if (i+1)%8==0 or i+1==STEPS:
            losses=[];accs=[]
            with torch.no_grad():
                for k in range(0,64,BATCH):
                    l,a=eval_one(model,mode,(val[0][k:k+BATCH],val[1][k:k+BATCH],val[2][k:k+BATCH]));losses.append(l);accs.append(a)
            hist.append({'step':i+1,'validation_lm_loss':sum(losses)/len(losses),'relational_accuracy':sum(accs)/len(accs)})
            torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'step':i+1,'history':hist},ck)
    torch.cuda.synchronize();end=common.clock();params=sum(p.numel() for p in model.parameters());last=hist[-1]
    return {'size_stage':'25.337M parent' if SUFFIX=='25m' else '6.589M parent','task':task,'mode':mode,'seed':seed,'parameters':params,'steps':STEPS,
      'examples_seen':STEPS*BATCH,'padded_token_positions':STEPS*BATCH*64,'heldout_examples':64,
      'validation_lm_loss':last['validation_lm_loss'],'validation_perplexity':float(torch.exp(torch.tensor(last['validation_lm_loss'])).item()),
      'relational_answer_accuracy':last['relational_accuracy'],'seconds':end-start,'history':hist,'checkpoint':str(ck.relative_to(ROOT)),
      'heldout_hash_overlap':False,'train_structures':manifest['train_structures'],**common.memory()}

def main():
    path=OUT/('SYNAPSE_25_337M.jsonl' if SUFFIX=='25m' else 'SYNAPSE_6_589M.jsonl');done={(r['task'],r['mode'],r['seed']) for r in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    for task in syn.TASKS:
      for seed in SEEDS:
       for mode in MODES:
        if (task,mode,seed) in done:continue
        row=one(task,mode,seed)
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print(json.dumps({k:v for k,v in row.items() if k!='history'},allow_nan=False),flush=True)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
