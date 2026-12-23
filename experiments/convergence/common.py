import json,sys,random,hashlib,math,time,gc
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from rehira import DATA,digest
from rehira.metrics import memory,clock
from safetensors.torch import save_file

C=json.loads(Path('configs/convergence.json').read_text())
R=Path('results/convergence')
R.mkdir(parents=True,exist_ok=True)
(R/'checkpoints').mkdir(exist_ok=True)
D='cuda'
B,T=C['batch'],C['context']
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False

def tensor(data):
    return torch.from_numpy(np.frombuffer(data,dtype=np.uint8).copy()).to(D,dtype=torch.long)

def corpus(kind='code'):
    if kind=='verse':
        a=(DATA/'input.txt').read_bytes()
        return tensor(a[:int(.9*len(a))]),tensor(a[int(.9*len(a)):])
    files={}
    def read(key):
        parts=[]
        for name in C['python_'+key]:
            f=Path(sys.base_prefix)/'Lib'/(name+'.py')
            raw=f.read_bytes().replace(b'\r\n',b'\n')
            files[name]=hashlib.sha256(raw).hexdigest()
            parts.append(raw)
        return tensor(b'\n'.join(parts))
    train,val,test=map(read,['train','val','test'])
    manifest=dict(python=sys.version,files=files,lengths=[len(train),len(val),len(test)])
    out=R/'corpus.json'
    if out.exists():
        assert json.loads(out.read_text())['files']==files,'Python corpus changed'
    else:
        out.write_text(json.dumps(manifest,indent=2))
    return train,test if kind=='test' else val

def batches(data,seed,n):
    train,val=data
    idx=torch.randint(len(train)-T,(n,B),generator=torch.Generator().manual_seed(seed+100))
    span=torch.arange(T+1,device=D)
    samples=train[idx.to(D)[:,:,None]+span]
    starts=torch.linspace(0,len(val)-T-1,C['validation_rows']).long().to(D)
    return samples,val[starts[:,None]+span]

def ce(z,b):
    return F.cross_entropy(z.flatten(0,1),b[:,1:].reshape(-1))

def begin(seed):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    return clock()

def optim(ps,lr=.001):
    return torch.optim.AdamW(ps,lr=lr,weight_decay=.01,fused=True)

def record(name,row):
    with (R/(name+'.jsonl')).open('a') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')

def checkpoint(name,model,extra=None):
    state={k:v.detach().contiguous().clone() for k,v in model.state_dict().items()}
    if extra: state.update(extra)
    dest=R/'checkpoints'/(name+'.safetensors')
    save_file(state,str(dest))
    return digest(dest)

def session(key,jobs,run):
    path=R/(key+'.jsonl')
    done=set()
    if path.exists():
        done={tuple(json.loads(s)['job']) for s in path.read_text().splitlines()}
    random.Random(711).shuffle(jobs)
    for job in jobs:
        if job in done: continue
        try:
            result=run(*job)
            print(job,round(result['loss'],5),round(result['seconds'],3),flush=True)
        except torch.cuda.OutOfMemoryError:
            result={'failure':'OOM'}
            gc.collect()
            torch.cuda.empty_cache()
        record(key,dict(job=job,**result))
