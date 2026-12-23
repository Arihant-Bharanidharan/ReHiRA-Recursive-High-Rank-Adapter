import sys,json,math,time,random,gc,subprocess,os
from pathlib import Path
import numpy as np,psutil,torch
from torch import nn
import torch.nn.functional as F
sys.path.insert(0,str(Path('experiments/convergence').resolve()))
import common as old
from rehira.metrics import clock,memory
from rehira import DATA,digest
from safetensors.torch import save_file
C=json.loads(Path('configs/armageddon.json').read_text())
R=Path('results/armageddon')
R.mkdir(exist_ok=True,parents=True)
(R/'checkpoints').mkdir(exist_ok=True)
B,T=C['batch'],C['context']
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False

def write(key,row):
    with (R/(key+'.jsonl')).open('a') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n')

def rows(key):
    path=R/(key+'.jsonl')
    return list(map(json.loads,path.read_text().splitlines())) if path.exists() else []

def env():
    cmd=['nvidia-smi','--query-gpu=temperature.gpu,utilization.gpu,clocks.current.graphics,memory.used','--format=csv,noheader,nounits']
    return list(map(int,subprocess.check_output(cmd,text=True).strip().split(',')))

def gate():
    t=time.perf_counter()
    for i in range(6):
        info=env()
        load=psutil.cpu_percent(.22)
        if info[0]<C['temp_pause_c'] and load<C['cpu_pause_pct']:break
        time.sleep(3)
    if info[0]>=88:raise RuntimeError('Cooling required')
    return dict(gpu=info,cpu=load,pause=time.perf_counter()-t)

def run_jobs(stage,jobs,fn,every=5):
    done={tuple(a['job']) for a in rows(stage)}
    tag={}
    for i,j in enumerate(jobs):
        if j in done:continue
        if not tag or i%every==0:
            tag=gate()
            write('conditions',dict(stage=stage,index=i,**tag))
        psutil.cpu_percent(None)
        try:
            a=fn(*j)
            print(j,round(a['seconds'],3),round(a.get('loss',0),4),flush=True)
        except torch.cuda.OutOfMemoryError:
            a=dict(failure='OOM')
            gc.collect()
            torch.cuda.empty_cache()
        write(stage,dict(job=j,pre=tag,cpu=psutil.cpu_percent(None),**a))
