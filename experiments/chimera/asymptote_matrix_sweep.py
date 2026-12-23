"""Isolated CUDA matrix workload sweep. Never a whole-model acceleration claim."""
from __future__ import annotations
import gc,json,os,sys,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'src'))
import torch
OUT=ROOT/'results'/'chimera';DEVICE='cuda'

def one(n,m,x,seed=37,steps=None):
    steps=8*x if steps is None else steps
    torch.manual_seed(seed);torch.cuda.reset_peak_memory_stats()
    a=torch.randn(m,n,device=DEVICE);teacher=torch.randn(n,n,device=DEVICE)
    y=(a@teacher).detach()
    widths=[n//x+(1 if j<n%x else 0) for j in range(x)]
    # Warm CUDA kernels with disposable weights so all timed fragments retain
    # identical initial values and receive the same number of updates.
    warm_w=torch.nn.Parameter(teacher[:,:widths[0]].detach().clone())
    warm_opt=torch.optim.AdamW([warm_w],lr=1e-3,fused=True)
    aa=a.detach().requires_grad_(True);pred=aa@warm_w
    torch.nn.functional.mse_loss(pred,y[:,:widths[0]]).backward();warm_opt.step()
    del warm_w,warm_opt,aa,pred
    weights=[];off=0
    for w in widths:
        weights.append(torch.nn.Parameter(teacher[:,off:off+w].detach().clone()));off+=w
    opt=torch.optim.AdamW(weights,lr=1e-3,fused=True)
    torch.cuda.synchronize()
    times=[];analytical=0
    for i in range(steps):
        j=i%x;opt.zero_grad(set_to_none=True)
        aa=a.detach().requires_grad_(True)
        lo=sum(widths[:j]);hi=lo+widths[j]
        t0=torch.cuda.Event(enable_timing=True);t1=torch.cuda.Event(enable_timing=True)
        t0.record();pred=aa@weights[j];loss=torch.nn.functional.mse_loss(pred,y[:,lo:hi]);loss.backward();opt.step();t1.record()
        torch.cuda.synchronize();times.append(t0.elapsed_time(t1)/1000)
        # Matmul forward plus input- and weight-gradient GEMMs, in FLOPs.
        analytical+=6*m*n*widths[j]
    torch.cuda.synchronize();t0=torch.cuda.Event(enable_timing=True);t1=torch.cuda.Event(enable_timing=True)
    t0.record();integrated=torch.cat(weights,dim=1);t1.record();torch.cuda.synchronize()
    integration=t0.elapsed_time(t1)/1000
    info={'n_matrix_dimension':n,'m_batch_rows':m,'X':x,'weight_parameters':n*n,
      'local_widths':widths,'steps':steps,'tokens_or_rows_processed':m*steps,
      'parameter_updates_per_fragment':steps//x,'equal_parameter_update_exposure':True,
      'matched_total_token_exposure':x==1,'analytical_matmul_flops':analytical,
      'measured_compute_seconds_mean':sum(times)/len(times),'measured_compute_seconds_median':sorted(times)[len(times)//2],
      'estimated_flops_per_second':analytical/max(sum(times),1e-30),
      'integration_seconds':integration,'matched_parameter_exposure':True,
      'classification':'isolated matrix workload only',
      'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}
    del integrated,opt,weights,a,teacher,y;gc.collect();torch.cuda.empty_cache()
    return info

def main():
    path=OUT/'ASYMPTOTE_MATRIX_SWEEP_v2.jsonl'
    done={(r['n_matrix_dimension'],r['m_batch_rows'],r['X']) for r in
        (json.loads(s) for s in path.read_text().splitlines())} if path.exists() else set()
    jobs=[(n,256,x) for n in (128,256,512,1024,2048,4096) for x in (1,2,4,8,16) if n%x==0]
    jobs += [(8192,256,1),(128,128,1),(256,256,1),(512,512,1),(1024,1024,1),(2048,2048,1)]
    jobs += [(n,n,x) for n in (128,256,512,1024,2048) for x in (1,2,4,8,16) if n%x==0]
    jobs=list(dict.fromkeys(jobs))
    for n,m,x in jobs:
        if (n,m,x) in done:continue
        try:r=one(n,m,x)
        except torch.cuda.OutOfMemoryError as e:
            r={'n_matrix_dimension':n,'m_batch_rows':m,'X':x,'failure':'CUDA OOM','detail':str(e)}
            gc.collect();torch.cuda.empty_cache()
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
        print(json.dumps(r),flush=True)
if __name__=='__main__':main()
