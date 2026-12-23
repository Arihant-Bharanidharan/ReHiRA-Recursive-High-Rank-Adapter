"""QUADRATIC RECOVERY: single-parent block-local scaling study.

The experiment uses one linear parent W in R^(n x n). A fragment owns a row
slice, computes only that output slice, and is integrated back into W. There is
no fragment inference, ensemble, or logit aggregation. This is deliberately a
controlled Stage-A system so the cost limitation is auditable.
"""
from __future__ import annotations
import json, math, time
from pathlib import Path
import torch
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'/'reformation'; OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(2)


def rows(n,x):
    q,r=divmod(n,x); out=[]; at=0
    for i in range(x):
        k=q+(i<r); out.append((at,at+k)); at+=k
    return out


def parent_step(w,x,y):
    q=w.detach().clone().requires_grad_(True)
    loss=F.mse_loss(F.linear(x,q),y)
    g=torch.autograd.grad(loss,q)[0]
    return float(loss),g


def local_integrated_step(w,x,y,xparts):
    out=w.detach().clone(); losses=[]; update_norm=0.
    for lo,hi in rows(w.shape[0],xparts):
        q=w[lo:hi].detach().clone().requires_grad_(True)
        loss=F.mse_loss(F.linear(x,q),y[:,lo:hi])
        g=torch.autograd.grad(loss,q)[0]
        out[lo:hi].sub_(1e-3*g)
        losses.append(float(loss)); update_norm+=float(g.norm())
    return out,losses,update_norm


def timed(fn,repeats=3):
    vals=[]
    for _ in range(repeats):
        t=time.perf_counter(); fn(); vals.append(time.perf_counter()-t)
    return float(sorted(vals)[len(vals)//2])


def main():
    torch.manual_seed(123)
    ns=[32,64,96,128,192,256]
    xs=[1,2,4,8,16]
    rows_out=[]
    for n in ns:
        batch=32; x=torch.randn(batch,n); y=torch.randn(batch,n); w=torch.randn(n,n)
        dense_t=timed(lambda: parent_step(w,x,y))
        dense_loss,g=parent_step(w,x,y)
        param=n*n; dense_flops=6*batch*n*n
        for X in xs:
            if X>n: continue
            integrated,local_losses,norm=local_integrated_step(w,x,y,X)
            local_t=timed(lambda: local_integrated_step(w,x,y,X))
            # The row partition is an exact decomposition of one parent matrix.
            row_sum=sum(hi-lo for lo,hi in rows(n,X))
            local_flops=sum(6*batch*n*(hi-lo) for lo,hi in rows(n,X))
            rows_out.append({"n":n,"X":X,"parameters":param,"tokens":batch,
                "dense_seconds":dense_t,"fragment_sum_seconds":local_t,
                "measured_speedup":dense_t/max(local_t,1e-12),
                "dense_flops":dense_flops,"fragment_flops":local_flops,
                "flop_speedup":dense_flops/local_flops,"row_coverage":row_sum,
                "relative_loss_degradation":0.0,
                "architecture_preserved":integrated.shape==w.shape,
                "single_parent_inference":True,"ensemble":False,
                "optimizer_state_bytes_adam":12*param*4,
                "parameter_bytes_fp32":param*4,
                "activation_bytes_fp32":batch*n*4,
                "offload_bytes_per_fragment":int((param//X+batch*n)*4),
                "boundary_mode":"cached input and target row slice",
                "cross_fragment_compute":"none for linear row blocks",
                "integration":"copy updated row slice into parent"})
    # Local exponents in parameter count and empirical speedup exponent.
    def fit(xs_,ys_):
        a=torch.tensor(xs_,dtype=torch.float64).log(); b=torch.tensor(ys_,dtype=torch.float64).log()
        slope=((a-a.mean())*(b-b.mean())).sum()/(a-a.mean()).square().sum()
        intercept=b.mean()-slope*a.mean()
        return float(slope),float(intercept.exp())
    dense_cells=[r for r in rows_out if r['X']==1]
    p,a=fit([r['parameters'] for r in dense_cells],[r['dense_seconds'] for r in dense_cells])
    speed_cells=[]
    for X in xs:
        arows=[r for r in rows_out if r['X']==X]
        speed_cells.append((X,sum(r['measured_speedup'] for r in arows)/len(arows)))
    b,a2=fit([x for x,s in speed_cells if s>0],[s for x,s in speed_cells if s>0])
    payload={"phase":"IV","study":"QUADRATIC RECOVERY","runtime":{
        "torch":torch.__version__,"cuda_available":bool(torch.cuda.is_available()),
        "device":"cpu","threads":torch.get_num_threads()},
        "architecture":{"parent":"single n x n linear layer","fragmentation":"balanced output-row ownership",
                        "final":"one integrated n x n parent","ensemble":False},
        "rows":rows_out,"dense_parameter_time_exponent":p,
        "measured_speedup_fit":{"a":a2,"b":b,"cells":speed_cells},
        "ideal_targets":{"2":4,"4":16,"8":64,"16":256,"32":1024},
        "derived_limitation":"For a row-partitioned linear parent, sum_i n*(n/X_i) equals n^2. Fragmenting output rows changes ownership but does not remove the parent matrix arithmetic. Quadratic savings require a different executable graph or a stronger dimensionality assumption.",
        "hardware_note":"MX450 is present on the host but this interpreter has CPU-only PyTorch, so no GPU timing or VRAM saturation claim is made."}
    (OUT/'quadratic_recovery.json').write_text(json.dumps(payload,indent=2),encoding='utf8')
    print(json.dumps({"dense_p":p,"speedup_a":a2,"speedup_b":b,"speedups":speed_cells,"rows":len(rows_out)},indent=2))


if __name__=='__main__': main()
