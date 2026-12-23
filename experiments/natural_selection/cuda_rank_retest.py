"""Corrected FP64 rank pass for CUDA Phase II candidates at 867K and 6.6M."""
import gc, json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path[:0] = [str(ROOT / "experiments" / "convergence"), str(ROOT / "src")]
import serial as phase2_module
from common import corpus

OUT = ROOT / "results" / "colosseum" / "cuda_rank_retest.jsonl"
STAGE1 = [(name,128,x,mode) for name,x,mode in [
 ("dense_parent",1,"dense"),
 ("direct_x2",2,"direct"),("direct_x4",4,"direct"),("variance_x2",2,"variance"),
 ("variance_x4",4,"variance"),("mean_x2",2,"mean"),("mean_x4",4,"mean"),
 ("correct_x2",2,"correct"),("uneven_x2",2,"uneven"),("compact_x2",2,"compact"),
 ("static_x2",2,"static"),("rigl_x2",2,"rigl")]]
STAGE1 += [("smaller_dense",112,1,"dense")]
STAGE2 = [(name,364,x,mode) for name,x,mode in [
 ("dense_parent",1,"dense"),("direct_x2",2,"direct"),("direct_x4",4,"direct"),
 ("variance_x2",2,"variance"),("variance_x4",4,"variance"),("mean_x2",2,"mean"),
 ("mean_x4",4,"mean"),("correct_x2",2,"correct"),("uneven_x2",2,"uneven"),
 ("static_x2",2,"static"),("rigl_x2",2,"rigl")]]
STAGE2 += [("smaller_dense",336,1,"dense")]
JOBS=[(stage,name,d,x,mode,seed) for stage,spec in (("867k",STAGE1),("6.6m",STAGE2))
      for name,d,x,mode in spec for seed in (17,37,73)]

def corrected_rank(model, initial):
    now=torch.cat([part[0].detach().cpu() for part in model.parts[0]],dim=0).double()
    old=torch.cat([initial[f"parts.0.{i}.0"] for i in range(len(model.parts[0]))],dim=0).double()
    delta=now-old
    if not torch.isfinite(delta).all(): raise ValueError("non-finite update")
    s=torch.linalg.svdvals(delta)
    if not torch.isfinite(s).all(): raise ValueError("non-finite singular values")
    if s.numel()==0 or float(s.max())==0:
        rank=0; effective=0.0
    else:
        rank=int((s>s.max()*1e-6).sum())
        p=s/s.sum()
        effective=float(torch.exp(-(p[p>0]*p[p>0].log()).sum()))
    changed=total=0
    for name,pv in model.named_parameters():
        changed+=int((pv.detach().cpu()!=initial[name]).sum().item()); total+=pv.numel()
    return {"matrix":"layer0_ffn_input_projection_update","shape":list(delta.shape),
            "numerical_rank_relative_1e-6":rank,"effective_rank_entropy_s_over_sum_s":effective,
            "changed_parameter_fraction":changed/max(total,1),"precision":"FP64",
            "finite":True}

def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    data=corpus("verse"); done=set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            r=json.loads(line)
            if r.get("rank") is not None:
                done.add((r["stage"],r["candidate"],r["seed"]))
    phase2_module.run(data,997,128,1,"dense",2,save=False); torch.cuda.synchronize()
    for stage,name,d,x,mode,seed in JOBS:
        if (stage,name,seed) in done: continue
        captured={}; original=phase2_module.Model
        class CaptureModel(original):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs)
                captured['model']=self
                captured['initial']={k:v.detach().cpu().clone() for k,v in self.named_parameters()}
        phase2_module.Model=CaptureModel
        try:
            phase2_module.run(data,seed,d,x,mode,12,save=False)
            torch.cuda.synchronize()
            row={"stage":stage,"candidate":name,"seed":seed,"d":d,"mode":mode,
                 "rank":corrected_rank(captured['model'],captured['initial']),
                 "phase2_source_sha256":"be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882"}
        except Exception as exc:
            row={"stage":stage,"candidate":name,"seed":seed,"d":d,"failure":type(exc).__name__,"reason":str(exc)}
        finally:
            phase2_module.Model=original; captured.clear(); gc.collect(); torch.cuda.empty_cache()
        with OUT.open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n"); f.flush(); os.fsync(f.fileno())
        print(json.dumps({"stage":stage,"candidate":name,"seed":seed,"rank":row.get("rank"),"failure":row.get("failure")}),flush=True)

if __name__=="__main__": main()
