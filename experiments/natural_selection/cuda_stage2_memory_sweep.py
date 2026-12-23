"""Unprofiled 6.6M memory/timing retest without GPU rank snapshots."""
import json, os, sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA",str(ROOT.parents[1]/"work"))
sys.path[:0]=[str(ROOT/"experiments"/"convergence"),str(ROOT/"src")]
from common import corpus
from serial import run

OUT=ROOT/"results"/"colosseum"/"cuda_stage2_memory_sweep.jsonl"
SEEDS=(101,131,163)
MODES=[("dense_parent",1,"dense"),("smaller_dense",1,"dense"),
       ("direct_x2",2,"direct"),("direct_x4",4,"direct"),
       ("variance_x2",2,"variance"),("variance_x4",4,"variance"),
       ("mean_x2",2,"mean"),("mean_x4",4,"mean"),
       ("correct_x2",2,"correct"),("uneven_x2",2,"uneven"),
       ("static_x2",2,"static"),("rigl_x2",2,"rigl")]
JOBS=[(s,n,336 if n=="smaller_dense" else 364,x,m) for n,x,m in MODES for s in SEEDS]

def main():
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    data=corpus("verse"); done=set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            r=json.loads(line); done.add((r["candidate"],r["seed"]))
    run(data,997,128,1,"dense",2,save=False); torch.cuda.synchronize()
    for seed,name,d,x,mode in JOBS:
        if (name,seed) in done: continue
        row=run(data,seed,d,x,mode,12,save=False); torch.cuda.synchronize()
        row.update({"candidate":name,"seed":seed,"device":torch.cuda.get_device_name(0),
                    "pass":"memory_and_unprofiled_timing_without_rank_snapshot",
                    "phase2_source_sha256":"be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882"})
        with OUT.open("a",encoding="utf8") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        print(json.dumps({"candidate":name,"seed":seed,"seconds":row["seconds"],
                          "vram":row.get("vram"),"reserved":row.get("reserved")}),flush=True)

if __name__=="__main__": main()
