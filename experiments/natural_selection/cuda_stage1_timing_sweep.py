"""Warm, unprofiled 867K timing pass for runnable Phase II variants."""
import json,os,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT); os.environ.setdefault("REHIRA_DATA",str(ROOT.parents[1]/"work"))
sys.path[:0]=[str(ROOT/"experiments"/"convergence"),str(ROOT/"src")]
from common import corpus
from serial import run
OUT=ROOT/"results"/"colosseum"/"cuda_stage1_timing_sweep.jsonl"
SEEDS=(17,37,73)
MODES=[("dense_parent",128,1,"dense"),("smaller_dense",112,1,"dense"),
 ("direct_x2",128,2,"direct"),("direct_x4",128,4,"direct"),
 ("variance_x2",128,2,"variance"),("variance_x4",128,4,"variance"),
 ("mean_x2",128,2,"mean"),("mean_x4",128,4,"mean"),
 ("correct_x2",128,2,"correct"),("uneven_x2",128,2,"uneven"),
 ("compact_x2",128,2,"compact"),("static_x2",128,2,"static"),("rigl_x2",128,2,"rigl")]
JOBS=[(s,n,d,x,m) for n,d,x,m in MODES for s in SEEDS]
def main():
 if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
 data=corpus("verse"); done=set()
 if OUT.exists():
  for line in OUT.read_text(encoding="utf8").splitlines():
   r=json.loads(line); done.add((r["candidate"],r["seed"]))
 run(data,997,128,1,"dense",2,save=False);torch.cuda.synchronize()
 for seed,name,d,x,mode in JOBS:
  if (name,seed) in done: continue
  row=run(data,seed,d,x,mode,12,save=False);torch.cuda.synchronize()
  row.update({"candidate":name,"seed":seed,"device":torch.cuda.get_device_name(0),
              "pass":"warm_unprofiled_timing","phase2_source_sha256":"be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882"})
  with OUT.open("a",encoding="utf8") as f:f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
  print(json.dumps({"candidate":name,"seed":seed,"seconds":row["seconds"],"loss":row["loss"]}),flush=True)
if __name__=="__main__":main()
