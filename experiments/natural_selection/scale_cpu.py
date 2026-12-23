"""Unprofiled CPU scaling confirmation for dense and two update schedules."""
import json,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
R=Path(__file__).resolve().parents[2]/'results/colosseum'; R.mkdir(exist_ok=True)
class M(nn.Module):
 def __init__(self,a,b,c): super().__init__(); self.l1=nn.Linear(a,b); self.l2=nn.Linear(b,c)
 def forward(self,x): return self.l2(torch.tanh(self.l1(x)))
def run(dim,seed,mode):
 a,b,c=dim; torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed+1); x=torch.randn(64,a,generator=gen); teacher=torch.randn(a,c,generator=torch.Generator().manual_seed(3)); y=x@teacher; v=torch.randn(64,a,generator=torch.Generator().manual_seed(seed+2)); vy=v@teacher; m=M(*dim); opt=torch.optim.SGD(m.parameters(),lr=.03); start=time.perf_counter()
 for step in range(8):
  xx=x[(step*8)%56:(step*8)%56+8]; yy=y[(step*8)%56:(step*8)%56+8]; opt.zero_grad(set_to_none=True); loss=F.mse_loss(m(xx),yy); loss.backward()
  if mode=='adaptive_frequency' and step%2: 
   for p in m.parameters(): p.grad.mul_(.1)
  opt.step()
 seconds=time.perf_counter()-start; return {'dims':dim,'seed':seed,'mode':mode,'seconds':seconds,'loss':float(F.mse_loss(m(v),vy)),'tokens':64,'parameters':sum(p.numel() for p in m.parameters()),'profiled':False}
def main():
 rows=[run(d,s,m) for d in ((128,256,128),(512,1024,512),(1024,2048,1024)) for s in (17,37) for m in ('dense','adaptive_frequency')]
 (R/'scale_cpu.json').write_text(json.dumps(rows,indent=2),encoding='utf8'); print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
