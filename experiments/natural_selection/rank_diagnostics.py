"""FP64 finite effective-rank diagnostics and validation fixtures."""
import json,math
from pathlib import Path
import torch
def rank_stats(x,tol=1e-12):
 a=x.detach().to(dtype=torch.float64,device='cpu'); s=torch.linalg.svdvals(a)
 if not torch.isfinite(s).all(): raise ValueError('non-finite singular values')
 if s.numel()==0 or float(s.max())==0: return {'algebraic_rank':0,'numerical_rank':0,'effective_rank':0.0,'stable_rank':0.0,'singular_values':[]}
 p=s/s.sum(); ent=-(p[p>0]*p[p>0].log()).sum(); out={'algebraic_rank':int((s>0).sum()),'numerical_rank':int((s>s.max()*tol).sum()),'effective_rank':float(torch.exp(ent)),'stable_rank':float((s.square().sum()/s.max().square()).item()),'singular_values':s.tolist()}
 if not all(math.isfinite(float(v)) for v in (out['effective_rank'],out['stable_rank'])): raise ValueError('non-finite rank statistic')
 return out
def main():
 eye=torch.eye(8,dtype=torch.float64); zero=torch.zeros(8,8,dtype=torch.float64); diag=torch.diag(torch.tensor([8.,4.,2.,1.,0,0,0,0],dtype=torch.float64)); one=torch.outer(torch.arange(1,9,dtype=torch.float64),torch.arange(1,9,dtype=torch.float64)); torch.manual_seed(8); full=torch.randn(8,8,dtype=torch.float64)
 tests={'identity':(eye,8,8.0),'zero':(zero,0,0.0),'diagonal':(diag,4,None),'rank_one':(one,1,1.0),'random_full_rank':(full,8,None)}; rows={}
 for name,(x,rank,er) in tests.items():
  r=rank_stats(x); assert r['numerical_rank']==rank
  if er is not None: assert abs(r['effective_rank']-er)<1e-8
  rows[name]=r
 out=Path(__file__).resolve().parents[2]/'results'/'colosseum'/'rank_validation.json'; out.write_text(json.dumps(rows,indent=2),encoding='utf8'); print('rank fixtures passed')
if __name__=='__main__':main()
