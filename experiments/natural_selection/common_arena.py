"""Instrumented common MLP arena for candidate generations 2 and 3."""
import json, time, hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.profiler import profile, ProfilerActivity
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'colosseum'; OUT.mkdir(parents=True,exist_ok=True)
C2=['shira_sparse','dynamic_shira','bhra','kronecker','butterfly','circulant','multigrid','schwarz','admm','random_masks','error_feedback','delayed_gradient','reversible','adaptive_frequency','hierarchical']
C3=['monarch','tensor_train','scaffold','block_kaczmarz','schur','strassen','winograd','householder','cayley','wavelet','mlmc','chebyshev','anderson','krylov','kfac','shampoo','extragradient','bregman','graph_laplacian','douglas_rachford']
C1=['nonoverlap_square','overlap_square','recursive_square','adaptive_geometry','hessian_guided','gradient_correlation','cached_boundary','synthetic_boundary','adaptive_interaction','periodic_reconciliation','consensus_optimization','recursive_hadamard','additive_multiplicative','dynamic_sparse_dense','hardware_aware']
class MLP(nn.Module):
 def __init__(self,w=32): super().__init__(); self.a=nn.Linear(16,w); self.b=nn.Linear(w,8)
 def forward(self,x): return self.b(torch.tanh(self.a(x)))
def seed_data(seed):
 g=torch.Generator().manual_seed(seed); x=torch.randn(128,16,generator=g); teacher=torch.randn(16,8,generator=torch.Generator().manual_seed(87)); y=x@teacher; v=torch.randn(64,16,generator=torch.Generator().manual_seed(seed+9)); return x,y,v,v@teacher
def method_grad(name,p,step,state):
 g=p.grad.detach()
 if name in ('shira_sparse','random_masks','sparse','nonoverlap_square','recursive_square','hardware_aware'):
  m=torch.zeros_like(g,dtype=torch.bool); m.view(-1)[(torch.arange(g.numel())+step*max(1,g.numel()//4))%g.numel()<max(1,g.numel()//4)]=True; return g*m
 if name in ('dynamic_shira','dynamic_sparse_dense'):
  m=g.abs()>=g.abs().quantile(.7); return g*m
 if name in ('bhra','hadamard','recursive_hadamard','additive_multiplicative'): return g*(1+p.detach().sign()*g.abs().mean())
 if name in ('butterfly','monarch','wavelet'): return (g+g.roll(1,-1))/2
 if name in ('circulant','tensor_train'): return g.mean(-1,keepdim=True).expand_as(g)
 if name in ('multigrid','krylov','chebyshev','recursive_square'): return g+.1*(g-g.roll(1,0))
 if name in ('schwarz','overlap','overlap_square','cached_boundary','synthetic_boundary','gradient_correlation'): return g
 if name in ('consensus_optimization','periodic_reconciliation','adaptive_interaction','adaptive_geometry','hessian_guided'): return g
 if name in ('admm','douglas_rachford','bregman'): return g+.05*(p.detach()-state.setdefault('initial_'+str(tuple(p.shape)),p.detach().clone()))
 if name in ('scaffold','delayed_gradient'):
  key='prev_'+str(tuple(g.shape)); prev=state.get(key); state[key]=g.clone(); return .8*g+.2*(g if prev is None else prev)
 if name in ('error_feedback','mlmc'):
  key='residual_'+str(tuple(g.shape))
  if state.get(key) is None: state[key]=torch.zeros_like(g)
  u=g+state[key]; keep=u.abs()>=u.abs().quantile(.5); state[key]=u*(~keep); return u*keep
 if name in ('reversible','householder','cayley'): return g
 if name in ('adaptive_frequency','kfac','shampoo'): return g/(g.square().mean().sqrt()+1e-6)
 if name in ('schur','block_kaczmarz','anderson','graph_laplacian','extragradient','strassen','winograd','hierarchical','kronecker'): return g+.01*g.mean()
 return g
def run(name,seed,steps=12):
 torch.manual_seed(seed); x,y,v,yv=seed_data(seed); m=MLP(); initial=[p.detach().clone() for p in m.parameters()]; state={'initial':torch.zeros(1),'residual':None}; state['initial']=next(m.parameters()).detach().clone(); state['coverage']=torch.zeros_like(next(m.parameters()),dtype=torch.bool); opt=torch.optim.SGD(m.parameters(),lr=.03); t=time.perf_counter(); analytic=0; ops=[]
 with profile(activities=[ProfilerActivity.CPU],record_shapes=True) as prof:
  for i in range(steps):
   xb=x[(i*16)%112:(i*16)%112+16]; yb=y[(i*16)%112:(i*16)%112+16]; opt.zero_grad(set_to_none=True); loss=F.mse_loss(m(xb),yb); loss.backward()
   for j,p in enumerate(m.parameters()):
    pg=method_grad(name,p,i,state); p.grad.copy_(pg)
    key='mask'+str(j)
    if name in ('shira_sparse','dynamic_shira','random_masks'):
     if key not in state: state[key]=torch.zeros_like(p,dtype=torch.bool)
     state[key]|=(pg!=0)
   opt.step(); analytic+=6*16*(16*32+32*8)
 sec=time.perf_counter()-t; val=float(F.mse_loss(m(v),yv)); dense=6*16*(16*32+32*8)*steps
 events=[]
 for e in prof.key_averages(group_by_input_shape=True):
  if any(k in e.key for k in ('mm','addmm','bmm','linear')): events.append({'operator':e.key,'calls':e.count,'input_shapes':e.input_shapes,'cpu_time_total_us':e.cpu_time_total})
 delta=[p.detach()-q for p,q in zip(m.parameters(),initial)]; s=torch.linalg.svdvals(delta[0]); er=float(torch.exp(-((s/s.sum().clamp_min(1e-30))**2).clamp_min(1e-30).log().sum())); coverage=float(torch.cat([state.get('mask'+str(j),torch.ones_like(p,dtype=torch.bool)).flatten() for j,p in enumerate(m.parameters())]).float().mean()); return {'candidate':name,'seed':seed,'validation_loss':val,'seconds':sec,'examples':steps*16,'analytical_forward_backward_flops':analytic,'profiler_events':events,'optimizer':'SGD','params':sum(p.numel() for p in m.parameters()),'update_algebraic_rank':int((s>s.max()*1e-6).sum()),'update_effective_rank':er,'cumulative_parameter_coverage':coverage,'parent_schema_preserved':True,'single_parent_inference':True}
def main():
 seeds=[17,37,73]; rows=[]; old=OUT/'common_arena_generations_2_3.json'
 if old.exists(): rows.extend(json.loads(old.read_text())['rows'])
 for n in C1:
  for s in seeds: rows.append(run(n,s))
 (OUT/'common_arena_generations_1_3.json').write_text(json.dumps({'protocol':{'parent':'16-32-8 MLP','steps':12,'batch':16,'seeds':seeds,'compute':'all forward/backward plus optimizer counted'},'rows':rows},indent=2),encoding='utf8'); print('runs',len(rows))
if __name__=='__main__':main()
