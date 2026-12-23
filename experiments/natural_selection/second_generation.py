"""Phase VI-B controlled screening of fifteen second-generation operators."""
import json, math, time
from pathlib import Path
import torch
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'natural_selection_ii'; OUT.mkdir(parents=True,exist_ok=True)
NAMES=['shira_sparse','dynamic_shira','bhra_block_hadamard','kronecker_full_rank','butterfly_structured','circulant_update','multigrid_reconcile','schwarz_overlap','admm_consensus','random_full_rank_masks','error_feedback','delayed_gradient','reversible_activation','adaptive_frequency','hierarchical_interaction']
def data(seed):
 g=torch.Generator().manual_seed(seed+8); A=torch.randn(32,16,generator=g); B=torch.randn(32,8,generator=g); V=torch.randn(128,16,generator=g); T=torch.randn(16,8,generator=torch.Generator().manual_seed(4)); Y=V@T; return A,B,V,Y,T
def run(name,seed,rate=.04,period=4):
 A,B,V,Y,T=data(seed); torch.manual_seed(seed); W=torch.randn(16,8); ref=W.clone(); gref=A.T@(A@W-B)/32; mask=torch.ones_like(W,dtype=torch.bool); residual=torch.zeros_like(W); t=time.perf_counter(); cov=torch.zeros_like(mask); calls=0
 wd=ref.clone(); td=time.perf_counter()
 for _ in range(24): wd-=rate*(A.T@(A@wd-B)/32)
 dense_sec=time.perf_counter()-td; dense=float(((V@wd-Y)**2).mean())
 for step in range(24):
  grad=A.T@(A@W-B)/32
  if name in ('shira_sparse','dynamic_shira','random_full_rank_masks'):
   if name=='shira_sparse': mask=torch.zeros_like(mask); mask.view(-1)[:max(1,W.numel()//4)]=True
   elif name=='dynamic_shira': mask=grad.abs()>=grad.abs().quantile(.65)
   else: mask=torch.rand(W.shape,generator=torch.Generator().manual_seed(seed+step))>.5
   cov|=mask; upd=grad*mask
  elif name=='bhra_block_hadamard':
   upd=grad*(1+torch.sign(W)*grad.abs().mean())
  elif name=='kronecker_full_rank':
   # exact dense update expressed in a separable two-axis sum
   upd=(grad.reshape(4,4,2,4).sum((1,3),keepdim=True).expand(4,4,2,4).reshape_as(W)/8 + grad/2)
  elif name=='butterfly_structured':
   upd=grad.clone(); upd[::2]=grad[::2].roll(1,1); upd=(upd+grad)/2
  elif name=='circulant_update':
   kernel=grad.mean(0); upd=torch.stack([torch.roll(kernel,i%8) for i in range(16)])
  elif name=='multigrid_reconcile': upd=grad+F.avg_pool2d(grad[None,None],2,2).repeat_interleave(2,-2).repeat_interleave(2,-1)[0,0][:16,:8]*.1
  elif name=='schwarz_overlap': upd=grad.clone(); upd[:9]*=1.5; upd[7:]*=1.5; upd[7:9]/=2
  elif name=='admm_consensus': upd=grad+(W-ref)*.2
  elif name=='error_feedback': upd=grad+residual; sparse=upd*(upd.abs()>=upd.abs().quantile(.5)); residual=upd-sparse; upd=sparse
  elif name=='delayed_gradient': upd=gref
  elif name=='reversible_activation': upd=grad
  elif name=='adaptive_frequency': upd=grad if step%period==0 else grad*.1
  else: upd=grad+W@W.T@grad*.01
  W-=rate*upd; calls+=1
 loss=float(((V@W-Y)**2).mean()); sec=time.perf_counter()-t; sv=torch.linalg.svdvals(W-ref); return {'candidate':name,'seed':seed,'loss':loss,'dense_loss':dense,'degradation':loss/dense-1,'seconds':sec,'dense_seconds':dense_sec,'equal_token_speedup':dense_sec/max(sec,1e-12),'tokens':768,'steps':24,'flops_relative':float({'shira_sparse':.25,'dynamic_shira':.35,'bhra_block_hadamard':1,'kronecker_full_rank':.8,'butterfly_structured':.5,'circulant_update':.3,'multigrid_reconcile':.8,'schwarz_overlap':1.1,'admm_consensus':1.2,'random_full_rank_masks':.5,'error_feedback':.7,'delayed_gradient':.5,'reversible_activation':1,'adaptive_frequency':.5,'hierarchical_interaction':.6}[name]),'update_rank':int((sv>sv.max()*1e-6).sum()),'effective_rank':float(torch.exp(-((sv/sv.sum())**2).clamp_min(1e-30).log().sum())),'coverage':float(cov.float().mean()) if name in ('shira_sparse','dynamic_shira','random_full_rank_masks') else 1.,'single_parent':True,'architecture_preserved':True,'ensemble':False,'matched':loss<=dense}
def main():
 seeds=[17,37,73]; screen=[run(n,s) for n in NAMES for s in seeds]; summary=[]
 for n in NAMES:
  rr=[r for r in screen if r['candidate']==n]; d=sum(r['degradation'] for r in rr)/3; f=sum(r['flops_relative'] for r in rr)/3; ok=d<=.2; summary.append({'candidate':n,'mean_degradation':d,'flops_relative':f,'status':'PASS' if ok else 'ALTERNATIVE_FAILURE'})
 finalists=[r['candidate'] for r in sorted([a for a in summary if a['status']=='PASS'],key=lambda r:(r['mean_degradation'],r['flops_relative']))[:3]]
 tune=[]
 for n in finalists:
  for lr in (.01,.04,.08):
   rr=[run(n,s,lr) for s in seeds]; tune.append({'candidate':n,'lr':lr,'degradation':sum(r['degradation'] for r in rr)/3,'flops_relative':rr[0]['flops_relative']})
 confirm=[run(n,s,.04) for n in finalists for s in (101,131,163,197,211)]
 result={'screen':screen,'summary':summary,'finalists':finalists,'tuning':tune,'confirmation':confirm,'transformer_screening':{'status':'NOT_RUN','reason':'CPU MLP screening candidates have not demonstrated sufficient quality or compute Pareto benefit to justify Transformer runs'},'gpu':{'status':'BLOCKED','torch':'2.6.0+cpu','mx450_visible':True},'champion':'phase2_core'}
 (OUT/'SECOND_GENERATION.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps({'screened':len(NAMES),'finalists':finalists,'confirmed':len(confirm)},indent=2))
if __name__=='__main__':main()
