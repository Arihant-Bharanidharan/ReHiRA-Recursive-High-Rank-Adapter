"""Track C square-block fragmentation and selective interaction study."""
from __future__ import annotations
import json, math
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'reformation'; OUT.mkdir(parents=True,exist_ok=True)

def stats(a):
    s=torch.linalg.svdvals(a); tol=float(s.max()*1e-6)
    rank=int((s>tol).sum()); stable=float(a.square().sum()/s.max().square().clamp_min(1e-30))
    p=(s/s.sum().clamp_min(1e-30)); eff=float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum()))
    return {'algebraic_rank':rank,'stable_rank':stable,'effective_rank':eff,'singular_values':s[:8].tolist()}

def block_grid(w,q):
    n,m=w.shape; re=[round(i*n/q) for i in range(q+1)]; ce=[round(i*m/q) for i in range(q+1)]
    return [(i,j,re[i],re[i+1],ce[j],ce[j+1]) for i in range(q) for j in range(q)]

def main():
    torch.manual_seed(909); n=128; batch=32; x=torch.randn(batch,n); w=torch.randn(n,n); y=x@w.T
    rows=[]
    for q in (1,2,4,8):
        grid=block_grid(w,q); full=torch.zeros_like(y); products=0
        for i,j,rl,rh,cl,ch in grid:
            full[:,rl:rh]+=x[:,cl:ch]@w[rl:rh,cl:ch].T; products+=1
        exact=float((full-y).norm()/y.norm()); assert exact<1e-6
        for keep in (q, max(1,q//2), 1):
            approx=torch.zeros_like(y); selected=0
            for i in range(q):
                candidates=[g for g in grid if g[0]==i]
                candidates=sorted(candidates,key=lambda g:float(w[g[2]:g[3],g[4]:g[5]].norm()),reverse=True)[:keep]
                for _,_,rl,rh,cl,ch in candidates:
                    approx[:,rl:rh]+=x[:,cl:ch]@w[rl:rh,cl:ch].T; selected+=1
            rel=float((approx-y).norm()/y.norm())
            grad=x.T@(approx-y)/batch
            rows.append({'q':q,'X':q*q,'keep_per_output_block':keep,'total_blocks':q*q,
                         'selected_blocks':selected,'full_grid_products':products,
                         'interaction_fraction':selected/products,'relative_output_error':rel,
                         'architecture_parent_shape':[n,n],'coverage_full_grid':True,
                         'ensemble':False,'single_parent_reconstruction':True,**stats(grad)})
    result={'study':'square_fragmentation','parent_parameters':n*n,'rows':rows,
            'definitions':{'N':'parent parameter count n^2','n':'matrix dimension','q':'subdivision per axis','X':'q^2 total blocks'},
            'conclusion':'Full q by q execution has X products and identical arithmetic to the parent matmul. Selecting fewer interactions reduces products but introduces output and update error. Square geometry alone does not establish superlinear acceleration.'}
    (OUT/'square_fragmentation.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps({'rows':len(rows),'max_exact_error':max(r['relative_output_error'] for r in rows if r['keep_per_output_block']==r['q']),'best_sparse_error':min(r['relative_output_error'] for r in rows if r['keep_per_output_block']<r['q'])},indent=2))

if __name__=='__main__': main()
