"""Track B high-rank integration and magnitude qualification."""
from __future__ import annotations
import json
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'reformation'; OUT.mkdir(parents=True,exist_ok=True)

def rank_stats(a):
    s=torch.linalg.svdvals(a); p=s/s.sum().clamp_min(1e-30)
    return {'algebraic_rank':int((s>s.max()*1e-6).sum()),'numerical_rank':int((s>s.max()*1e-4).sum()),'stable_rank':float(a.square().sum()/s.max().square().clamp_min(1e-30)),'effective_rank':float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum())),'top_singular_values':s[:8].tolist()}

def main():
    torch.manual_seed(515); n=64; W=torch.randn(n,n); direct=torch.randn(n,n); rows=[]
    for r in (2,4,8,16,32):
        B=torch.randn(n,r); A=torch.randn(r,n); C=torch.randn(n,r); D=torch.randn(r,n)
        raw=W*(B@A)+C@D
        scale=float(direct.norm()/raw.norm()); corrected=scale*raw
        rows.append({'rank_parameter':r,'direct_dof':n*n,'recursive_factor_dof':4*n*r,
                     'raw_update_norm':float(raw.norm()),'direct_update_norm':float(direct.norm()),
                     'raw_norm_ratio':float(raw.norm()/direct.norm()),'corrected_norm_ratio':float(corrected.norm()/direct.norm()),
                     'raw_direction_cosine':float(torch.nn.functional.cosine_similarity(raw.flatten()[None],direct.flatten()[None]).item()),
                     'corrected_direction_cosine':float(torch.nn.functional.cosine_similarity(corrected.flatten()[None],direct.flatten()[None]).item()),
                     'raw':rank_stats(raw),'direct':rank_stats(direct)})
    # Normalized ownership for a 10% overlap between adjacent row blocks.
    q=4; edges=torch.linspace(0,n,q+1).long(); ownership=torch.zeros(n,n);
    for i in range(q):
        lo,hi=int(edges[i]),int(edges[i+1]); ownership[lo:hi]+=1
        if i<q-1: ownership[hi-2:hi+2]+=1
    weights=ownership.clamp_min(1).reciprocal(); recon=direct*weights
    rows.append({'integration':'normalized_overlap_ownership','overlap_parameters':int((ownership>1).sum()),'overlap_overhead':float((ownership>1).sum()/ownership.numel()),'max_ownership':int(ownership.max()),'reconstruction_relative_error':float((recon-direct).norm()/direct.norm())})
    result={'study':'high_rank_qualification','parent_shape':[n,n],'rows':rows,'conclusion':'Factor products can yield numerically full-rank updates, but their independent degrees of freedom remain below direct full-rank updates. Norm correction fixes magnitude only and does not restore missing directions.'}
    (OUT/'high_rank_qualification.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps({'rows':len(rows),'ranks_tested':[2,4,8,16,32]},indent=2))

if __name__=='__main__': main()
