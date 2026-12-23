"""Operation RESURRECTION II on the original GPT-2 state.

R0 exact split/join is a structural control. R1-R5 operate on one full-rank
projection in the original parent and retain the ordinary GPT-2 inference
function. No fragment has a prediction head or inference route.
"""
from __future__ import annotations
import json, math, os, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HERE/'src'))
from rehira.gpt import load, forward
from constitution import build_manifest, split_state, join_state, validate_manifest, digest_state

OUT=HERE/'results'/'reformation'; OUT.mkdir(parents=True,exist_ok=True)
DATA=Path(os.environ.get('REHIRA_DATA', str(HERE.parent.parent/'work')))


def metric(base, cand, ids):
    with torch.no_grad():
        z0,h0=forward(base,ids[:,:-1]); z1,h1=forward(cand,ids[:,:-1])
        a,b=z0.float(),z1.float()
        return {"max_logit":float((a-b).abs().max()),
                "logit_kl":float(F.kl_div(b.log_softmax(-1),a.log_softmax(-1),log_target=True,reduction='batchmean')),
                "hidden_cosine":float(F.cosine_similarity(h0.float(),h1.float(),dim=-1).mean()),
                "top1_agreement":float((a.argmax(-1)==b.argmax(-1)).float().mean()),
                "loss":float(F.cross_entropy(a.flatten(0,1),ids[:,1:].reshape(-1))),
                "candidate_loss":float(F.cross_entropy(b.flatten(0,1),ids[:,1:].reshape(-1)))}


def independent_step(base, ids_list, key, x=2, lr=1e-5, steps=1):
    p=base[key].detach().clone(); flat=p.reshape(-1); n=flat.numel(); edges=torch.linspace(0,n,x+1).long()
    masks=[]
    for i in range(x):
        m=torch.zeros(n,dtype=torch.bool); m[edges[i]:edges[i+1]]=True; masks.append(m.view_as(p))
    norms=[]; align=[]
    for step in range(steps):
        updates=[]
        for i, ids in enumerate(ids_list):
            q=p.detach().clone().requires_grad_(True)
            w=dict(base); w[key]=q
            z,_=forward(w,ids[:,:-1]); loss=F.cross_entropy(z.flatten(0,1),ids[:,1:].reshape(-1))
            g=torch.autograd.grad(loss,q)[0].detach()
            updates.append(g*masks[i]); norms.append(float((g*masks[i]).norm()))
            if i and updates[-1].norm() and updates[-2].norm():
                align.append(float(F.cosine_similarity(updates[-1].flatten()[None],updates[-2].flatten()[None]).item()))
        p=p-lr*sum(updates)
    out=dict(base); out[key]=p
    return out,{"update_norm":float((p-base[key]).norm()),"gradient_alignment":align,
                "fragments":x,"steps":steps,"learning_rate":lr}


def main():
    torch.set_num_threads(2); torch.manual_seed(19)
    cpu,tok=load(); base={k:v.float().cpu() for k,v in cpu.items()}; del cpu
    text=(DATA/'input.txt').read_text(encoding='utf8')
    ids0=torch.tensor(tok.encode(text[:512]).ids[:129],dtype=torch.long)[None,:]
    ids1=torch.tensor(tok.encode(text[1000:1600]).ids[:129],dtype=torch.long)[None,:]
    ids=ids0
    rows=[]
    t0=time.perf_counter();
    for x in (1,2,4,8):
        manifest=build_manifest(base,x); fragments=split_state(base,manifest); recon=join_state(fragments,manifest,base)
        checks=validate_manifest(base,manifest); elapsed=time.perf_counter()-t0
        rows.append({"gate":"R0","x":x,"tensor_error":float(max((recon[k]-base[k]).abs().max() for k in base)),
                     "state_digest_equal":digest_state(recon)==digest_state(base),"integration_s":elapsed,
                     "parameter_count":manifest["parameter_count"],"overlap_overhead":manifest["overlap_overhead"],**checks})
        if x==2:
            manifest2=manifest; fragments2=fragments
    (OUT/'decomposition_manifest.json').write_text(json.dumps(manifest2,indent=2),encoding='utf8')
    candidate={k:v.clone() for k,v in base.items()}
    key='h.0.mlp.c_fc.weight'; torch.manual_seed(7)
    m=manifest2
    # R1: perturb only the first ownership region, then reconstruct the parent.
    entry=next(e for e in m['fragments'][0] if e['tensor']==key)
    candidate[key].reshape(-1)[entry['start']:entry['stop']].add_(torch.randn(entry['stop']-entry['start'])*1e-5)
    rows.append({"gate":"R1","x":2,"tensor":key,"ownership":"fragment_0","perturbation":1e-5,**metric(base,candidate,ids)})
    # R2/R3: same parent model and same selected tensor, local batch ownership.
    dense_ids=torch.cat([ids0,ids1],0)
    p=base[key].detach().clone().requires_grad_(True); w=dict(base); w[key]=p
    z,_=forward(w,dense_ids[:,:-1]); l=F.cross_entropy(z.flatten(0,1),dense_ids[:,1:].reshape(-1)); g=torch.autograd.grad(l,p)[0]
    dense=dict(base); dense[key]=p.detach()-1e-5*g
    rows.append({"gate":"R3","reference":"matched dense single-step","tensor":key,"update_norm":float((dense[key]-base[key]).norm()),**metric(base,dense,ids)})
    local,info=independent_step(base,[ids0,ids1],key,2,1e-5,1)
    rows.append({"gate":"R2","reference":"independent fragment single-step","tensor":key,**info,**metric(base,local,ids)})
    # R4: accumulate two local steps and R5: a second recursive reconciliation pass.
    multi,info4=independent_step(base,[ids0,ids1],key,2,1e-5,2)
    rows.append({"gate":"R4","reference":"independent fragment multi-step","tensor":key,**info4,**metric(base,multi,ids)})
    recursive,info5=independent_step(multi,[ids0,ids1],key,2,5e-6,1)
    rows.append({"gate":"R5","reference":"recursive high-rank reconciliation placeholder","tensor":key,"reconciliation":"additive residual over parent ownership masks",**info5,**metric(base,recursive,ids)})
    # R6-R8: standard function evaluation and export checks.
    rows.append({"gate":"R6","reference":"functional evaluation after reconstruction",**metric(base,recursive,ids)})
    rows.append({"gate":"R7","reference":"original GPT-2 state-dict export","keys_equal":set(base)==set(recursive),
                 "shapes_equal":all(base[k].shape==recursive[k].shape for k in base),
                 "parameter_count":sum(v.numel() for v in recursive.values())})
    with torch.no_grad(): z,_=forward(recursive,ids[:,:-1])
    rows.append({"gate":"R8","reference":"standard implementation load/inference","logit_shape":list(z.shape),"single_model":True})
    (OUT/'resurrection_II.json').write_text(json.dumps(rows,indent=2),encoding='utf8')
    print(json.dumps({"rows":len(rows),"r0_exact":all(r.get('state_digest_equal',True) for r in rows if r['gate']=='R0'),
                      "r8_shape":rows[-1]['logit_shape'],"r2_candidate_loss":next(r['candidate_loss'] for r in rows if r['gate']=='R2')},indent=2))


if __name__=='__main__': main()
