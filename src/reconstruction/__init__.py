"""Analytical encoders. The target is available during encoding ONLY."""
import torch

def factor(e,r):
    # Random range finder with one subspace iteration. Projection Q Q' E.
    def basis(x):
        return torch.linalg.qr(x,mode='reduced').Q
    a = torch.randn((*e.shape[:-2],e.shape[-1],r),device=e.device)
    q = basis(e@a)
    q = basis(e@(e.mT@q))
    return q,q.mT@e

def encode(w,x,mode,rank,cycles):
    # Row blocks. One symmetric scale per block. Only code and factors leave.
    blocks = w.reshape(x,-1,w.size(-1))
    scale = blocks.abs().amax((-1,-2),keepdim=True).clamp_min(1e-20)/127
    code = (blocks/scale).round().clamp(-127,127).to(torch.int8)
    z = code.float()*scale
    corrections = []
    errors = []
    for cycle in range(cycles):
        err = blocks-z
        if mode=='add':
            a,b = factor(err,rank)
            c = d = None
            z = z+a@b
        else:
            ratio = torch.where(z!=0,err/z,0.).clamp(-1,1)
            a,b = factor(ratio,rank)
            u = z*(a@b)
            # One scalar per block minimizes squared error on the chosen ray.
            step = ((err*u).sum((-1,-2),keepdim=True)/
                    u.square().sum((-1,-2),keepdim=True).clamp_min(1e-30)).clamp(0,1)
            a = a*step
            z = z+z*(a@b)
            c = d = None
            if mode=='hybrid':
                c,d = factor(blocks-z,rank)
                z = z+c@d
        corrections.append((a,b,c,d))
        errors.append((blocks-z).square().sum())
    return (code,scale,corrections,mode),errors

def decode(payload):
    code,scale,corrections,mode = payload
    z = code.float()*scale
    for a,b,c,d in corrections:
        z = z+a@b if mode=='add' else z+z*(a@b)
        if c is not None:
            z = z+c@d
    return z.flatten(0,1)

def counts(payload):
    code,scale,corrections,_ = payload
    n = scale.numel()+sum(a.numel() for step in corrections for a in step if a is not None)
    return code.numel()+n,code.numel()+4*n
