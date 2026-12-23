"""Depth groups, complete heads, MLP channels and storage shards."""
import torch

def balanced(n,x):
    if not 1 <= x <= n:
        raise ValueError('Empty shard')
    q,r = divmod(n,x)
    return [q+(i<r) for i in range(x)]

def layout(mode,x):
    if mode=='depth': return x,1
    if mode=='width': return 1,x
    if mode=='tensor': return 1,x
    if mode=='hybrid':
        d = 2**((x.bit_length()-1)//2)
        return d,x//d
    raise ValueError(mode)

def split(w,mode,x):
    d,b = layout(mode,x)
    depth = [i for i,n in enumerate(balanced(12,d)) for _ in range(n)]
    if mode!='tensor' and b>12:
        raise ValueError('Fewer heads than width groups')
    groups = [{} for _ in range(x)]
    shared = {}
    for k,a in w.items():
        if mode=='tensor':
            parts = a.split(balanced(a.size(0),b))
            offset = 0
        elif not k.startswith('h.'):
            shared[k] = a.clone()
            continue
        else:
            offset = depth[int(k.split('.')[1])]*b
            if 'c_attn' in k:
                # Split Q, K and V together on complete head boundaries.
                parts = a.unflatten(-1,(3,768)).split([64*n for n in balanced(12,b)],-1)
            elif 'attn.c_proj.weight' in k:
                parts = a.split([64*n for n in balanced(12,b)],0)
            elif 'c_fc' in k:
                parts = a.split(balanced(3072,b),-1)
            elif 'mlp.c_proj.weight' in k:
                parts = a.split(balanced(3072,b),0)
            else:
                # Norms and post-reduction biases owned once per depth group.
                parts = [a]
        for i,p in enumerate(parts):
            groups[offset+i][k] = p.clone()
    return groups,shared

def join(groups,shared,mode):
    w = dict(shared)
    for k in sorted(set().union(*groups)):
        parts = [g[k] for g in groups if k in g]
        axis = -1 if mode!='tensor' and ('c_fc' in k or 'c_attn' in k) else 0
        a = torch.cat(parts,axis)
        w[k] = a.flatten(-2) if mode!='tensor' and 'c_attn' in k else a
    return w
