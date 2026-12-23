"""Independent GPU diagnostics. One local update direction on a trained snapshot."""
from serial import *
from torch.nn.attention import SDPBackend,sdpa_kernel
from safetensors.torch import load_file
from screen import attach

def cosine(a,b):
    return F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()

def diagnostic(data,s,x):
    start=begin(s)
    model=Model(144,x,'direct' if x>1 else 'dense')
    train,val=batches(data,s,17)
    opt=optim(model.parameters())
    for i,b in enumerate(train[:16]):
        opt.zero_grad(set_to_none=True)
        ce(model(b[:,:-1],i%x),b).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    b=train[16]
    # First layer FFN input matrix of shard zero. Compare to another shard,
    # or next layer of the same network for the single-group reference.
    p=model.parts[0][0][0]
    q=model.parts[0][1][0] if x>1 else model.parts[1][0][0]
    shared=model.att[0][1].weight
    l=ce(model(b[:,:-1],0),b)
    gl,sl=torch.autograd.grad(l,(p,shared))
    if x>1:
        peer=ce(model(b[:,:-1],1),b)
        other=torch.autograd.grad(peer,shared)[0]
    else: other=sl
    z=ce(model(b[:,:-1]),b)
    gf,sf=torch.autograd.grad(z,(p,shared),create_graph=True)
    direction=gl/gl.norm()
    self_h,cross=torch.autograd.grad((gf*direction).sum(),(p,q))
    with torch.no_grad():
        p.add_(-.01*direction)
        actual=ce(model(b[:,:-1]),b)-z
        p.add_(.01*direction)
    return dict(seed=s,x=x,cos=cosine(gl,gf),shared_cos=cosine(sl,sf),
        peer_cos=cosine(sl,other),relative=((gl-gf).norm()/gf.norm()).item(),
        h_self=self_h.norm().item(),h_cross=cross.norm().item(),
        ratio=(cross.norm()/self_h.norm()).item(),actual_change=actual.item(),
        predicted=-.01*(gf*direction).sum().item(),seconds=clock()-start)

def update(data,s,mode):
    from baselines import create
    begin(s)
    gs,_=create(144,T,2,'direct',D)
    gs[1].io=gs[0].io
    attach(gs,mode)
    layer=gs[0].body[0].ff[1]
    base=layer.weight.detach().clone()
    opt=optim(gs.parameters())
    b=batches(data,s,1)[0][0]
    ce(gs[0](b[:,:-1]),b).backward()
    torch.nn.utils.clip_grad_norm_(gs.parameters(),1.)
    opt.step()
    with torch.no_grad():
        actual=layer.weight if mode=='direct' else layer.weight*(1+layer.left@layer.right)
        delta=actual-base
        sv=torch.linalg.svdvals(delta.cpu().double())
        pr=sv/sv.sum()
        return dict(seed=s,mode=mode,relative=(delta.norm()/base.norm()).item(),
                    effective=torch.exp(-torch.special.xlogy(pr,pr).sum()).item())

if __name__=='__main__':
    code=corpus()
    verse=corpus('verse')
    result=[]
    with sdpa_kernel(SDPBackend.MATH):
        for s in C['explore']:
            for x in C['X']: result.append(diagnostic(code,s,x))
    (R/'diagnostics.json').write_text(json.dumps(result,indent=2))
    (R/'first_steps.json').write_text(json.dumps([update(verse,s,m) for s in C['explore']
                      for m in ('direct','pure')],indent=2))
