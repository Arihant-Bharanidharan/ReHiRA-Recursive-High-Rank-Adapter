"""Equal leaf exposure and exact depth ablations. No GPU tasks overlap across trials."""
from transfer import *

def exposure(data,s,x):
    # Every leaf receives the exact same minibatches, in the same order.
    # Integrated validation is paid once, after all leaves finish.
    parent=224
    start=old.begin(s)
    d=width(parent,x,'attn')
    train,v=inputs_fn(data,s,16)
    bank=init(x,d,'attn')
    a=Worker(bank[0].clone(),d,'attn')
    a.prepare(train[0]);ready=clock()
    for j in range(x):
        with torch.no_grad():
            a.w.copy_(bank[j])
            for val in a.state.values():val.zero_()
        for b in train:a.train(b)
        with torch.no_grad():
            bank[j].copy_(a.w)
    stop=clock()
    with torch.no_grad():
        z=net(bank,v[:,:-1],d)
        score=task(z.mean(0),v)
        end=clock()
    return dict(seed=s,x=x,parent=parent,d=d,params=bank.numel(),arch='attn',n=16*x,
        mode='exposure',seconds=end-start,setup=ready-start,validation=end-stop,merge=0.,
        tokens=B*T*16*x,unique_draws=16*B*T,
        flops=mm(d,'attn')*T*(3*B*(16*x+1)+x*len(v)),**score,**memory())

def hierarchy(data,s,x):
    start=old.begin(s)
    d=width(224,x,'attn')
    inputs,val=inputs_fn(data,s,8)
    bank=init(x,d,'attn')
    with torch.no_grad():
        z=net(bank,val[:,:-1],d)
        ref=z.double().mean(0)
        measures=[]
        for fan in sorted(set([2,x]+([4] if x in (4,16,64) else []))):
            y=reduce_logits(z,fan)
            errors=[]
            u=z
            while len(u)>1:
                u=u.unflatten(0,(-1,fan)).mean(1)
                target=z.double().view(len(u),-1,*z.shape[1:]).mean(1)
                errors.append(float((u-target).abs().max()))
            t=clock()
            for _ in range(20):y=reduce_logits(z,fan)
            ms=(clock()-t)*50
            measures.append(dict(fan=fan,depth=len(errors),latency_ms=ms,
                level_errors=errors,agreement=(y.argmax(-1)==ref.argmax(-1)).float().mean().item()))
        return dict(seed=s,x=x,seconds=clock()-start,measurements=measures,loss=loss(y,val).item())

def main():
    data=old.corpus()
    run(data,7,64,1,'attn',8)
    jobs=[(s,x) for s in C['seeds'] for x in C['X']]
    random.Random(445).shuffle(jobs)
    run_jobs('exposure',jobs,lambda *j:exposure(data,*j))
    run_jobs('tree_errors',[j for j in jobs if j[1]>1],lambda *j:hierarchy(data,*j))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
