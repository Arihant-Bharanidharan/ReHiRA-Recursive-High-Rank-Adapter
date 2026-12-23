"""Stage boundaries on the Phase II integrated predictor. Timed with CUDA events."""
from lab import *
from serial import Model
from collections import defaultdict
class Trace:
    def __init__(self):
        self.events=[]
    def mark(self,key):
        e=torch.cuda.Event(enable_timing=True)
        e.record()
        self.events.append((key,e,time.perf_counter()))
    def boundary(self,y,last,back):
        self.mark(last)
        if y.requires_grad:
            y.register_hook(lambda grad:self.mark(back))
        return y
    def values(self):
        out=defaultdict(float)
        for (_,e,_),(name,f,_) in zip(self.events,self.events[1:]):
            out[name]+=e.elapsed_time(f)
        return dict(out)

def instrument(m,ids,j,tr):
    d=m.d;n,t=ids.shape
    h=tr.boundary(m.io.emb(ids)+m.io.pos.weight[:t],'embedding','att_b')
    for k,(att,parts) in enumerate(zip(m.att,m.parts)):
        ln,qkv,proj,norm=att
        q,u,v=[a.view(n,t,4,d//4).transpose(1,2) for a in qkv(ln(h)).chunk(3,-1)]
        y=F.scaled_dot_product_attention(q,u,v,is_causal=True)
        h=tr.boundary(h+proj(y.transpose(1,2).reshape(n,t,d)),'attention','ffn_b')
        z=norm(h)
        if j is None and len(parts)>1:
            tr.mark('ffn')
            a,b,c=(torch.cat([u[k] for u in parts]) for k in range(3))
            tr.mark('integration')
        else:a,b,c=parts[j or 0]
        h=tr.boundary(h+(F.gelu(F.linear(z,a,b))@c)*1.+att.postbias,'ffn','head_b' if k==3 else 'att_b')
    return tr.boundary(m.io.head(m.io.norm(h)),'head','loss_b')

def profile(seed,x):
    start=old.begin(seed)
    d=C['profile_width']
    m=Model(d,x,'direct')
    op=old.optim(m.parameters())
    n=sum(p.numel() for p in m.parameters())
    io=sum(p.numel() for p in m.io.parameters())
    shared=io+sum(p.numel() for p in m.att.parameters())
    batch,val=old.batches(data,seed,12)
    setup=clock()-start
    with torch.no_grad():
        assert torch.equal(m(val[:,:-1]),instrument(m,val[:,:-1],None,Trace()))
    for _ in range(2):
        op.zero_grad(set_to_none=True)
        old.ce(m(batch[0,:,:-1],0),batch[0]).backward()
        op.step()
    traces=[]
    for i,b in enumerate(batch):
        j=i%x
        tic=clock()
        tr=Trace(); tr.mark('start')
        op.zero_grad(set_to_none=True)
        tr.mark('clear')
        if i%2:
            logits=instrument(m,b[:,:-1],j,tr)
        else:logits=m(b[:,:-1],j)
        loss=old.ce(logits,b)
        tr.mark('loss' if i%2 else 'forward')
        loss.backward()
        tr.mark('emb_b' if i%2 else 'backward')
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        tr.mark('clip')
        op.step()
        tr.mark('optimizer')
        submit=time.perf_counter()-tic
        wall=clock()-tic
        traces.append(dict(detail=bool(i%2),wall_ms=wall*1000,submit_ms=submit*1000,**tr.values()))
    with torch.no_grad():
        tr=Trace();tr.mark('start')
        lv=old.ce(instrument(m,val[:,:-1],None,tr),val)
        tr.mark('loss')
        clock()
        valparts=tr.values()
        t0=clock()
        for _ in range(4): old.ce(m(val[:,:-1]),val)
        validation=(clock()-t0)*250
    # Use the same shapes as a real data batch. Transfers are isolated probes.
    host=batch.cpu().pin_memory()
    out=torch.empty_like(batch)
    t0=clock()
    for _ in range(100):out.copy_(host,non_blocking=True)
    h2d=(clock()-t0)*10
    t0=clock()
    for _ in range(100):host.copy_(out,non_blocking=True)
    d2h=(clock()-t0)*10
    a=torch.zeros(1,device='cuda')
    t0=clock()
    for _ in range(500):a.add_(1)
    dispatch=(clock()-t0)*2000
    return dict(x=x,seed=seed,seconds=clock()-start,params=n,io=io,shared=shared,
        setup=setup,loss=lv.item(),traces=traces,validation_ms=validation,val_parts_ms=valparts,
        h2d_ms=h2d,d2h_ms=d2h,launch_proxy_us=dispatch,**memory())

if __name__=='__main__':
    data=old.corpus()
    profile(7,1)
    jobs=[(s,x) for s in C['seeds'] for x in C['X']]
    random.Random(234).shuffle(jobs)
    run_jobs('autopsy',jobs,profile)
