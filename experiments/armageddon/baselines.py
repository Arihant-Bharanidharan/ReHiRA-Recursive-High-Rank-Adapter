"""Controls with identical IO, initialization and integrated evaluation."""
from train import *
class Control(Worker):
    def __init__(self,base,d,mode,x):
        super().__init__(base,d,'attn')
        self.mode=mode
        self.x=x
        self.base=self.w.detach().clone()
        self.factors=[]
        self.sizes=shape(d)
        self.tile=2 if mode=='bhra' else 1
        self.indices=[i for i,s in enumerate(self.sizes) if len(s)==2 and s[0] not in (2,T,256)
                      and i!=len(self.sizes)-2]
        if d==256: raise ValueError('choose non-vocabulary width for projection filter')
        self.mask=torch.ones_like(base)
        self.regrown=torch.zeros((),device='cuda',dtype=torch.long)
        if mode in ('static','rigl','react','prune'):
            for i,v in enumerate(slices(self.mask,d)):
                if i in self.indices and self.sizes[i] in ((d,4*d),(4*d,d)):
                    a=list(slices(self.base,d))[i]
                    v.zero_()
                    v.flatten()[a.abs().flatten().topk(a.numel()//2,sorted=False).indices]=1.
            if mode!='prune':self.w.data.mul_(self.mask)
        if mode in ('relora','hira','bhra'):
            self.owned=[]
            for i,s in enumerate(self.sizes):
                if i in self.indices:
                    a,b=s;r=8//self.tile
                    left=nn.Parameter(torch.zeros(self.tile**2,a//self.tile,r,device='cuda'))
                    right=nn.Parameter(torch.randn(self.tile**2,r,b//self.tile,device='cuda')*
                                       (.01 if mode=='relora' else .1))
                    self.factors.append((left,right))
                    self.owned.extend([left,right])
                else:self.owned.append(nn.Parameter(list(slices(self.base,d))[i].clone()))
            self.op=torch.optim.AdamW(self.owned,lr=C['lr'],fused=True,capturable=True)
        if mode in ('freeze',):
            # Train only a complete block of rows of each projection.
            self.owned=[]
            for i,v in enumerate(slices(self.base,d)):
                if i in self.indices:
                    self.owned.append(nn.Parameter(v[:len(v)//x].clone()))
                else:self.owned.append(nn.Parameter(v.clone()))
            self.op=torch.optim.AdamW(self.owned,lr=C['lr'],fused=True,capturable=True)
    def materialize(self):
        if not hasattr(self,'owned'):return self.w
        it=iter(self.owned);out=[]
        for i,w in enumerate(slices(self.base,self.d)):
            if i not in self.indices:v=next(it)
            elif self.mode in ('freeze',):
                a=next(it)
                v=torch.cat([a,w[len(a):]])
            else:
                a,b=next(it),next(it)
                t=self.tile
                u=torch.bmm(a,b).view(t,t,w.size(0)//t,w.size(1)//t).transpose(1,2).reshape_as(w)
                v=w+u if self.mode=='relora' else w*(1+u)
            out.append(v.flatten())
        return torch.cat(out)
    def step(self):
        self.op.zero_grad(set_to_none=True)
        self.loss=loss(net(self.materialize(),self.b[:,:-1],self.d),self.b)
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_(getattr(self,'owned',[self.w]),1.)
        self.op.step()
        if self.mode in ('static','rigl'):
            with torch.no_grad():
                self.w.mul_(self.mask)
                for key in ['exp_avg','exp_avg_sq']:self.op.state[self.w][key].mul_(self.mask)
    def capture(self,b):
        self.b.copy_(b)
        saved=[p.detach().clone() for p in getattr(self,'owned',[self.w])]
        self.step()
        self.graph=torch.cuda.CUDAGraph()
        self.op.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):self.step()
        for p,v in zip(getattr(self,'owned',[self.w]),saved):
            p.data.copy_(v)
            for a in self.op.state[p].values():a.zero_()
    @torch.no_grad()
    def reconcile(self):
        if self.mode=='relora':
            self.base.copy_(self.materialize())
            for l,r in self.factors:
                l.zero_();r.normal_(std=.01)
                for p in (l,r):
                    for v in self.op.state[p].values():v.zero_()
        if self.mode in ('rigl','react','prune'):
            for i,(w,m,g) in enumerate(zip(slices(self.w,self.d),slices(self.mask,self.d),slices(self.w.grad,self.d))):
                if i not in self.indices or self.sizes[i] not in ((self.d,4*self.d),(4*self.d,self.d)):continue
                q=w.numel()//2
                if self.mode=='rigl':
                    k=q//10
                    keep=w.abs().masked_fill(m==0,-1).flatten().topk(q-k,sorted=False).indices
                    grow=g.abs().masked_fill(m==1,-1).flatten().topk(k,sorted=False).indices
                    new=torch.zeros_like(m)
                    new.flatten()[keep]=1
                    w.mul_(new)
                    new.flatten()[grow]=1
                else:
                    new=torch.zeros_like(m)
                    new.flatten()[w.abs().flatten().topk(q,sorted=False).indices]=1.
                self.regrown.add_(((m==0)&(new==1)).sum())
                m.copy_(new);w.mul_(m)
            for k in ['exp_avg','exp_avg_sq']:self.op.state[self.w][k].mul_(self.mask)

def baseline(data,s,mode):
    d=320;n=64;x=4
    if mode=='dense' or mode=='packed':
        return run(data,s,d,1,'attn',n,'local' if mode=='dense' else 'packed')
    start=old.begin(s)
    a=Control(init(1,d,'attn')[0],d,mode,x)
    train,val=inputs_fn(data,s,n)
    a.capture(train[0]);setup=clock()-start
    history=[];merge=ev=0.
    for i,b in enumerate(train):
        a.train(b)
        if (i+1)%16==0:
            tic=clock();a.reconcile();merge+=clock()-tic
        if (i+1)%32==0:
            tic=clock()
            with torch.no_grad():score=task(net(a.materialize(),val[:,:-1],d),val)
            end=clock();ev+=end-tic
            history.append(dict(step=i+1,elapsed=end-start,**score))
    masked=int((a.mask==0).sum())
    if masked:
        assert masked==8*d*d and not a.w[a.mask==0].count_nonzero()
    return dict(seed=s,mode=mode,params=count(d),history=history,setup=setup,seconds=end-start,
        trainable=sum(p.numel() for p in getattr(a,'owned',[a.w])),validation=ev,
        merge=merge,masked=masked,regrown=int(a.regrown),**score,**memory())

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        data=old.corpus()
        jobs=[(s,m) for s in C['seeds'] for m in ('dense','freeze','relora','hira','bhra','packed','static','react','prune','rigl')]
        random.Random(732).shuffle(jobs)
        run_jobs('controls',jobs,lambda *j:baseline(data,*j))
