"""Disjoint full-rank predictors packed as independent flat states."""
from lab import *

def shape(d,arch='attn',thin=False):
    f=2*d if thin else 4*d
    a=[(256,d),(T,d)]
    for _ in range(2):
        if arch=='attn':
            a.extend([(2,d),(d,3*d),(3*d,),(d,d),(d,)])
        else:
            a.extend([(2,d),(T,T)])
        a.extend([(2,d),(d,f),(f,),(f,d),(d,)])
    return a+[(2,d),(d,256),(256,)]

def count(d,arch='attn',thin=False):
    return sum(math.prod(p) for p in shape(d,arch,thin))

def width(parent,x,arch):
    return min(range(8,parent+1,4),key=lambda d:abs(x*count(d,arch)-count(parent,arch)))

def init(x,d,arch,thin=False):
    w=torch.empty(x,count(d,arch,thin),device='cuda')
    idx=0
    for s in shape(d,arch,thin):
        p=w[:,idx:idx+math.prod(s)].view(x,*s)
        if len(s)==1:p.zero_()
        elif s[0]==2:
            p[:,0].fill_(1);p[:,1].zero_()
        elif idx<(256+T)*d:p.normal_(std=.2)
        else:p.uniform_(-s[0]**-.5,s[0]**-.5)
        idx+=math.prod(s)
    return w

def slices(w,d,arch='attn',thin=False):
    shapes=shape(d,arch,thin)
    for part,s in zip(w.split([math.prod(s) for s in shapes],-1),shapes):
        yield part.view(*w.shape[:-1],*s)

def net(w,ids,d,arch='attn',thin=False,latent=False):
    # The scalar and batched paths use the same parameterization.
    multi=w.ndim==2
    n,t=ids.shape
    pars=iter(slices(w,d,arch,thin))
    def norm(h):
        u=next(pars)
        if multi:
            return F.layer_norm(h,(d,))*u[:,0,None,None,:]+u[:,1,None,None,:]
        return F.layer_norm(h,(d,),u[0],u[1])
    def linear(h):
        a,b=next(pars),next(pars)
        if multi:
            return torch.bmm(h.flatten(1,2),a).view(len(w),n,t,-1)+b[:,None,None,:]
        return torch.addmm(b,h.flatten(0,1),a).view(n,t,-1)
    emb,pos=next(pars),next(pars)
    h=emb[:,ids]+pos[:,None,:t] if multi else F.embedding(ids,emb)+pos[:t]
    for _ in range(2):
        u=norm(h)
        if arch=='attn':
            qkv=linear(u)
            q,k,v=[a.reshape(-1,t,4,d//4).transpose(1,2) for a in qkv.chunk(3,-1)]
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            h=h+linear(y.transpose(1,2).reshape_as(h))
        else:
            a=next(pars).tril()
            h=h+((a[:,None] if multi else a)@u)
        h=h+linear(F.gelu(linear(norm(h))))
    h=norm(h)
    z=linear(h)
    return (z,h) if latent else z

def loss(z,b):
    return F.cross_entropy(z.reshape(-1,256),b[:,1:].reshape(-1))

def reduce_logits(z,fan):
    if fan==1 or fan==len(z):return z.mean(0)
    while len(z)>1:
        assert len(z)%fan==0
        z=z.unflatten(0,(-1,fan)).mean(1)
    return z[0]

def inputs(data,seed,n):
    train,val=data
    ix=torch.randint(len(train)-T,(n,B),generator=torch.Generator().manual_seed(seed+100))
    span=torch.arange(T+1,device='cuda')
    v=torch.linspace(0,len(val)-T-1,C['windows']).long()
    return train[ix.cuda()[:,:,None]+span],val[v.cuda()[:,None]+span]

class Worker:
    def __init__(self,base,d,arch,thin=False,lr=.001):
        self.w=nn.Parameter(base)
        self.d,self.arch,self.thin=d,arch,thin
        self.b=torch.empty(B,T+1,dtype=torch.long,device='cuda')
        self.op=torch.optim.AdamW([self.w],lr=lr,fused=True,capturable=True)
        self.graph=None
    def step(self):
        self.op.zero_grad(set_to_none=True)
        z=net(self.w,self.b[:,:-1],self.d,self.arch,self.thin)
        self.loss=loss(z,self.b)
        self.loss.backward()
        torch.nn.utils.clip_grad_norm_([self.w],1.)
        self.op.step()
    def prepare(self,b,graph=True):
        self.b.copy_(b)
        saved=self.w.detach().clone()
        # Warm up exactly once and restore both weights and optimizer.
        self.step()
        self.state=self.op.state[self.w]
        if graph:
            self.graph=torch.cuda.CUDAGraph()
            self.op.zero_grad(set_to_none=True)
            with torch.cuda.graph(self.graph,stream=torch.cuda.current_stream()):
                self.step()
        self.w.data.copy_(saved)
        for v in self.state.values():v.zero_()
    def train(self,b):
        self.b.copy_(b)
        if self.graph is None:self.step()
        else:self.graph.replay()
    @torch.no_grad()
    def swap(self,j,bank,moments,load):
        for src,dst in zip((bank[j],*(a[j] for a in moments)),(self.w,*(self.state[k] for k in ('exp_avg','exp_avg_sq','step')))):
            if load:dst.copy_(src)
            else:src.copy_(dst)

def smoke():
    torch.manual_seed(17)
    b=torch.randint(0,256,(B,T+1),device='cuda')
    for arch in ('attn','mixer'):
        w=init(4,64,arch)
        torch.testing.assert_close(net(w,b[:,:-1],64,arch),torch.stack([net(p,b[:,:-1],64,arch) for p in w]),atol=2e-5,rtol=1e-4)
        a=Worker(w[0].clone(),64,arch)
        c=Worker(w[0].clone(),64,arch)
        a.prepare(b,False);c.prepare(b,True)
        for i in range(4):
            u=b.roll(i,0)
            a.train(u);c.train(u)
        torch.testing.assert_close(a.w,c.w,atol=1e-5,rtol=1e-4)
        print(arch,'OK',a.loss.item(),c.loss.item(),flush=True)

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):smoke()
