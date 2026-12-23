"""Four serial pre-norm causal Transformer blocks, fragmenting the FFN channels."""
from common import *
from baselines import Local
from fragmentation import balanced

def regions(d,x,mode):
    n=4*d
    if mode=='uneven':
        assert x==2
        return [(0,n//4),(n//4,n)]
    sizes=balanced(n,x)
    return [(sum(sizes[:i]),sum(sizes[:i+1])) for i in range(x)]

class Model(nn.Module):
    def __init__(self,d,x,mode):
        super().__init__()
        self.d,self.x,self.mode=d,x,mode
        m=Local(d,T).to(D)
        self.io=m.io
        self.att=nn.ModuleList()
        self.parts=nn.ModuleList()
        self.regions=regions(d,x,mode)
        for layer in m.body:
            norm,fc,_,out=layer.ff
            self.att.append(nn.ModuleList([layer.norm,layer.qkv,layer.out,norm]))
            self.att[-1].register_parameter('postbias',out.bias)
            # Contiguous rows of both projections correspond to the same hidden neuron.
            v=out.weight.detach().T.contiguous()
            blocks=nn.ModuleList()
            for lo,hi in self.regions:
                if mode=='compact': hi=lo+(hi-lo)//2
                blocks.append(nn.ParameterList([fc.weight[lo:hi].detach().clone(),
                    fc.bias[lo:hi].detach().clone(),v[lo:hi].clone()]))
            self.parts.append(blocks)
        self.sparse=mode in ['static','rigl','react','magnitude']
        if self.sparse:
            for layer in self.parts:
                for p in layer:
                    for k in (0,2):
                        v=p[k]
                        mask=self.keep(v.detach(),v.numel()//2)
                        p.register_buffer('mask'+str(k),mask)
                        if mode!='magnitude': v.data.mul_(mask)

    @staticmethod
    def keep(v,n):
        idx=v.abs().flatten().topk(n,sorted=False).indices
        return torch.zeros(v.numel(),device=v.device,dtype=torch.bool).scatter_(0,idx,True).view_as(v)

    @torch.no_grad()
    def sparsify(self,j,step,opt):
        # Dense gradients are available at dormant locations within the active tile.
        # R lets them update between integrations, RigL regrows from zero.
        flips=0
        for layer in self.parts:
            p=layer[j]
            for k in (0,2):
                v=p[k]
                mask=getattr(p,'mask'+str(k))
                if self.mode in ['react','magnitude']:
                    if step%8: continue
                    new=self.keep(v,v.numel()//2)
                elif self.mode=='rigl' and (step-1)%8>=8-self.x:
                    drop=v.numel()//20
                    keep=self.keep(v.masked_fill(~mask,0),v.numel()//2-drop)
                    grow=self.keep(v.grad.abs().masked_fill(mask,0),drop)
                    new=keep|grow
                    v.masked_fill_(~keep,0)
                else: new=mask
                if new is not mask:
                    flips=flips+(new&~mask).sum()
                    mask.copy_(new)
                v.mul_(mask)
                for name in ('exp_avg','exp_avg_sq'):
                    opt.state[v][name].mul_(mask)
        return flips

    def forward(self,ids,j=None,return_boundary=False):
        h=self.io.emb(ids)+self.io.pos.weight[:ids.size(1)]
        n,t,d=h.shape
        for m,blocks in zip(self.att,self.parts):
            ln,qkv,proj,norm=m
            q,k,v=[a.view(n,t,4,d//4).transpose(1,2) for a in qkv(ln(h)).chunk(3,-1)]
            y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
            h=h+proj(y.transpose(1,2).reshape(n,t,d))
            normed=norm(h)
            if j is None and len(blocks)>1:
                # One dense FFN at inference. Concatenation cost is inside the clock.
                a,b,c=(torch.cat([u[k] for u in blocks]) for k in range(3))
            else: a,b,c=blocks[0 if j is None else j]
            u=F.gelu(F.linear(normed,a,b))@c
            scale=1.
            if j is not None and self.mode=='variance': scale=math.sqrt(self.x)
            if j is not None and self.mode=='mean': scale=self.x
            h=h+u*scale+m.postbias
        z=self.io.head(self.io.norm(h))
        return (z,h) if return_boundary else z

def mm_flops(d,w,rows,train):
    # 4 serial layers, attention, projections, head. Dense causal BMM estimate.
    return rows*T*(4*(8*d*d+4*d*w+4*T*d)+2*256*d)*(3 if train else 1)

def run(data,seed,d,x,mode,n,save=False,cap=None):
    start=begin(seed)
    model=Model(d,x,mode)
    params=sum(p.numel() for p in model.parameters())
    op=optim(model.parameters())
    inputs,val=batches(data,seed,n)
    setup=clock()-start
    valtime=merge=0.
    history=[];ops=0;flips=0;losses=[]
    width=sum(b[0].shape[0] for b in model.parts[0])
    for i,b in enumerate(inputs):
        j=i%x
        op.zero_grad(set_to_none=True)
        active=None if mode=='correct' and (i+1)%8==0 else j
        w=width if active is None else model.parts[0][j][0].shape[0]
        ops+=mm_flops(d,w,B,True)
        loss=ce(model(b[:,:-1],active),b)
        losses.append(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        op.step()
        if model.sparse:
            t0=clock()
            if mode in ('react','magnitude') and (i+1)%8==0:
                for k in range(x): flips+=model.sparsify(k,i+1,op)
            else: flips+=model.sparsify(j,i+1,op)
            merge+=clock()-t0
        if (i+1)%8==0 or i==n-1:
            t0=clock()
            with torch.no_grad(): lv=ce(model(val[:,:-1]),val).item()
            now=clock();valtime+=now-t0
            ops+=mm_flops(d,width,len(val),False)
            history.append(dict(step=i+1,elapsed=now-start,loss=lv,flops=ops))
            if cap and now-start>=cap: break
    end=clock()
    info=memory()
    zeros=0
    if model.sparse:
        zeros=sum(int((~getattr(p,'mask'+str(k))).sum()) for layer in model.parts for p in layer for k in [0,2])
        assert zeros==16*d*d
        assert all(not v[~getattr(p,'mask'+str(k))].count_nonzero() for layer in model.parts for p in layer
                   for k,v in enumerate(p) if k!=1)
    if mode=='compact': zeros=16*d*d
    row=dict(seed=seed,d=d,x=x,mode=mode,params=params,steps=i+1,loss=lv,tokens=B*T*(i+1),
             seconds=end-start,setup=setup,merge=merge,validation=valtime,history=history,
             estimated_flops=ops,ffn_masked=zeros,regrown=int(flips),train_loss=torch.stack(losses).tolist(),**info)
    if save:
        tic=clock()
        name=f'{mode}_{d}_{x}_{seed}_{n}'
        row['sha256']=checkpoint(name,model)
        row['checkpoint']=name
        row['archive_s']=clock()-tic
    return row

def jobs(stage):
    seeds=C['explore']
    if stage=='pilot':
        return [(s,144,x,m,32) for s in seeds for x,m in [(1,'dense'),(2,'direct'),(2,'variance'),
            (2,'mean'),(2,'uneven'),(2,'correct'),(4,'direct'),(4,'variance'),(4,'mean')]]
    if stage=='sparse':
        return [(s,320,x,m,32) for s in seeds for x in (1,2) for m in
            ('compact','static','rigl','react','magnitude')]
    if stage=='scale':
        return [(s,d,x,'dense' if x==1 else 'direct',C['scale_steps'])
            for s in seeds for d in C['widths'] for x in C['X'] if d!=144 or x>4]
    raise ValueError(stage)

def main(stage):
    data=corpus()
    run(data,3,144,1,'dense',8)
    session(stage,jobs(stage),lambda *a:run(data,*a,save=(a[0]==17 and a[1]==144 and a[2]<=2)
        or (stage=='sparse' and a[0]==17 and a[2]==2)))

if __name__=='__main__': main(sys.argv[1])
