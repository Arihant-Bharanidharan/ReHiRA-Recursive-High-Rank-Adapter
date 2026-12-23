"""Mechanism isolation on the four-branch Phase I predictor."""
from common import *
from baselines import create,integrated,reconcile,Projection

MODES=['dense','private','direct','pure','recursive','hybrid','rank','lr','alignment',
       'boundary','knowledge','synthetic','schedule','overlap','global','tree','moments']

class Adapter(Projection):
    def forward(self,x):
        w=self.weight
        if hasattr(self,'left'):
            a=self.left[:,:self.r]@self.right[:self.r]
            w=w*(1+a)
            if hasattr(self,'add'):
                w=w+self.add@self.down
        return F.linear(x,w,self.bias)

def attach(groups,mode):
    layers=[]
    if mode in ['pure','recursive','hybrid','rank']:
        for m in groups.modules():
            if isinstance(m,Projection):
                m.__class__=Adapter
                m.r=4 if mode in ['hybrid','rank'] else 8
                m.adapt('mul',8 if mode=='rank' else m.r)
                if mode=='hybrid':
                    m.add=nn.Parameter(torch.zeros_like(m.left))
                    m.down=nn.Parameter(torch.randn_like(m.right)*.01)
                layers.append(m)
    return layers

@torch.no_grad()
def fold(layers,op,mode):
    for m in layers:
        u=m.left[:,:m.r]@m.right[:m.r]
        m.weight.mul_(1+u)
        if mode=='rank':
            # Increase rank where the modulation uses several independent directions.
            e=(u.square().sum()**2/(u.T@u).square().sum().clamp_min(1e-30)).item()
            m.r=8 if e>.6*m.r else 4
        if mode=='hybrid':
            m.weight.add_(m.add@m.down)
            m.add.zero_()
            m.down.normal_(std=.01)
        m.left.zero_()
        m.right.normal_(std=.1)
        for p in m.parameters():
            if p is not m.bias: op.state.pop(p,None)

def run(data,seed,mode,n=24):
    start=begin(seed)
    x=1 if mode=='dense' else 4 if mode=='tree' else 2
    groups,total=create(144,T,x,'direct',D)
    private=mode in ('private','tree','moments')
    if not private:
        for g in groups[1:]: g.io=groups[0].io
    layers=attach(groups,mode)
    if mode=='lr':
        op=optim([dict(params=g.body.parameters()) for g in groups]+[dict(params=groups[0].io.parameters())])
    else: op=optim(groups.parameters())
    batches_,val=batches(data,seed,n)
    setup=clock()-start
    cycle=ev=0.
    history=[]; use=[0]*x; ema=[5.]*x; rates=[]; ranks=[]
    synthetic=None
    calls=[0]
    def branches(g,h):
        calls[0]+=len(g.body)
        return torch.stack([m(h) for m in g.body]).mean(0)
    for i,b in enumerate(batches_):
        j=i%x
        if mode=='schedule' and i%4==3: j=int(np.argmax(ema))
        use[j]+=1
        g=groups[j]
        if mode=='lr':
            rate=.001*min(2.,max(.5,math.sqrt(x)*ema[j]/np.mean(ema)))
            op.param_groups[j]['lr']=float(rate)
            rates.append(float(rate))
        op.zero_grad(set_to_none=True)
        h=g.embed(b[:,:-1])
        if mode=='global' and (i+1)%8==0:
            calls[0]+=4
            loss=ce(integrated(groups,b[:,:-1]),b)
        else:
            local=branches(g,h)
            if mode=='overlap':
                calls[0]+=1
                local=(2*local+groups[1-j].body[0](h))/3
            logits=g.read(local)
            loss=ce(logits,b)
            if mode in ['boundary','knowledge','alignment']:
                with torch.no_grad(): peer=branches(groups[1-j],h)
                if mode=='boundary':
                    loss=loss+.05*F.mse_loss(local,peer)
                if mode=='knowledge':
                    teacher=g.read(peer).detach().softmax(-1)
                    loss=loss+.2*F.kl_div(logits.log_softmax(-1),teacher,reduction='sum')/(B*T)
                if mode=='alignment':
                    truth=ce(g.read((local+peer)*.5),b)
                    a=torch.autograd.grad(truth,local,retain_graph=True)[0]
                    l=torch.autograd.grad(loss,local,retain_graph=True)[0]
                    # Match the direction through the active boundary, retain local norm.
                    v=a*(l.norm()/a.norm().clamp_min(1e-12))-l
                    loss=loss+(local*v.detach()).sum()
            if mode=='synthetic':
                feat=torch.cat((local.detach(),F.one_hot(b[:,1:],256).float()),-1).flatten(0,1)
                if i%8==0:
                    with torch.no_grad(): peer=branches(groups[1-j],h)
                    truth=ce(g.read((local+peer)*.5),b)
                    y=torch.autograd.grad(truth,local,retain_graph=True)[0].flatten(0,1)
                    synthetic=feat.T@torch.linalg.solve(feat@feat.T+torch.eye(B*T,device=D),y)
                loss=loss+(local.flatten(0,1)*(feat@synthetic)).sum()
        loss.backward()
        if mode in ['lr','schedule']: ema[j]=.6*ema[j]+.4*loss.detach().item()
        torch.nn.utils.clip_grad_norm_(groups.parameters(),1.)
        op.step()
        if (i+1)%8==0:
            t=clock()
            if private:
                reconcile(groups,'direct',[op]*x)
                if mode=='moments':
                    with torch.no_grad():
                        for ps in zip(*(g.io.parameters() for g in groups)):
                            for k in ['exp_avg','exp_avg_sq']:
                                v=torch.stack([op.state[p][k] for p in ps]).mean(0)
                                for p in ps: op.state[p][k].copy_(v)
            if layers and mode!='pure':
                fold(layers,op,mode)
                ranks.append([m.r for m in layers])
            t2=clock();cycle+=t2-t
            with torch.no_grad(): lv=ce(integrated(groups,val[:,:-1]),val).item()
            now=clock();ev+=now-t2
            history.append(dict(step=i+1,elapsed=now-start,loss=lv))
    return dict(seed=seed,mode=mode,x=x,params=total,loss=lv,seconds=now-start,setup=setup,
        history=history,merge=cycle,validation=ev,uses=use,train_branch_forwards=calls[0],
        rates=rates,ranks=ranks,**memory())

if __name__=='__main__':
    data=corpus('verse')
    run(data,7,'dense',8)
    session('screen',[(s,m) for s in C['explore'] for m in MODES],lambda *a:run(data,*a))
