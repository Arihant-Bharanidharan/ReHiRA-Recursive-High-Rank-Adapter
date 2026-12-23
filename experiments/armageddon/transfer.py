"""Corrections to independent training. Only selected leaves receive a gradient."""
from train import *

def interface(d,arch,trunk):
    s=shape(d,arch)
    end=sum(math.prod(a) for a in s[:10 if trunk else 2])
    tail=sum(math.prod(a) for a in s[-3:])
    return [slice(0,end),slice(-tail,None)],end+tail

def run_variant(data,seed,parent,x,arch,n,mode,fan=1,save=False,period=32):
    if mode in ('local','eager','boost','reset','mean','sync','packed'):
        return run(data,seed,parent,x,arch,n,mode,fan,save,period)
    start=old.begin(seed)
    d=width(parent,x,arch)
    inputs,val=inputs_fn(data,seed,n)
    bank=init(x,d,arch)
    p=bank.size(1)
    moments=[torch.zeros_like(bank),torch.zeros_like(bank),torch.zeros(x,device='cuda')]
    lr=C['lr']*(min(3,math.sqrt(x)) if mode in ('trunk_lr','io_lr','adaptive') else 1.)
    interface_mode=mode in ('trunk','trunk_lr','io','io_lr','weights','adaptive','stream')
    blocks,size=interface(d,arch,mode in ('trunk','trunk_lr','adaptive'))
    times=2 if mode=='async' else 1
    workers=[Worker(bank[0].clone(),d,arch,lr=lr) for _ in range(times)]
    for a in workers:a.prepare(inputs[0])
    streams=[torch.cuda.Stream() for _ in range(times)] if times>1 else []
    ready=clock()
    history=[];lat=[];valid=merge=0.;uses=[0]*x;depths=[]
    # Transfer through the reusable worker. Private states reside in contiguous device banks.
    last=-1;beta=1.
    prev_loss=None
    for i,b in enumerate(inputs):
        j=i%x
        if mode=='conditional':
            # Causal router, first input byte only. No target leakage.
            j=int(b[0,0].item())%x
        uses[j]+=1
        a=workers[i%times]
        if streams:
            with torch.cuda.stream(streams[i%times]):
                a.swap(j,bank,moments,True)
                a.train(b)
                a.swap(j,bank,moments,False)
        else:
            if interface_mode and i:
                # Reuse the last active predictor's interface with its Adam moments.
                # Only interface weights are common. FFN/attention elsewhere remain private.
                memories=[bank] if mode=='weights' else [bank]+moments[:2]
                for w in memories:
                    for sel in blocks:
                        if beta==1.:w[j,sel].copy_(w[last,sel])
                        else:w[j,sel].lerp_(w[last,sel],beta)
            a.swap(j,bank,moments,True)
            a.train(b)
            a.swap(j,bank,moments,False)
        last=j
        if (i+1)%period==0 or i+1==n:
            q=clock()
            with torch.no_grad():
                if interface_mode:
                    for w in ([bank] if mode=='weights' else [bank]+moments[:2]):
                        for sel in blocks:
                            w[:,sel].copy_(w[last,sel].clone().unsqueeze(0).expand_as(w[:,sel]))
                if mode=='tree':
                    # Bottom-up averaging of corresponding parameter coordinates.
                    # Same initialization for the IO may be preferable; test without assuming alignment.
                    u=bank
                    while len(u)>1:
                        u=u.unflatten(0,(-1,fan)).mean(1)
                        depths.append(len(u))
                    bank.lerp_(u,.25)
            e=clock();merge+=e-q
            with torch.no_grad():
                z=net(bank,val[:,:-1],d,arch)
                if mode=='conditional':
                    # Route each consecutive B-sequence batch by its first input byte.
                    z=z[(val[::B,0]%x).repeat_interleave(B),torch.arange(len(val),device='cuda')]
                else:z=reduce_logits(z,fan)
                score=task(z,val)
                del z
            if mode=='adaptive':
                # Activity feedback uses training loss on the last active batch only.
                v=a.loss.item()
                if prev_loss is not None: beta=.5 if v<prev_loss else 1.
                prev_loss=v
            end=clock();valid+=end-e
            history.append(dict(step=i+1,elapsed=end-start,eval_s=valid,merge_s=merge,beta=beta,**score))
    seconds=end-start
    row=dict(seed=seed,parent=parent,x=x,arch=arch,mode=mode,fan=fan,n=n,d=d,params=p*x,
        unique=p*x-(x-1)*size if interface_mode else p*x,interface=size if interface_mode else 0,
        active=p,uses=uses,tokens=n*B*T,history=history,seconds=seconds,setup=ready-start,
        validation=valid,merge=merge,depths=depths,staging_bytes=n*(6*p+2)*4,
        step_s=(seconds-(ready-start)-valid-merge)/n,
        flops=mm(d,arch)*T*(3*B*(n+times)+len(history)*x*len(val)),**score,**memory())
    if save:
        tic=clock()
        file=R/'checkpoints'/(os.environ.get('REHIRA_CHECKPOINT_PREFIX','')+f'{arch}_{parent}_{mode}_{x}_{seed}_{n}.safetensors')
        save_file({'bank':bank},str(file))
        row.update(file=file.name,sha256=digest(file),archive_s=clock()-tic)
    return row

def main():
    data=old.corpus()
    # Randomized interleaving of candidate mechanisms on the same minibatches.
    jobs=[(s,512,8,'attn',64,m,f) for s in C['seeds'] for m,f in
          [('local',1),('boost',1),('reset',1),('io',1),('weights',1),('io_lr',1),
           ('trunk',1),('trunk_lr',1),('adaptive',1),('conditional',1),
           ('tree',2),('tree',8),('local',2)]]
    random.Random(73).shuffle(jobs)
    run_jobs('variants',jobs,lambda *a:run_variant(data,*a))
    jobs=[(s,d,1,'attn',128) for s in C['seeds'] for d in C['dense_widths']+[512]]
    random.Random(87).shuffle(jobs)
    run_jobs('dense128',jobs,lambda *a:run(data,*a))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
