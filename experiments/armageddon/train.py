"""D-mode trials. Evaluation reads all leaves, training reads only chosen leaves."""
from engine import *

def task(z,b):
    # Held-out byte completion on non-space targets following a token boundary.
    prev=b[:,:-1]
    y=b[:,1:]
    mask=((prev==32)|(prev==10))&(y>32)
    top=z.argmax(-1)
    return dict(accuracy=(top==y).float().mean().item(),completion=(top[mask]==y[mask]).float().mean().item(),
                trials=int(mask.sum()),loss=loss(z,b).item())

def mm(d,arch,thin=False):
    # Approximate matmul FLOPs per input token in the forward direction.
    w=d*(2 if thin else 4)
    return 2*(4*w*d+(8*d*d+4*T*d if arch=='attn' else 2*T*d))+2*d*256

def run(data,seed,parent,x,arch,n,mode='local',fan=1,save=False,period=32):
    start=old.begin(seed)
    thin=mode=='packed'
    d=width(parent,x,arch)
    inputs,val=inputs_fn(data,seed,n)
    bank=init(x,d,arch,thin)
    p=bank.shape[1]
    moments=[torch.zeros_like(bank),torch.zeros_like(bank),torch.zeros(x,device='cuda')] if x>1 else None
    lr=C['lr']
    if mode in ('boost','reset','adaptive'):lr*=min(3,math.sqrt(x))
    worker=Worker(bank[0] if x==1 else bank[0].clone(),d,arch,thin,lr)
    prepared=clock()
    worker.prepare(inputs[0],mode!='eager')
    ready=clock()
    hist=[];eval_s=merge_s=swap_s=0.
    counts=[0]*x
    order=list(range(x))
    # All weights and moment banks remain on device.
    for i,b in enumerate(inputs):
        j=order[i%x];counts[j]+=1
        if x>1:
            worker.swap(j,bank,moments,True)
        worker.train(b)
        if x>1:
            worker.swap(j,bank,moments,False)
        if (i+1)%period==0 or i+1==n:
            q=clock()
            with torch.no_grad():
                if mode=='reset':
                    for a in moments:a.zero_()
                if mode in ('sync','adaptive'):
                    # Aligned vocabulary readouts and embeddings, blended into local models.
                    for v in list(slices(bank,d,arch))[0:1]+list(slices(bank,d,arch))[-2:]:
                        u=v
                        while len(u)>1:u=u.unflatten(0,(-1,2)).mean(1)
                        v.lerp_(u,.5)
            e=clock();merge_s+=e-q
            with torch.no_grad():
                if x==1:z=net(bank[0],val[:,:-1],d,arch,thin)
                else:
                    all_z=net(bank,val[:,:-1],d,arch,thin)
                    z=reduce_logits(all_z,fan)
                    del all_z
                score=task(z,val)
                del z
            end=clock()
            eval_s+=end-e
            hist.append(dict(step=i+1,elapsed=end-start,eval_s=eval_s,merge_s=merge_s,**score))
    seconds=end-start
    info=memory()
    # Active tensor payload moved by bank staging in both directions.
    moved=n*(6*p+2)*4 if x>1 else 0
    row=dict(seed=seed,parent=parent,x=x,arch=arch,mode=mode,fan=fan,n=n,d=d,params=p*x,
        active=p,uses=counts,tokens=n*B*T,history=hist,seconds=seconds,setup=ready-start,
        graph_s=ready-prepared,validation=eval_s,merge=merge_s,staging_bytes=moved,
        step_s=(seconds-(ready-start)-eval_s-merge_s)/n,
        flops=mm(d,arch,thin)*T*(3*B*(n+1)+len(hist)*x*len(val)),**score,**info)
    if save:
        tic=clock()
        file=R/'checkpoints'/(os.environ.get('REHIRA_CHECKPOINT_PREFIX','')+f'{arch}_{parent}_{mode}_{x}_{seed}_{n}.safetensors')
        save_file({'bank':bank},str(file))
        row.update(file=file.name,sha256=digest(file),archive_s=clock()-tic)
    return row

inputs_fn=inputs
def sweep():
    data=old.corpus()
    # Dense references and fragmentation run on the same optimized graph path.
    jobs=[(s,d,1,'attn',64) for s in C['seeds'] for d in C['dense_widths']+[512]]
    jobs+=[(s,d,x,'attn',64) for s in C['seeds'] for d in [224,512] for x in C['X'][1:]]
    jobs+=[(s,512,x,'mixer',64) for s in C['seeds'] for x in C['X']]
    random.Random(117).shuffle(jobs)
    run_jobs('sweep',jobs,lambda *a:run(data,*a,save=a[0]==17 and a[1]==512 and a[2] in (1,8)))

if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        smoke()
        sweep()
