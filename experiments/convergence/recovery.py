"""Lossy GPT-2 follow-up. Never writes Phase I probe or metrics."""
from common import *
import rehira.metrics as metrics
from rehira.gpt import load,forward
from reconstruction import factor
from reconciliation import align

def quant(a,bits):
    limit=2**(bits-1)-1
    group=a.reshape(-1,64)
    scale=group.abs().amax(1,keepdim=True).clamp_min(1e-20)/limit
    code=(group/scale).round().clamp(-limit,limit).to(torch.int8)
    if bits==4:
        packed=((code[:,::2]+7)<<4)|((code[:,1::2]+7)&15)
        code=torch.stack([((packed>>4)&15)-7,(packed&15)-7],-1).flatten(1)
    return (code.float()*scale).view_as(a),a.numel()*bits//8+scale.numel()*4

def correction(w,mode,features=None):
    z,n=quant(w,8)
    history=[(w-z).square().sum()]
    rank=0
    if mode in ('res4','res8'):
        r,k=quant(w-z,int(mode[-1]))
        z=z+r
        n+=k
    elif mode=='calibrate':
        z,g=align(z,features,features@w)
        n+=4*g.numel()
    elif mode in ('ridge','adaptive','add'):
        rank=4
        if mode=='adaptive':
            # Spend extra rank on high relative error. Storage is reported.
            rank=6 if history[0]>.000036*w.square().sum() else 2
        for _ in range(2):
            e=w-z
            if mode=='ridge':
                reg=.04*z.square().mean()
                a,b=factor(e*z/(z.square()+reg),rank)
                u=z*(a@b)
                step=((e*u).sum()/u.square().sum().clamp_min(1e-25)).clamp(0,1)
                z=z+z*((step*a)@b)
            else:
                a,b=factor(e,rank)
                z=z+a@b
            n+=4*(a.numel()+b.numel())
            history.append((w-z).square().sum())
    if len(history)==1: history.append((w-z).square().sum())
    return z,n,torch.stack(history),rank

def collect(w,ids):
    # Reference inputs for all 48 linear maps, independent calibration tokens.
    from torch.nn import functional as F
    x=w['wte.weight'][ids]+w['wpe.weight'][:ids.numel()]
    result={}
    for i in range(12):
        p=f'h.{i}.'
        def ln(y,name):
            return F.layer_norm(y,(768,),w[p+name+'.weight'],w[p+name+'.bias'])
        def linear(y,name):
            name=p+name
            result[name+'.weight']=y
            return y@w[name+'.weight']+w[name+'.bias']
        qkv=linear(ln(x,'ln_1'),'attn.c_attn')
        q,k,v=[y.reshape(1,-1,12,64).transpose(1,2) for y in qkv.chunk(3,-1)]
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(-1,768)
        x=x+linear(a,'attn.c_proj')
        x=x+linear(F.gelu(linear(ln(x,'ln_2'),'mlp.c_fc'),approximate='tanh'),'mlp.c_proj')
    return result

@torch.inference_mode()
def main():
    metrics.OUT=R
    assert digest(DATA/'model.safetensors')=='248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'
    cpu,tok=load()
    w={k:v.to(D) for k,v in cpu.items()}
    del cpu
    ids=torch.tensor(json.loads(Path('results/environment.json').read_text())['windows'],device=D)
    norm=sum(a.square().sum() for a in w.values()).sqrt()
    base,cache=metrics.measure(w,ids)
    assert abs(base['loss']-json.loads(Path('results/reference.json').read_text())['loss'])<1e-5
    cal=tok.encode((DATA/'input.txt').read_text(encoding='utf8')[:30000]).ids
    def run(seed,mode):
        start=begin(seed)
        feat={}
        if mode=='calibrate':
            offset=random.Random(seed).randrange(len(cal)-128)
            feat=collect(w,torch.tensor(cal[offset:offset+128],device=D))
        z={};size=0;hist=0;mx=[];ranks=[]
        for k,a in w.items():
            if k.startswith('h.') and a.ndim==2:
                z[k],n,h,r=correction(a,mode,feat.get(k))
                hist=hist+h
                mx.append((z[k]-a).abs().max())
                size+=n
                ranks.append(r)
            else:
                z[k]=a
                size+=a.numel()*4
        elapsed=clock()-start
        row,_=metrics.measure(z,ids,cache)
        errors=(hist.sqrt()/norm).tolist()
        row.update(seed=seed,mode=mode,relative=errors[-1],history=errors,bytes=size,
                   ratio=row['ppl']/base['ppl'],max_abs=max(mx).item(),ranks=ranks,
                   seconds=elapsed,total_s=clock()-start,**memory())
        row['passes']=errors[-1]<=.001 and row['agreement']>=.99 and row['ratio']<=1.01
        return row
    session('recovery',[(s,m) for s in C['explore'] for m in
            ['group8','ridge','adaptive','add','calibrate','res4','res8']],run)
if __name__=='__main__': main()
