"""Phase zero. No optimizer or weight gradients."""
import json,hashlib,sys
from pathlib import Path
import numpy as np
import torch
from rehira import OUT,DATA,save
from rehira.gpt import load,forward,greedy
from rehira.metrics import clock,measure,memory
from fragmentation import split,join,layout
from reconstruction import encode,decode,counts
from reconciliation import drift,align
sys.path.insert(0,str(Path('benchmarks').resolve()))
from fetch import verify
from spectrum import spectrum

cfg = json.loads(Path('configs/pilot.json').read_text())
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
probe = 'h.0.attn.c_proj.weight'

def numel(w):
    return sum(a.numel() for a in w.values())

def reset():
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats()

def project(w,x,method,rank,cycles):
    candidate,entries,size,trace = {},0,0,[0]*cycles
    for k,v in w.items():
        if k.startswith('h.') and v.ndim==2:
            payload,errors = encode(v,x,method,rank,cycles)
            a,b = counts(payload)
            entries += a
            size += b
            candidate[k] = decode(payload)
            trace = [u+e for u,e in zip(trace,errors)]
            if k==probe:
                base = (payload[0].float()*payload[1]).flatten(0,1)
            del payload
        else:
            candidate[k] = v
            entries += v.numel()
            size += 4*v.numel()
    return candidate,base,dict(entries=entries,bytes=size),trace

@torch.inference_mode()
def main():
    start = clock()
    verify()
    cpu,tok = load()
    checks = {k:dict(shape=list(v.shape),sha256=hashlib.sha256(v.numpy()).hexdigest())
              for k,v in cpu.items()}
    save('weights.json',checks)
    w = {k:v.to(device) for k,v in cpu.items()}
    del cpu
    total = numel(w)
    norm = sum(v.square().sum() for v in w.values()).sqrt().item()
    text = (DATA/'input.txt').read_text(encoding='utf8')
    ids = tok.encode(text[int(len(text)*.9):]).ids
    t = cfg['context']
    starts = np.linspace(0,len(ids)-t-1,cfg['windows'],dtype=int)
    windows = torch.tensor([ids[i:i+t+1] for i in starts],device=device)
    torch.manual_seed(cfg['seed'])
    save('environment.json',dict(device=device,torch=str(torch.__version__),cuda=torch.version.cuda,
         gpu=torch.cuda.get_device_name() if device=='cuda' else None,
         capability=torch.cuda.get_device_capability() if device=='cuda' else None,
         available_total=torch.cuda.mem_get_info() if device=='cuda' else None,
         parameters=total,windows=windows.tolist(),norm=norm))
    forward(w,windows[:1,:-1])
    reset()
    ref,cache = measure(w,windows)
    generated = [greedy(w,tok,p,12,device) for p in ('The meaning of life is','To be, or not to be')]
    save('reference.json',dict(**ref,**memory(),generated=generated,elapsed=clock()-start))
    print('R0',ref['loss'],ref['ppl'],generated,flush=True)
    rows = []
    def score(z,label,x,secs,extra,base=None):
        info = dict(method=label,x=x,reconstruct_s=secs,entries=total,bytes=total*4)
        info.update(extra)
        if label.startswith('exact'):
            assert z.keys()==w.keys()
            assert all(a.shape==z[k].shape and torch.equal(a.view(torch.int32),z[k].view(torch.int32))
                       for k,a in w.items())
            info.update(relative=0.,max_abs=0.,bitwise=True)
        else:
            diffs = [(z[k],a) for k,a in w.items() if z[k] is not a]
            info.update(relative=sum((a-b).square().sum() for a,b in diffs).sqrt().item()/norm,
                        max_abs=torch.stack([(a-b).abs().max() for a,b in diffs]).max().item())
        if base is not None:
            delta = (z[probe]-base).cpu().numpy().astype(float)
            singular,stats = spectrum(delta)
            np.save(OUT/f'{label}_{x}_spectrum.npy',singular)
            info.update(stats)
        metrics,_ = measure(z,windows,cache)
        info.update(metrics,**memory())
        info.update(delta=info['loss']-ref['loss'],ratio=info['ppl']/ref['ppl'])
        info['passes'] = (info['relative']<=cfg['weight_limit'] and info['ratio']<=cfg['ppl_limit']
                          and info['agreement']>=cfg['agreement_min'])
        rows.append(info)
        save('resurrection.json',rows)
        print(label,x,info['relative'],info['ratio'],info['agreement'],secs,flush=True)
        if label.startswith('exact'):
            assert info['max_logit']==0 and info['agreement']==1.
    if device=='cuda':
        reset()
        tic = clock()
        half = {k:v.half() for k,v in w.items()}
        secs = clock()-tic
        forward(half,windows[:1,:-1])
        score(half,'fp16',1,secs,dict(bytes=total*2))
        del half
    skips = []
    for mode in ('depth','width','hybrid','tensor'):
        for x in cfg['factors']:
            if max(layout(mode,x))>12 and mode!='tensor':
                skips.append([mode,x,'Only 12 transformer blocks or complete heads'])
                continue
            reset()
            tic = clock()
            groups,shared = split(w,mode,x)
            sizes = [numel(g) for g in groups]
            assert min(sizes)>0 and sum(sizes)+numel(shared)==total
            z = join(groups,shared,mode)
            secs = clock()-tic
            del groups
            score(z,'exact_'+mode,x,secs,dict(sizes=sizes,shared=numel(shared)))
            del z,shared
    save('skips.json',skips)
    for x in cfg['factors']:
        r,c = cfg['rank'],cfg['cycles']
        for mode,rank,cycles in [('int8',0,0),('add',r*c,1),('hira',r*c,1),
                                 ('recursive',r,c),('hybrid',r//2,c)]:
            reset()
            torch.manual_seed(cfg['seed'])
            tic = clock()
            z,base,extra,trace = project(w,x,mode,rank,cycles)
            secs = clock()-tic
            extra['relative_by_cycle'] = [e.sqrt().item()/norm for e in trace]
            score(z,mode,x,secs,extra,base if cycles else None)
            del z,base
    # Calibrate the first MLP expansion using a disjoint 128-token passage.
    key = 'h.0.mlp.c_fc.weight'
    cal = torch.tensor([tok.encode(text[:2000]).ids[:t]],device=device)
    tic = clock()
    _,h = forward(w,cal)
    # Recreate block-zero pre-MLP input from its embedding and attention branch.
    p = 'h.0.'
    F = torch.nn.functional
    a = F.layer_norm(h[0],(768,),w[p+'ln_1.weight'],w[p+'ln_1.bias'])
    qkv = a@w[p+'attn.c_attn.weight']+w[p+'attn.c_attn.bias']
    q,k,v = [y.view(1,t,12,64).transpose(1,2) for y in qkv.chunk(3,-1)]
    a = F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(t,768)
    residual = h[0,0]+a@w[probe]+w[p+'attn.c_proj.bias']
    features = F.layer_norm(residual,(768,),w[p+'ln_2.weight'],w[p+'ln_2.bias'])
    response = features@w[key]
    setup = clock()-tic
    for noise in [0.,0.02]:
        reset()
        torch.manual_seed(44)
        tic = clock()
        b = drift(w[key],8,noise)
        secs = clock()-tic
        name = 'gain' if noise==0 else 'noisy'
        score({**w,key:b},name,8,secs,{})
        reset()
        tic = clock()
        a,g = align(b,features,response)
        secs = clock()-tic
        score({**w,key:a},name+'_aligned',8,setup+secs,
              dict(calibration_setup=setup,entries=total+g.numel(),bytes=4*(total+g.numel()),
                   calibration_values=features.numel()+response.numel()))
    save('phase0.json',dict(wall_s=clock()-start,rows=len(rows),**memory()))

if __name__=='__main__':
    main()
