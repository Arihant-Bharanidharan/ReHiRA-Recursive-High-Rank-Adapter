import time,psutil,torch
import numpy as np
from torch.nn import functional as F
from .gpt import forward
from . import OUT

def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()

def memory():
    mem = psutil.Process().memory_info()
    return dict(rss=mem.rss,process_peak=getattr(mem,'peak_wset',None),
                vram=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())

def measure(w,windows,ref=None):
    timings,ce,kl,cos,agreement,errors = [],[],[],[],[],[]
    cache = []
    for i,row in enumerate(windows):
        t = clock()
        z,h = forward(w,row[None,:-1])
        timings.append(clock()-t)
        z = z[0].float()
        h = h.float()
        ce.append(F.cross_entropy(z,row[1:]).item())
        if ref is None:
            cache.append((z.cpu(),h.cpu()))
            if not i:
                np.savez(OUT/'probe.npz',window=row.cpu().numpy(),
                         logits=cache[-1][0].numpy(),hidden=cache[-1][1].numpy())
        else:
            a,b = (v.to(z.device) for v in ref[i])
            agreement.append((a.argmax(1)==z.argmax(1)).float().mean().item())
            errors.append((z-a).abs().max().item())
            cos.append(F.cosine_similarity(b,h,dim=-1).mean((1,2)).tolist())
            # KL(P_ref || P_candidate), log-softmax in double for tiny drift
            kl.append(F.kl_div(z.double().log_softmax(1),a.double().log_softmax(1),
                       log_target=True,reduction='batchmean').item())
            del a,b
        del z,h
    res = dict(loss=float(np.mean(ce)),ppl=float(np.exp(np.mean(ce))),
               latency_ms=1000*float(np.median(timings)),loss_by_window=ce,
               agreement=float(np.mean(agreement)) if agreement else 1.,
               max_logit=max(errors,default=0.),kl=float(np.mean(kl)) if kl else 0.,
               cosine=float(np.mean(cos)) if cos else 1.,
               cosine_by_layer=np.mean(cos,axis=0).tolist() if cos else [1.]*14)
    return res,cache
