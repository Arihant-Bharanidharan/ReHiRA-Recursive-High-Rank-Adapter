"""Exact SVD controls on one real GPT-2 attention output projection."""
from time import perf_counter
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from safetensors import safe_open
from rehira import DATA, OUT, save

def spectrum(d):
    s = np.linalg.svd(d, compute_uv=False)
    p = s[s>0]/s.sum() if s.sum() else s[:0]
    return s, dict(numerical=int((s>s[0]*1e-5).sum()),
        effective=float(np.exp(-np.dot(p,np.log(p)))) if len(p) else 0.,
        stable=float((s@s)/s[0]**2) if len(p) else 0.,
        condition=float(s[0]/s[-1]) if s[-1]>s[0]*1e-12 else None)

def trunc(x,r):
    a,s,b = np.linalg.svd(x,full_matrices=False)
    return (a[:,:r]*s[:r])@b[:r]

def main():
    with safe_open(str(DATA/'model.safetensors'),framework='numpy') as f:
        w = f.get_tensor('h.0.attn.c_proj.weight').astype('float64')
    step = np.abs(w).max()/127
    base = np.round(w/step)*step
    out,spectra = [],{}
    def record(name,z,params,secs,anchor=base):
        s,stats = spectrum(z-anchor)
        spectra[name] = s
        out.append(dict(method=name,relative=float(np.linalg.norm(z-w)/np.linalg.norm(w)),
            max_abs=float(np.max(np.abs(z-w))),factor_entries=params,fit_seconds=secs,**stats))
    record('full',w,w.size,0.,np.zeros_like(w))
    record('int8',base,0,0.)
    r = 8
    count = sum(w.shape)*r
    start = perf_counter()
    z = trunc(w,r)
    record('svd8',z,count,perf_counter()-start,np.zeros_like(w))
    start = perf_counter()
    z = base+trunc(w-base,r)
    record('add8',z,count,perf_counter()-start)
    for mode,cycles,blocks in [('hira',1,1),('block',1,2),('recursive',4,1),('hybrid',2,1)]:
        z = base.copy()
        secs = 0
        for i in range(cycles):
            start = perf_counter()
            rr = r//(cycles*blocks*(2 if mode=='hybrid' else 1))
            ratio = np.divide(w-z,z,out=np.zeros_like(w),where=z!=0)
            modulation = np.vstack([np.hstack([trunc(v,rr) for v in np.hsplit(u,blocks)])
                                    for u in np.vsplit(ratio,blocks)])
            z = z+z*modulation
            if mode=='hybrid':
                z += trunc(w-z,rr)
            secs += perf_counter()-start
            record(mode+str(i+1),z,count*(i+1)//cycles,secs)
    # Exact multiplicative recovery is impossible on lost nonzero support.
    save('svd.json',dict(matrix='h.0.attn.c_proj.weight',zero_count=int((base==0).sum()),
        multiplicative_error_floor=float(np.linalg.norm(w[base==0])/np.linalg.norm(w)),rows=out))
    np.savez(OUT/'singular_values.npz',**spectra)
    for a in out:
        print(a['method'],a['relative'],a['effective'])

if __name__=='__main__':
    main()
