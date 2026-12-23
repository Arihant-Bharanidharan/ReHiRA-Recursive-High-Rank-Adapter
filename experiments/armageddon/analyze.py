from lab import *
from collections import defaultdict
def groups(r,keys):
    d=defaultdict(list)
    for j in r:d[tuple(j[k] for k in keys)].append(j)
    return d
def main():
    data=rows('sweep')
    fits={}
    for n,name in [(64,'sweep'),(128,'dense128')]:
        r=rows(name)
        g=groups([a for a in r if a['x']==1 and a['arch']=='attn'],['parent'])
        means=sorted([(x[0],np.mean([a['params'] for a in v]),np.mean([a['seconds'] for a in v])) for x,v in g.items()])
        z=np.log(np.array(means)[:,1:])
        c,cov=np.polyfit(z[:,0],z[:,1],1,cov=True)
        fits[str(n)]=dict(p=c[0],intercept=c[1],se=float(np.sqrt(cov[0,0])),points=means,
                           residual=(z[:,1]-np.polyval(c,z[:,0])).tolist())
    a=[j for j in data if j['arch']=='attn' and j['parent']==512]
    g=groups(a,['x']);x=np.array(sorted(k[0] for k in g))
    t=np.array([np.mean([i['seconds'] for i in g[(k,)]]) for k in x])
    c,cov=np.polyfit(np.log(x),np.log(t[0]/t),1,cov=True)
    fits['speed']=dict(b=c[0],se=float(np.sqrt(cov[0,0])),x=x.tolist(),
                       seconds=t.tolist(),speed=(t[0]/t).tolist(),
                       residual=(np.log(t[0]/t)-np.polyval(c,np.log(x))).tolist())
    # Fit f using p from dense measurements and omit X=1. h=0 is a
    # best-case constrained fit, not an independent measured overhead.
    p=fits['64']['p'];u=1-x[1:]**(1-p);y=1-t[1:]/t[0]
    f=float(np.clip(np.dot(u,y)/np.dot(u,u),0,1))
    fits['amdahl']=dict(p=p,f=f,assumed_h=0,residual=(t/t[0]-(1-f+f*x**(1-p))).tolist())
    (R/'fits.json').write_text(json.dumps(fits,indent=2))
    print(json.dumps(fits,indent=2))
if __name__=='__main__':main()
