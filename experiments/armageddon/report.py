from lab import *
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
def avg(g,k):return float(np.mean([a[k] for a in g]))
def group(rs,keys):
    out=defaultdict(list)
    for r in rs:
        if 'failure' not in r:out[tuple(r[k] for k in keys)].append(r)
    return out
def main():
    s=rows('sweep');v=rows('variants');a=rows('autopsy')
    f=rows('confirm_test');q=rows('confirm_verse')
    table=[]
    for (arch,parent,x),g in sorted(group(s,['arch','parent','x']).items()):
        ref=[r for r in s if r['arch']==arch and r['parent']==parent and r['x']==1]
        base=avg(ref,'seconds');diff=avg(g,'loss')-avg(ref,'loss')
        table.append(dict(arch=arch,parent=parent,x=x,n=len(g),params=g[0]['params'],active=g[0]['active'],
             seconds=avg(g,'seconds'),speed=base/avg(g,'seconds'),loss=avg(g,'loss'),
             delta=diff,relative=diff/avg(ref,'loss'),perplexity_ratio=math.exp(diff),
             flops=avg(g,'flops'),vram=avg(g,'vram')/2**20,setup=avg(g,'setup'),
             validation=avg(g,'validation'),step=avg(g,'step_s')))
    with (R/'summary.csv').open('w',newline='') as f0:
        w=csv.DictWriter(f0,fieldnames=table[0].keys());w.writeheader();w.writerows(table)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(4,3,figsize=(15,16),constrained_layout=True)
    fig.suptitle('REHiRA Phase III · measured MX450 results',fontsize=19,weight='bold')
    a1=ax.ravel();g=[r for r in table if r['arch']=='attn' and r['parent']==512]
    x=[r['x'] for r in g]
    a1[0].plot(x,[r['speed'] for r in g],'o-',label='Measured')
    a1[0].plot(x,[i*i for i in x],'--',label='Ideal cubic')
    a1[0].set_yscale('log');a1[0].legend()
    a1[1].loglog(x,[r['speed'] for r in g],'o-')
    b=np.polyfit(np.log(x),np.log([r['speed'] for r in g]),1)[0]
    a1[1].set_title(f'Speedup exponent b = {b:.2f}')
    a1[2].plot(x,[r['loss'] for r in g],'o-')
    for a0 in a1[:3]:a0.set_xscale('log',base=2);a0.set_xlabel('Fragments')
    a1[0].set_title('Speedup and cubic hypothesis');a1[2].set_title('Held-out loss')
    for k,rr in enumerate([f,q],3):
        for parent,mode,xx,col,label in [(512,'local',1,'navy','Dense 6.6M'),(360,'local',1,'orange','Dense 3.3M'),(512,'local',2,'green','Independent X=2'),(512,'local',8,'gray','Independent X=8'),(512,'trunk_lr',8,'teal','Shared X=8')]:
            z=[j for j in rr if j['mode']==mode and j['x']==xx and j['parent']==parent]
            if z:
                a1[k].plot(np.mean([[h['elapsed'] for h in j['history']] for j in z],0),
                np.mean([[h['loss'] for h in j['history']] for j in z],0),color=col,label=label)
        a1[k].legend(fontsize=7);a1[k].set_title(['Held-out code','Held-out verse'][k-3]);a1[k].set_xlabel('Seconds')
    means=group(a,['x'])
    xx=sorted(i[0] for i in means)
    for field in ('forward','backward','optimizer'):
        a1[5].plot(xx,[np.mean([t[field] for r in means[(x0,)] for t in r['traces'] if not t['detail']]) for x0 in xx],label=field)
    a1[5].set_xscale('log',base=2);a1[5].legend(fontsize=7);a1[5].set_title('Autopsy stage times · ms')
    vs=group(v,['mode','fan'])
    for (mode,fan),items in vs.items():a1[6].scatter(avg(items,'seconds'),avg(items,'loss'),label=f'{mode} {fan}',s=25)
    a1[6].set_title('Integration and transfer tradeoffs');a1[6].set_xlabel('Seconds')
    a1[6].legend(fontsize=5,ncol=2)
    for mode,items in group(rows('controls'),['mode']).items():
        a1[7].scatter(avg(items,'seconds'),avg(items,'loss'),label=mode[0],s=30)
    a1[7].set_title('Dense and sparse controls');a1[7].set_xlabel('Seconds');a1[7].legend(fontsize=6,ncol=2)
    for arch,parent,col in [('attn',512,'teal'),('mixer',512,'orange'),('attn',224,'navy')]:
        gg=[r for r in table if r['arch']==arch and r['parent']==parent]
        a1[8].scatter([r['flops']/1e9 for r in gg],[r['loss'] for r in gg],label=f'{arch} {parent}',color=col)
    a1[8].set_xscale('log');a1[8].set_title('Quality and estimated compute');a1[8].set_xlabel('GFLOPs');a1[8].legend(fontsize=7)
    for i,label in enumerate(['validation','setup']):
        a1[9].plot(x,[r[label] for r in g],'o-',label=label)
    a1[9].set_xscale('log',base=2);a1[9].legend();a1[9].set_title('Setup and integration + validation');a1[9].set_xlabel('Fragments');a1[9].set_ylabel('Seconds')
    aa=rows('tree_errors')
    for k,group0 in group(aa,['x']).items():
        for item in group0:
            for m in item['measurements']:
                a1[10].scatter(m['depth'],m['latency_ms'],s=12,label=f"X={k[0]}" if item is group0[0] else None)
    a1[10].set_title('Recursive reduction cost');a1[10].set_xlabel('Depth');a1[10].set_ylabel('Milliseconds')
    a1[10].legend(fontsize=6,ncol=2)
    shared=np.mean([r['shared']/r['params'] for r in a])
    a1[11].bar(['Shared parameters','Remaining parameters'],[shared,1-shared],color=['#994d38','#008577'])
    a1[11].set_ylim(0,1);a1[11].set_title('Phase II model parameter fraction')
    a1[11].set_ylabel('Fraction of model')
    fig.savefig(R/'armageddon.png',dpi=150)
    print('wrote',R/'summary.csv',R/'armageddon.png',flush=True)
if __name__=='__main__':main()
