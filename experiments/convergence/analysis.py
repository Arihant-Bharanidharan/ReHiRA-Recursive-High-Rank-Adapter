"""Analysis from raw JSONL only. Requires NumPy and Matplotlib, no CUDA."""
import json,csv,math,itertools,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
C=json.loads(Path('configs/convergence.json').read_text())
R=Path('results/convergence')
X=C['X']
def read(n):
    return list(map(json.loads,(R/(n+'.jsonl')).read_text().splitlines()))
def out(n,rows):
    with (R/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def tier(delta):
    return next((t for t,v in zip('SABC',C['tiers']) if delta<=v),'FAIL')
def interval(v):
    n=len(v)
    half={3:4.302653,5:2.776445}[n]*np.std(v,ddof=1)/math.sqrt(n)
    return np.mean(v)-half,np.mean(v)+half
def mean(rows,key): return float(np.mean([a[key] for a in rows]))
def by(rows,fields):
    blocks=defaultdict(list)
    for a in rows:
        blocks[tuple(a[k] for k in fields)].append(a)
    return blocks
def nondom(rows,fields):
    v=np.array([[a[k] for k in fields] for a in rows])
    return [not np.any(np.all(v<=x,1)&np.any(v<x,1)) for x in v]
def results():
    raw={}
    for name in ['screen','repeat','pilot','scale','sparse','confirm','normalize','tree_sparse','timing']:
        group='serial' if name in ['pilot','scale','sparse'] else name
        for a in read(name):
            if 'failure' in a: raise RuntimeError(a)
            a['stage']=group
            a.setdefault('d',144)
            a.setdefault('tokens',6144)
            key=(group,a['d'],a['seed'],a['mode'],a['x'])
            assert key not in raw
            raw[key]=a
    cells=[];comparisons=[]
    for (stage,d,m,x),a in sorted(by(raw.values(),['stage','d','mode','x']).items()):
        assert len(a)==(5 if stage in ['repeat','confirm','timing'] else 3)
        dense=[raw[stage,d,j['seed'],'dense',1] for j in a]
        assert all(p['tokens']==q['tokens'] for p,q in zip(a,dense))
        diff=np.array([p['loss']-q['loss'] for p,q in zip(a,dense)])
        rel=diff/[q['loss'] for q in dense]
        lo,hi=interval(rel)
        tm=mean(a,'seconds')
        tl,th=interval([p['seconds']-q['seconds'] for p,q in zip(a,dense)])
        cell=dict(stage=stage,width=d,mode=m,x=x,seeds=len(a),params=a[0]['params'],
            tokens=a[0]['tokens'],loss=mean(a,'loss'),delta=diff.mean(),relative=rel.mean(),
            low=lo,high=hi,tier=tier(rel.mean()),upper_tier=tier(hi),
            ppl_ratio=np.exp(diff.mean()),seconds=tm,time_diff_lo=tl,time_diff_hi=th,
            speed=mean(dense,'seconds')/tm,peak_mib=max(j['vram'] for j in a)/2**20,
            setup=mean(a,'setup'),merge=mean(a,'merge'),validation=mean(a,'validation'),
            gflops=a[0].get('estimated_flops',0)/1e9 if 'estimated_flops' in a[0] else '',
            regrown=mean(a,'regrown') if 'regrown' in a[0] else '',
            improvement_per_s=np.mean([(j['history'][0]['loss']-j['loss'])/
                (j['seconds']-j['history'][0]['elapsed']) for j in a]))
        cells.append(cell)
        for p,q in zip(a,dense):
            def hit(j,target):
                return next((h['elapsed'] for h in j['history'] if h['loss']<=target),None)
            def sustained(j):
                h=j['history']
                return next((j1['elapsed'] for j0,j1 in zip(h,h[1:]) if max(j0['loss'],j1['loss'])<=3.),None)
            cap=min(p['history'][-1]['elapsed'],q['history'][-1]['elapsed'])
            def latest(j,t):
                return next((h for h in reversed(j['history']) if h['elapsed']<=t),{})
            l,r=latest(p,cap),latest(q,cap)
            target=C['target_nats'] if stage in ('serial','confirm','tree_sparse','timing') else q['loss']
            comparisons.append(dict(stage=stage,width=d,mode=m,x=x,seed=p['seed'],
                ceiling512=max(p['vram'],q['vram'])<=512*2**20,
                fits430=p['vram']<=430*2**20,dense430=q['vram']<=430*2**20,
                seconds=p['seconds'],dense_seconds=q['seconds'],equal_token_delta=p['loss']-q['loss'],
                relative=p['loss']/q['loss']-1,tier=tier(p['loss']/q['loss']-1),
                ppl_ratio=math.exp(p['loss']-q['loss']),target=target,
                hit=hit(p,target),dense_hit=hit(q,target),sustain3=sustained(p),dense_sustain3=sustained(q),
                budget=cap,wall_loss=l.get('loss'),dense_wall_loss=r.get('loss'),
                step=l.get('step'),dense_step=r.get('step'),idle=cap-l.get('elapsed',0),
                dense_idle=cap-r.get('elapsed',0),four_s=latest(p,4).get('loss'),dense_four_s=latest(q,4).get('loss')))
    for stage,entries in by(cells,['stage']).items():
        for obj in ['seconds','gflops']:
            if obj=='gflops' and stage[0] in ('screen','repeat','normalize'):
                for v in entries: v['pareto_'+obj]=''
                continue
            for v,flag in zip(entries,nondom(entries,['loss',obj])): v['pareto_'+obj]=flag
        fields=['loss','seconds','peak_mib']+(['gflops'] if entries[0]['gflops']!='' else [])
        for v,flag in zip(entries,nondom(entries,fields)): v['pareto_all']=flag
    out('summary',cells)
    out('paired',comparisons)
    return cells,comparisons,raw

def fit(cells,raw):
    # Fit the constrained law on dense total time. Estimate extra overhead as
    # the measured difference in non-step cost vs dense, never as a free residual.
    selected=[a for a in cells if a['stage']=='serial' and a['mode'] in ['direct','dense']]
    selected=sorted(selected,key=lambda a:(a['width'],a['x']))
    n,x,t,over=np.array([[a['params'],a['x'],a['seconds'],a['setup']+a['validation']+a['merge']]
                         for a in selected]).T
    dense=x==1
    def slope(y):
        return np.polyfit(np.log(n[dense]),np.log(y[dense]),1)
    p,b=slope(t)
    law=np.exp(b)*n**p/x**(p-1)
    extra=over-np.repeat(over[dense],len(X))
    design=np.column_stack([np.ones(len(t)),np.log(n),np.log(x)])
    abc=np.linalg.lstsq(design,np.log(t),rcond=None)[0]
    perf=np.column_stack([np.ones(len(t)),n/1e6,n/x/1e6,x])
    weights=np.linalg.lstsq(perf,t,rcond=None)[0]
    pred=dict(ideal=law,overhead=law+extra,loglinear=np.exp(design@abc),shared=perf@weights)
    dense_times=np.array([[raw['serial',d,s,'dense',1]['seconds'] for s in C['explore']] for d in C['widths']])
    boot=[slope(np.repeat(dense_times[:,idx].mean(1),len(X)))[0]
          for idx in itertools.product(range(3),repeat=3)]
    fits=dict(dense_p=p,dense_a=np.exp(b),paired_bootstrap=np.quantile(boot,[.025,.975]).tolist(),
             loglinear=abc.tolist(),shared=weights.tolist(),rmse={k:np.mean((t-v)**2)**.5 for k,v in pred.items()})
    (R/'fits.json').write_text(json.dumps(fits,indent=2))
    out('residuals',[dict(params=int(n[i]),x=int(x[i]),time=t[i],overhead_delta=extra[i],
        **{k+'_pred':v[i] for k,v in pred.items()},**{k+'_res':t[i]-v[i] for k,v in pred.items()})
          for i in range(len(t))])

def quality(rows):
    tab=[]
    for (mode,),a in sorted(by(rows,['mode']).items()):
        tab.append(dict(mode=mode,loss=mean(a,'loss'),delta=mean(a,'loss')-4.416547179222107,
                 relative_loss=mean(a,'loss')/4.416547179222107-1,perplexity_ratio=mean(a,'ratio'),
                 relative_weight=mean(a,'relative'),top1=mean(a,'agreement'),kl=mean(a,'kl'),
                 bytes=mean(a,'bytes'),time=mean(a,'seconds'),passed=sum(j['passes'] for j in a)))
    out('recovery_summary',tab)

if __name__=='__main__':
    cells,comparisons,raw=results()
    fit(cells,raw)
    quality(read('recovery'))
