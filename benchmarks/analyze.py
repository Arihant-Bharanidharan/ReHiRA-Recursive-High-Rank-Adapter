"""Regenerate summary tables and nine pilot panels from immutable per-trial measurements."""
import json,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rehira import OUT,save

def read(name):
    return json.loads((OUT/(name+'.json')).read_text())
def table(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def mean(items,key):
    return float(np.mean([a[key] for a in items]))

def main():
    r,p = read('resurrection'),read('pretraining')
    p.extend(read('controls'))
    ref = read('reference')
    ops = {(a['method'],a['x'],a['width']):a for a in read('operator_counts')}
    groups = defaultdict(list)
    for a in p:
        if 'failure' in a: continue
        op = ops[a['method'],a['x'],a['width']]
        a['counted'] = op['step']*a['steps']+op['validation']*len(a['history'])
        groups[a['budget'],a['width'],a['method'],a['x']].append(a)
    compact = []
    for key,items in sorted(groups.items()):
        budget,d,name,x = key
        dense = {a['seed']:a for a in groups[budget,d,'dense',1]}
        delta = [a['val_loss']-dense[a['seed']]['val_loss'] for a in items]
        matched = [next((h['elapsed'] for h in a['history'] if h['loss']<=dense[a['seed']]['val_loss']),None)
                   for a in items]
        half = 4.302653*float(np.std(delta,ddof=1))/np.sqrt(3)
        compact.append(dict(budget=budget,width=d,params=items[0]['params'],method=name,x=x,
            seeds=len(items),tokens=items[0]['tokens'],loss=mean(items,'val_loss'),delta=float(np.mean(delta)),
            low=np.mean(delta)-half,high=np.mean(delta)+half,
            seconds=mean(items,'seconds'),time_sd=float(np.std([a['seconds'] for a in items],ddof=1)),
            throughput=mean(items,'throughput'),merge=mean(items,'merge'),evaluation=mean(items,'evaluation'),
            peak_mib=max(a['vram'] for a in items)/2**20,operator_gflop=mean(items,'counted')/1e9,
            hits=sum(v is not None for v in matched),
            hit_time_s=float(np.mean(matched)) if None not in matched else 'censored'))
    table('training_summary',compact)
    table('reconstruction_summary',[{k:a.get(k) for k in ['method','x','relative','max_abs','loss',
           'ppl','ratio','agreement','kl','cosine','effective','stable','entries','bytes','reconstruct_s',
           'latency_ms','vram','passes']} for a in r])
    fits = []
    def select(**kw):
        return [a for a in compact if all(a[k]==v for k,v in kw.items())]
    for budget in ['fixed','proportional']:
        for name in ['dense','rehira']:
            x = 1 if name=='dense' else 2
            rows = select(budget=budget,method=name,x=x)
            u,v = np.log([[a['params'],a['seconds']] for a in rows]).T
            co,cov = np.polyfit(u,v,1,cov=True)
            radius = 4.302653*np.sqrt(cov[0,0])
            fits.append(dict(budget=budget,method=name,p=co[0],low=co[0]-radius,high=co[0]+radius,
                          log_residuals=(v-np.polyval(co,u)).tolist()))
    save('scaling.json',fits)
    navy,teal,red,gray,gold = '#162E48','#007D78','#B24337','#687786','#B17B21'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelcolor':navy,
        'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A9B7C6',
        'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold'})
    fig,axes = plt.subplots(3,3,figsize=(16,12))
    fig.subplots_adjust(left=.069,bottom=.095,right=.975,top=.873,wspace=.27,hspace=.54)
    fig.text(.07,.95,'REHiRA   /   Reconstruction and training on the MX450',fontsize=21,weight='bold')
    fig.text(.07,.916,'GPT-2 Small   •   1,024 next-token predictions                       Byte-level pilot   •   3 seeds per point   •   lower loss is better',fontsize=11,color=gray)
    ax = axes.flatten()
    labels = [('GPT-2 weight error','relative Frobenius error (%)'),('GPT-2 perplexity','perplexity'),
              ('Update rank · first attention output','effective rank (maximum 768)'),
              ('Encoding and reconstruction','seconds'),('Training quality · 1.09M','validation nats / byte'),
              ('Training cost · 1.09M','end-to-end seconds'),('Fixed budget · 6,144 bytes','seconds'),
              ('Learning curves · 1.09M','validation nats / byte'),('Quality and compute · 1.09M','validation nats / byte')]
    for i,(a,(title,y)) in enumerate(zip(ax,labels)):
        a.set_title(title,loc='left',pad=10,fontsize=12)
        a.set_ylabel(y)
        a.grid(axis='y',alpha=.22)
        a.set_axisbelow(True)
        if i<6:
            ticks = [1,2,4,8,16,32] if i<4 else [1,2,4]
            a.set_xscale('log',base=2)
            a.set_xticks(ticks,labels=ticks)
            a.set_xlabel('fragment count X')
    for name,color,tag in [('int8',gray,'INT8'),('add',gold,'Additive'),('recursive',teal,'Recursive'),('exact_tensor',navy,'Exact')]:
        rows = [j for j in r if j['method']==name]
        for i,(field,scale) in enumerate([('relative',100),('ppl',1),('effective',1),('reconstruct_s',1)]):
            if field not in rows[0]: continue
            ax[i].plot([a['x'] for a in rows],[scale*a[field] for a in rows],'.-',label=tag,color=color,lw=1.9,ms=8)
    ax[0].legend(ncol=2,frameon=False,fontsize=8)
    ax[2].legend(frameon=False)
    colors = dict(dense=navy,rehira=teal,direct=gold,recursive=teal)
    for name,first,tag in [('direct','dense','Full rank'),('rehira','recursive','Recursive HiRA')]:
        rows = select(method=first,budget='fixed',width=144)+select(method=name,budget='fixed',width=144)
        for i,field in [(4,'loss'),(5,'seconds')]:
            ax[i].plot([1,2,4],[a[field] for a in rows],'.-',ms=10,color=colors[name],label=tag)
    ax[4].legend(frameon=False,fontsize=8)
    for name,x,tag in [('dense',1,'Dense'),('rehira',2,'REHiRA 2'),('rehira',4,'REHiRA 4'),('direct',2,'Direct 2')]:
        items = groups['fixed',144,name,x]
        ts = np.mean([[a['elapsed'] for a in b['history']] for b in items],0)
        vs = np.mean([[a['loss'] for a in b['history']] for b in items],0)
        ax[7].plot(ts/3600,vs,'.--' if x==4 else '.-',label=tag,color=colors[name],ms=9)
        if x!=4 and name!='direct':
            points = select(method=name,x=x,budget='fixed')
            ax[6].plot([a['params']/1e6 for a in points],[a['seconds'] for a in points],'.-',color=colors[name],label=tag,ms=10)
    ax[6].set_xlabel('parameters (millions)')
    ax[6].legend(frameon=False)
    ax[7].legend(frameon=False,fontsize=8,ncol=2)
    ax[7].set_xlabel('GPU allocation time (hours)')
    best = float('inf')
    frontier = []
    points = sorted(select(budget='fixed',width=144),key=lambda a:a['operator_gflop'])
    for a in points:
        if a['loss']<best:
            frontier.append([a['operator_gflop'],a['loss']])
            best = a['loss']
        ax[8].scatter(a['operator_gflop'],a['loss'],color=colors.get(a['method'],gray),s=40,zorder=3)
    ax[8].plot(*np.array(frontier).T,color=red,lw=1.3,label='Pareto frontier')
    ax[8].legend(frameon=False)
    ax[8].set_xlabel('counted operator GFLOPs')
    fig.text(.07,.026,'Top row and middle-left panel use GPT-2. Training uses four parallel branches. Timings include integration and validation. Operator counts exclude untracked kernels.',color=gray,fontsize=9)
    fig.savefig(OUT/'curves.png',dpi=150)
if __name__=='__main__':
    main()
