"""Render the nine requested views and a paired qualification chart."""
from analysis import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
navy='#142F48'
green='#00786E'
orange='#B55330'
gold='#AF7D16'
blue='#506DAB'
gray='#52687B'
palette=[gray,blue,gold,green,orange]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'axes.labelcolor':navy,
 'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A9B7C6',
 'xtick.color':gray,'ytick.color':gray,'axes.titleweight':'bold'})

def base(a,title,y,x):
    a.set_title(title,loc='left',pad=13,fontsize=12)
    a.set_ylabel(y);a.set_xlabel(x)
    a.grid(axis='y',alpha=.22);a.set_axisbelow(True)
    if x=='Fragments (X)':
        a.set_xscale('log',base=2)
        a.set_xticks(X,labels=X)
def plot():
    cells,pairs,raw=results()
    diag=json.loads((R/'diagnostics.json').read_text())
    fig,axes=plt.subplots(3,3,figsize=(17,13.5))
    fig.subplots_adjust(left=.067,bottom=.087,right=.974,top=.87,wspace=.29,hspace=.58)
    a=axes.ravel()
    fig.text(.065,.947,'Operation CONVERGENCE    /    Performance on the GeForce MX450',size=21,weight='bold')
    fig.text(.065,.912,'Serial Transformer on Python source    •    8,192 training bytes per sweep point    •    Three seeds per mean    •    Confirmation uses five new seeds and separate files',size=11,color=gray)
    for j,(title,y) in enumerate([('Loss after 32 steps','Validation nats / byte'),('Total wall time','Seconds'),
                           ('Peak allocated VRAM','MiB')]):
        base(a[j],title,y,'Fragments (X)')
    for d,col in zip(C['widths'],palette):
        rows=sorted([u for u in cells if u['stage']=='serial' and u['mode'] in ['dense','direct'] and u['width']==d],
                    key=lambda u:u['x'])
        for k,key in enumerate(['loss','seconds','peak_mib']):
            a[k].plot(X,[u[key] for u in rows],'.-',lw=1.8,ms=9,color=col,label=f"{rows[0]['params']/1e6:.1f}M")
    a[2].legend(ncol=3,fontsize=8,frameon=True,framealpha=.95,loc='upper right',bbox_to_anchor=(1,.85))
    for k,(title,y) in enumerate([('Held-out loss · 25M','Nats / byte'),('Held-out perplexity · 25M','Perplexity')],3):
        base(a[k],title,y,'Elapsed seconds')
        for name,x,col in [('dense',1,navy),('direct',8,green)]:
            h=[raw['confirm',720,s,name,x]['history'] for s in C['confirm']]
            times=np.array([[j['elapsed'] for j in v] for v in h])
            losses=np.array([[j['loss'] for j in v] for v in h])
            if k==4:losses=np.exp(losses)
            a[k].plot(times.mean(0),losses.mean(0),'.-',color=col,lw=1.8,label='Dense' if x==1 else 'Direct X = 8')
            a[k].fill_between(times.mean(0),losses.min(0),losses.max(0),alpha=.10,color=col)
        a[k].legend(frameon=False,fontsize=8)
    base(a[5],'Local and global gradients · 1M','Mean gradient cosine','Fragments (X)')
    for key,col,label in [('cos',green,'Active FFN'),('shared_cos',navy,'Shared attention'),('peer_cos',orange,'Attention, two fragments')]:
        a[5].plot(X,[mean([r for r in diag if r['x']==x],key) if x!=1 or key!='peer_cos' else np.nan for x in X],'.-',color=col,label=label)
    a[5].legend(frameon=False,fontsize=8)
    base(a[6],'Merge time · four-branch screen','', 'Milliseconds per run')
    modes=['private','moments','recursive','hybrid','rank','tree']
    vals=[1000*next(r['merge'] for r in cells if r['mode']==m and r['stage']=='screen') for m in modes]
    a[6].barh(['Private','Moments','Recursive','Hybrid','Adaptive rank','Tree'],vals,color=[blue,blue,green,green,green,blue])
    a[6].invert_yaxis()
    base(a[7],'Sparse FFNs · 5M','Validation nats / byte','Elapsed seconds')
    for i,(name,tag) in enumerate([('direct','Dense FFN'),('compact','Packed'),('static','Masked'),('rigl','RigL'),('react','R'),('magnitude','Magnitude')]):
        row=next(u for u in cells if u['stage']=='serial' and u['mode']==name and u['width']==320 and u['x']==2)
        a[7].scatter(row['seconds'],row['loss'],color=(palette+[navy])[i],label=tag,s=55,marker=['o','s','^','D','X','*'][i])
    a[7].margins(y=.33);a[7].legend(loc='best',fontsize=7.5,framealpha=.85,ncol=2)
    base(a[8],'All serial sweep variants','Validation nats / byte','Estimated matrix GFLOPs (log scale)')
    a[8].set_xscale('log')
    rows=sorted([j for j in cells if j['stage']=='serial'],key=lambda r:r['gflops'])
    for name,test,col in [('Other points',False,gray),('Pareto frontier',True,orange)]:
        rr=[j for j in rows if j['pareto_gflops']==test]
        a[8].plot([j['gflops'] for j in rr],[j['loss'] for j in rr],'o-' if test else 'o',ms=4.5,color=col,label=name,alpha=.9)
    a[8].legend(frameon=False,fontsize=8)
    fig.text(.066,.023,'Shading shows the range across seeds. Timing includes setup, integration and validation. The merge panel uses Tiny Shakespeare. Estimated operations exclude optimizer and mask maintenance.',size=9.5,color=gray)
    fig.savefig(R/'convergence.png',dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,5.1))
    fig.subplots_adjust(left=.095,right=.97,bottom=.20,top=.69,wspace=.34)
    fig.text(.055,.9,'25M Transformer   /   Five new seeds on held-out Python files',fontsize=17,weight='bold')
    fig.text(.055,.823,'Measured seconds include setup and full validation. A miss means the target was never observed by step 96.',color=gray)
    rows=sorted([j for j in pairs if j['stage']=='confirm' and j['x']==8],key=lambda r:r['seed'])
    for k,(label,l,r) in enumerate([('Equal budget · 24,576 bytes','dense_seconds','seconds'),('First loss ≤ 3.0 nats / byte','dense_hit','hit')]):
        aa=ax[k]
        base(aa,label,'','Elapsed seconds')
        aa.set_yticks(np.arange(5),[str(j['seed']) for j in rows])
        aa.set_ylim(4.6,-.6)
        for idx,row in enumerate(rows):
            if row[l] and row[r]: aa.plot([row[l],row[r]],[idx,idx],lw=2,color='#9EB0BD')
            for key,col,dy,tag in [(l,navy,-.07,'Dense'),(r,green,.07,'Direct X = 8')]:
                if row[key] is not None:
                    aa.scatter(row[key],idx+dy,color=col,s=45,zorder=3)
                else: aa.text(.98,idx+dy,'miss',ha='right',color=col,transform=aa.get_yaxis_transform())
        aa.set_xlim(left=0)
    fig.text(.08,.045,'●   Dense',color=navy,weight='bold')
    fig.text(.21,.045,'●   Direct X = 8',color=green,weight='bold')
    fig.text(.47,.045,'Each row is one paired seed. Checks occur every eight steps.',color=gray)
    fig.savefig(R/'paired.png',dpi=150)
if __name__=='__main__':plot()
