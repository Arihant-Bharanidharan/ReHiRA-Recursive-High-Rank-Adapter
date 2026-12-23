"""Display exact and relaxed first crossings without converting misses to wins."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import read,table,OUT

def main():
    rows = []
    ext = read('extension')
    for a in sorted(ext,key=lambda a:(a['seed'],a['method'])):
        relaxed = next((h for h in a['history'] if h['loss']<=a['target']+.02),None)
        rows.append(dict(seed=a['seed'],method=a['method'],target=a['target'],
            exact_s=a['hit']['elapsed'] if a['hit'] else 'miss',
            relaxed_s=relaxed['elapsed'] if relaxed else 'miss',
            relaxed_tokens=relaxed['tokens'] if relaxed else 'miss',
            loss=a['val_loss'],total_s=a['seconds']))
    table('targets',rows)
    dense,local = '#15334D','#00786D'
    fig,ax = plt.subplots(1,2,figsize=(12,4.8))
    fig.subplots_adjust(left=.093,right=.97,top=.68,bottom=.215,wspace=.32)
    fig.text(.055,.90,'25.34M parameters   /   Time to comparable validation loss',weight='bold',fontsize=17,color=dense)
    fig.text(.055,.819,'MX450   •   X = 2   •   Three paired seeds   •   All times include setup, training, integration and validation',color='#4A6479')
    for i,a in enumerate(ax):
        a.spines[['top','right','left']].set_visible(False)
        a.spines['bottom'].set_color('#A3AFBA')
        a.grid(axis='x',alpha=.2)
        a.set_xlim(0,19)
        a.set_xticks([0,4,8,12,16])
        a.set_xlabel('Elapsed seconds')
        a.tick_params(length=0,pad=6)
        a.set_axisbelow(True)
        labels = ['Dense','REHiRA'] if i==0 else ['Seed 17','Seed 37','Seed 73']
        a.set_yticks(range(len(labels)),labels)
        a.invert_yaxis()
    ax[0].set_title('Equal budget · 25,600 bytes',loc='left',color=dense,weight='bold',pad=16)
    p = read('pretraining')
    for i,m in enumerate(('dense','rehira')):
        r = [a for a in p if a['steps']==100 and a['method']==m]
        secs,loss = [np.mean([a[k] for a in r]) for k in ['seconds','val_loss']]
        ax[0].barh(i,secs,color=[dense,local][i],height=.58)
        ax[0].text(secs/2,i,f'{secs:.2f} s\n{loss:.3f} nats/byte',ha='center',va='center',color='white',weight='bold')
    ax[1].set_title('First time within 0.02 nats of target',loc='left',color=dense,weight='bold',pad=16)
    ax[1].set_ylim(2.55,-.55)
    for i in range(3):
        times = [a['relaxed_s'] for a in rows[i*2:i*2+2]]
        ax[1].plot(times,[i,i],color='#ADC3C4',lw=3)
        for j,sec in enumerate(times):
            ax[1].scatter(sec,i,s=90,c=[dense,local][j],zorder=3)
            ax[1].text(sec+(.53 if j else -.53),i,f'{sec:.2f}',color=[dense,local][j],
                       ha='left' if j else 'right',va='center',weight='bold')
    fig.text(.055,.046,'Left shows pilot means. Right uses fresh runs and each seed’s original dense endpoint. An exact match occurred in 1 of 3 REHiRA runs.',fontsize=9,color='#4A6479')
    fig.savefig(OUT/'targets.png',dpi=160)
if __name__=='__main__':
    main()
