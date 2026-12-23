"""Post-hoc host-load sensitivity check. Repeated seeds are not extra independent evidence."""
from serial import *
from analysis import read
import psutil

if __name__=='__main__':
    data=corpus('test')
    run(data,3,144,1,'dense',8)
    source={(a['seed'],a['x']):a for a in read('confirm')}
    done=set()
    if (R/'timing.jsonl').exists():
        done={(r['seed'],r['x']) for r in read('timing')}
    for i,s in enumerate(C['confirm']):
        for x in [(1,8),(8,1)][i%2]:
            if (s,x) in done: continue
            psutil.cpu_percent(None)
            row=run(data,s,720,x,'dense' if x==1 else 'direct',96)
            row['cpu_percent']=psutil.cpu_percent(None)
            ref=source[s,x]
            row['max_loss_diff']=max(abs(a['loss']-b['loss']) for a,b in zip(row['history'],ref['history']))
            row['job']=[s,x]
            record('timing',row)
            print(s,x,row['seconds'],row['cpu_percent'],row['max_loss_diff'],flush=True)
