"""Paired endpoint and matched-loss analysis with censored misses."""
from lab import *
import csv
def main():
    output=[]
    for dataset in ('test','verse'):
        data=rows('confirm_'+dataset)
        for seed in C['confirm']:
            group=[a for a in data if a['seed']==seed]
            if len(group)!=5:continue
            ref=next(a for a in group if a['parent']==512 and a['x']==1)
            for a in group:
                target=ref['loss']
                match=next((h for h in a['history'] if h['loss']<=target),None)
                target3=next((h for h in a['history'] if h['loss']<=C['targets']['code' if dataset=='test' else 'verse']),None)
                output.append(dict(dataset=dataset,seed=seed,parent=a['parent'],x=a['x'],mode=a['mode'],
                    seconds=a['seconds'],loss=a['loss'],delta=a['loss']-target,relative=a['loss']/target-1,
                    ppl_ratio=math.exp(a['loss']-target),accuracy=a['accuracy'],completion=a['completion'],
                    match_s=match['elapsed'] if match else '',match_step=match['step'] if match else '',
                    fixed_s=target3['elapsed'] if target3 else '',vram=a['vram']/2**20,flops=a['flops']))
    if output:
        with (R/'paired.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=output[0].keys());w.writeheader();w.writerows(output)
    for dataset in ('test','verse'):
        for name in [(512,1,'local'),(512,2,'local'),(512,8,'local'),(512,8,'trunk_lr'),(360,1,'local')]:
            group=[a for a in output if a['dataset']==dataset and (a['parent'],a['x'],a['mode'])==name]
            if len(group)!=5:continue
            delta=np.array([a['relative'] for a in group]);half=2.776445*delta.std(ddof=1)/math.sqrt(5)
            hits=[a['match_s'] for a in group if a['match_s']!='']
            print(dataset,name,'loss',np.mean([a['loss'] for a in group]),'rel',delta.mean(),
                  'CI',delta.mean()-half,delta.mean()+half,'seconds',np.mean([a['seconds'] for a in group]),
                  'hit',len(hits),'hit_time',np.mean(hits) if hits else None,flush=True)
if __name__=='__main__':main()
