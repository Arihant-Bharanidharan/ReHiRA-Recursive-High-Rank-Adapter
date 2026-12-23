"""Exploratory extension. Targets chosen after inspection of the original pilot."""
from run import cfg,trial,corpus,clock
from rehira import OUT,save
import json,random

def main():
    assert (OUT/'phase1.json').exists()
    original = json.loads((OUT/'pretraining.json').read_text())
    train,val = corpus()
    trial(train,val,7,144,1,'dense','warmup',4)
    # Both models receive a fresh run. Re-evaluate the reference every eight steps.
    # Dense original has a final check at 100 so retain its exact stopping schedule.
    runs = []
    for seed in cfg['seeds']:
        target = next(a['val_loss'] for a in original if a['seed']==seed
                      and a['steps']==100 and a['method']=='dense')
        pair = [('dense',1,100),('rehira',2,160)]
        if seed==37:
            pair.reverse()
        for method,x,n in pair:
            row = trial(train,val,seed,720,x,method,'extension',n)
            row['target'] = target
            row['hit'] = next((h for h in row['history'] if h['loss']<=target),None)
            runs.append(row)
            save('extension.json',runs)
            print(seed,method,target,row['hit'],row['val_loss'],row['seconds'],flush=True)

if __name__=='__main__':
    main()
