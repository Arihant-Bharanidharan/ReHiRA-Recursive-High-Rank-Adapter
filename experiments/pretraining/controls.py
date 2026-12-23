"""Complete the comparison matrix at 5M, 10M and 25M. Separate timing session."""
import random
from run import cfg,trial,corpus,clock,torch
from rehira import OUT,save

if __name__=='__main__':
    assert (OUT/'phase1.json').exists()
    train,val = corpus()
    trials = [(s,d,x,m,'fixed',cfg['fixed_steps']) for s in cfg['seeds'] for d in cfg['widths'][1:]
              for m,x in [('lora',1),('relora',1),('hira',1),('recursive',1),
                          ('direct',2),('direct',4),('rehira',4)]]
    random.Random(54).shuffle(trials)
    trial(train,val,7,144,1,'dense','warmup',4)
    begin = clock()
    rows = []
    for job in trials:
        try:
            row = trial(train,val,*job)
            print(job,round(row['val_loss'],4),round(row['seconds'],3),flush=True)
        except torch.cuda.OutOfMemoryError:
            row = dict(failure='OOM',job=job)
            torch.cuda.empty_cache()
        rows.append(row)
        save('controls.json',rows)
    save('controls_time.json',dict(seconds=clock()-begin))
