"""Held-out extended pilot. Paired seeds, integrated predictor, full timing."""
from transfer import *
def main():
    for dataset in ('test','verse'):
        os.environ['REHIRA_CHECKPOINT_PREFIX']=dataset+'_'
        data=old.corpus(dataset)
        jobs=[(s,512,x,'attn',256,m,1) for s in C['confirm'] for x,m in
             ((1,'local'),(2,'local'),(8,'local'),(8,'trunk_lr'))]
        jobs += [(s,360,1,'attn',256,'local',1) for s in C['confirm']]
        random.Random(321).shuffle(jobs)
        run_jobs('confirm_'+dataset,jobs,lambda *a:run_variant(data,*a,save=a[0]==101,period=32))
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
