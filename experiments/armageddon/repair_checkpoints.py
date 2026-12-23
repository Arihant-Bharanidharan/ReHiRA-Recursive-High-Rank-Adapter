"""Recreate code checkpoints after dataset names collided in the initial run."""
from transfer import *
def main():
    os.environ.pop('REHIRA_CHECKPOINT_PREFIX',None)
    data=old.corpus('test')
    result=[]
    for oldrow in rows('confirm_test'):
        if 'file' not in oldrow:continue
        job=oldrow['job']
        s,parent,x,arch,n,mode,fan=job
        resultrow=run_variant(data,s,parent,x,arch,n,mode,fan,True,32)
        result.append(dict(job=job,file=resultrow['file'],expected=oldrow['sha256'],
              actual=resultrow['sha256'],matches=resultrow['sha256']==oldrow['sha256'],
              loss_difference=resultrow['loss']-oldrow['loss'],seconds=resultrow['seconds']))
        (R/'checkpoint_repair.json').write_text(json.dumps(result,indent=2))
        print(result[-1],flush=True)
    assert all(a['matches'] for a in result)
    for a in json.loads((R/'verse_checkpoint_map.json').read_text()):
        assert digest(R/'checkpoints'/a['file'])==a['sha256']
if __name__=='__main__':
    with torch.cuda.stream(torch.cuda.Stream()):main()
