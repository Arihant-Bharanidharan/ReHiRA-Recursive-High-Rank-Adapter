"""Post-hoc time-to-exact-loss test for the four-branch overlap candidate."""
from screen import *
from analysis import read,out

def main():
    data=corpus('verse')
    run(data,7,'dense',8)
    session('overlap_extension',[(s,m,24 if m=='dense' else 48)
        for s in C['confirm'] for m in ('dense','overlap')],lambda *args:run(data,*args))
    a=read('overlap_extension')
    targets={r['seed']:r['loss'] for r in read('repeat') if r['mode']=='dense'}
    rows=[]
    for s in C['confirm']:
        row=dict(seed=s,target=targets[s])
        for m in ('dense','overlap'):
            trial=next(r for r in a if r['seed']==s and r['mode']==m)
            hit=next((h for h in trial['history'] if h['loss']<=targets[s]),{})
            row.update({m+'_seconds':hit.get('elapsed'),m+'_step':hit.get('step'),
                        m+'_end':trial['loss'],m+'_full_s':trial['seconds']})
        rows.append(row)
    out('overlap_crossings',rows)

if __name__=='__main__': main()
