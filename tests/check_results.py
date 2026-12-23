"""Validate all expected cells, invariants and matching budgets."""
import json,math
from pathlib import Path
def read(k):
    return json.loads(Path('results',k+'.json').read_text())
r = read('resurrection')
assert len(r)==len(set((j['method'],j['x']) for j in r))==55
assert len(read('skips'))==4
for row in r:
    assert abs(math.exp(row['delta'])-row['ratio'])<1e-10
    if row['method'].startswith('exact'):
        assert row['bitwise'] and row['max_logit']==0 and row['agreement']==1
        assert sum(row['sizes'])+row['shared']==124439808
    if 'relative_by_cycle' in row and row['relative_by_cycle']:
        err = row['relative_by_cycle']
        assert abs(err[-1]-row['relative'])<1e-6
        assert err[-1]<=err[0]+1e-6
p = read('pretraining')
assert len(p)==69 and not any('failure' in j for j in p)
keys = {(a['method'],a['x'],a['seed'],a['budget'],a['width']) for a in p}
assert len(keys)==69
for a in p:
    dense = next(j for j in p if j['method']=='dense' and
                 all(j[k]==a[k] for k in ('seed','budget','width')))
    assert dense['tokens']==a['tokens'] and dense['params']==a['params']
    assert a['val_loss']==a['history'][-1]['loss']
    assert a['seconds']>=a['merge']+a['evaluation']+a['setup']
print('Verified all 55 reconstruction rows and 69 training trials.')
extras = read('controls')
assert len(extras)==63 and not any('failure' in j for j in extras)
fixed = [a for a in p+extras if a['budget']=='fixed']
for width in (144,320,448,720):
    for seed in (17,37,73):
        rows = [a for a in fixed if a['width']==width and a['seed']==seed]
        assert len(rows)==len(set((a['method'],a['x']) for a in rows))==9
        assert len(set(a['params'] for a in rows))==1
        assert all(a['tokens']==6144 and math.isfinite(a['val_loss']) for a in rows)
ext = read('extension')
assert len(ext)==6
for a in ext:
    assert a['hit']==next((h for h in a['history'] if h['loss']<=a['target']),None)
    assert a['target']==next(j['val_loss'] for j in p if j['method']=='dense' and
                             j['seed']==a['seed'] and j['steps']==100)
print('Verified all 63 supplemental controls and six extended trials.')
