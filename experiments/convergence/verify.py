"""Audit Phase I preservation and Phase II integrity from the repository root."""
import hashlib,ast,zipfile
from analysis import *
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    original=Path('../REHiRA-MX450.zip')
    if original.exists():
        with zipfile.ZipFile(original) as z:
            for name in z.namelist():
                rel=Path(name).relative_to('REHiRA')
                now=rel.read_bytes()
                before=z.read(name)
                if rel.as_posix() in ('README.md','MILESTONES.md','research/REPORT.md','research/math.md'):
                    assert before in now,rel
                else: assert now==before,rel
        print('Original file contents verified against Phase I archive')
    for p in Path('experiments/convergence').glob('*.py'):
        ast.parse(p.read_text(encoding='utf8'))
    for stage,n in dict(screen=51,pilot=27,scale=81,sparse=30,confirm=10,repeat=20,recovery=21,
                        normalize=12,tree_sparse=15,timing=10).items():
        rows=read(stage)
        assert len(rows)==len(set(tuple(a['job']) for a in rows))==n
        for a in rows:
            assert math.isfinite(a['loss'])
            if stage=='recovery':
                assert abs(math.exp(a['loss']-4.416547179222107)-a['ratio'])<1e-5
                continue
            if 'checkpoint' in a:
                assert digest(R/'checkpoints'/(a['checkpoint']+'.safetensors'))==a['sha256']
            assert a['seconds']>=a['setup']+a['validation']+a['merge']-1e-7
            assert a['history'][-1]['loss']==a['loss']
            if stage in ('sparse','tree_sparse') and a['mode']!='dense': assert a['ffn_masked']==16*320**2
            if stage in ('scale','pilot','confirm'):
                assert a['history'][-1]['flops']==a['estimated_flops']
                assert a['steps']>=a['x']
    assert len(json.loads((R/'diagnostics.json').read_text()))==18
    assert len(json.loads((R/'first_steps.json').read_text()))==6
    cells,pairs,raw=results()
    assert len(raw)==256 and len(pairs)==256
    assert sum(j['stage']=='serial' for j in cells)==46
    ext=read('overlap_extension')
    assert len(ext)==len(set(tuple(a['job']) for a in ext))==10
    for a in ext:
        ref=raw['repeat',144,a['seed'],a['mode'],a['x']]
        assert abs(a['history'][2]['loss']-ref['loss'])<1e-5
    print('266 language-model trials, 21 recovery trials, 24 diagnostics and all checkpoint hashes verified')
if __name__=='__main__':main()
