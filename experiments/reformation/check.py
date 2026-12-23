"""Phase IV invariant checks."""
from __future__ import annotations
import ast, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results'/'reformation'

def main():
    for p in (ROOT/'experiments/reformation').glob('*.py'):
        ast.parse(p.read_text(encoding='utf8'))
    audit=json.loads((OUT/'restoration_audit.json').read_text())
    assert audit['archive']['qualified']
    assert audit['audit']['phase_ii_primary']['inference_ensemble'] is False
    assert audit['audit']['phase_iii_deviation']['inference_ensemble'] is True
    manifest=json.loads((OUT/'decomposition_manifest.json').read_text())
    assert manifest['coverage']==manifest['parameter_count']
    assert manifest['overlap_parameters']==0
    r=json.loads((OUT/'resurrection_II.json').read_text())
    assert all(a['state_digest_equal'] for a in r if a['gate']=='R0')
    assert next(a for a in r if a['gate']=='R8')['single_model']
    stages=json.loads((OUT/'controlled_stages.json').read_text())
    assert len(stages)==6 and all(a['relative_update_error'] < 1e-5 for a in stages)
    q=json.loads((OUT/'quadratic_recovery.json').read_text())
    assert all(a['architecture_preserved'] and a['single_parent_inference'] and not a['ensemble'] for a in q['rows'])
    assert all(a['flop_speedup']==1.0 for a in q['rows'])
    sq=json.loads((OUT/'square_fragmentation.json').read_text())
    assert all(a['coverage_full_grid'] and a['single_parent_reconstruction'] and not a['ensemble'] for a in sq['rows'])
    hr=json.loads((OUT/'high_rank_qualification.json').read_text())
    assert len(hr['rows'])==6
    print('Phase IV invariant checks passed')

if __name__=='__main__': main()
