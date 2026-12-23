"""Create Phase V tournament ledger, reports and Pareto figure."""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results'/'natural_selection'; RES=ROOT/'research'
DESCRIPTIONS={
 'nonoverlap_square':'balanced non-overlapping hidden blocks','overlap_square':'normalized overlapping hidden blocks','recursive_square':'two-level block schedule','adaptive_geometry':'unequal blocks selected by magnitude','hessian_guided':'curvature-proxy block selection','gradient_correlation':'gradient-correlation block selection','cached_boundary':'stale parent boundary cache','synthetic_boundary':'surrogate boundary update','adaptive_interaction':'two active blocks chosen by magnitude','periodic_reconciliation':'local updates with periodic dense reconciliation','consensus_optimization':'all local proposals integrated into one parent','recursive_hadamard':'Hadamard residual correction at reconciliation','additive_multiplicative':'additive plus multiplicative residual integration','dynamic_sparse_dense':'masked updates with dense parent state','hardware_aware':'packed active block scheduling'}

def main():
 d=json.loads((OUT/'TOURNAMENT.json').read_text()); summ=d['screen_summary']; ledger=[]
 for r in summ:
  ledger.append({'candidate':r['candidate'],'description':DESCRIPTIONS[r['candidate']],'screen_status':r['status'],'mean_relative_degradation':r['relative_degradation'],'mean_equal_token_speedup':r['mean_equal_token_speedup'],'mean_flop_fraction':r['mean_flop_fraction'],'classification':'SCREEN_PASS' if r['status']=='PASS' else 'ALTERNATIVE_FAILURE','reason':r['reason']})
 (OUT/'CANDIDATE_LEDGER.json').write_text(json.dumps(ledger,indent=2),encoding='utf8')
 d2=json.loads((ROOT/'results/natural_selection_ii/SECOND_GENERATION.json').read_text())
 combined=[{'generation':1,**r} for r in ledger]+[{'generation':2,'candidate':r['candidate'],'status':r['status'],'relative_degradation':r['mean_degradation'],'mean_flop_fraction':r['flops_relative']} for r in d2['summary']]
 (ROOT/'results/natural_selection_ii/COMBINED_30_LEADERBOARD.json').write_text(json.dumps({'leaderboard':combined,'incumbent':'phase2_core','champion':'phase2_core'},indent=2),encoding='utf8')
 with (OUT/'screening_summary.csv').open('w',encoding='utf8') as f:
  f.write('candidate,status,relative_degradation,mean_equal_token_speedup,mean_flop_fraction\n')
  for r in summ:f.write(f"{r['candidate']},{r['status']},{r['relative_degradation']},{r['mean_equal_token_speedup']},{r['mean_flop_fraction']}\n")
 fig,ax=plt.subplots(figsize=(7,5));
 for r in summ:
  ax.scatter(r['mean_flop_fraction'],r['relative_degradation']*100,c=('tab:green' if r['status']=='PASS' else 'tab:red'),s=55)
  ax.annotate(r['candidate'].replace('_',' '),(r['mean_flop_fraction'],r['relative_degradation']*100),fontsize=6)
 ax.axhline(20,color='k',ls='--',lw=.8); ax.set(xlabel='estimated FLOP fraction vs dense',ylabel='relative validation degradation (%)',title='Natural Selection screening'); fig.tight_layout(); fig.savefig(OUT/'pareto.png',dpi=180)
 print(json.dumps({'ledger':len(ledger),'finalists':d['finalists'],'champion':d['champion']},indent=2))
if __name__=='__main__':main()
