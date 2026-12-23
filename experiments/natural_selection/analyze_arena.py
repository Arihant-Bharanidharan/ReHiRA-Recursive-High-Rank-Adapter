import json,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[2]/'results/colosseum'
def main():
 d=json.loads((R/'common_arena_generations_2_3.json').read_text()); groups={}
 for r in d['rows']: groups.setdefault(r['candidate'],[]).append(r)
 rows=[]
 for k,v in groups.items(): rows.append({'candidate':k,'runs':len(v),'mean_validation_loss':statistics.mean(z['validation_loss'] for z in v),'mean_seconds':statistics.mean(z['seconds'] for z in v),'mean_analytical_flops':statistics.mean(z['analytical_forward_backward_flops'] for z in v),'mean_update_effective_rank':statistics.mean(z['update_effective_rank'] for z in v),'mean_coverage':statistics.mean(z['cumulative_parameter_coverage'] for z in v),'profiler_calls_per_run':sum(e['calls'] for e in v[0]['profiler_events'])})
 (R/'common_arena_summary.json').write_text(json.dumps({'baseline_comparison':'NOT_AVAILABLE','rows':rows},indent=2),encoding='utf8')
 print('summarized',len(rows),'operators')
if __name__=='__main__':main()
