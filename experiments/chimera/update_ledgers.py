"""Regenerate CHIMERA, ASYMPTOTE and SYNAPSE summary artifacts from raw rows."""
import csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];R=ROOT/'results'/'chimera';C=ROOT/'results'/'colosseum'
def jl(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def mean(a,k):return float(statistics.mean(x[k] for x in a))
def median(a,k):return float(statistics.median(x[k] for x in a))

def write_csv(path,rows,fields):
    fields=list(dict.fromkeys(fields+sorted({k for r in rows for k in r})))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    # SYNAPSE curves and paired capability frontier.
    syn=jl(R/'SYNAPSE_867K.jsonl');groups=defaultdict(list)
    for r in syn:groups[(r['task'],r['mode'])].append(r)
    curve=[];pareto=[]
    dense={(r['task'],r['seed']):r for r in syn if r['mode']=='dense_867k'}
    for (task,mode),a in sorted(groups.items()):
        acc=mean(a,'relational_answer_accuracy');loss=mean(a,'validation_lm_loss')
        sd=statistics.stdev(r['relational_answer_accuracy'] for r in a)
        tcrit=4.302653 if len(a)==3 else 2.776445
        curve.append({'task':task,'mode':mode,'parameters':a[0]['parameters'],'seeds':len(a),
          'answer_accuracy_mean':acc,'answer_accuracy_ci95_low':max(0,acc-tcrit*sd/math.sqrt(len(a))),
          'answer_accuracy_ci95_high':min(1,acc+tcrit*sd/math.sqrt(len(a))),
          'validation_loss_mean':loss,'perplexity_mean':mean(a,'validation_perplexity'),
          'median_seconds':median(a,'seconds'),'peak_allocated_mib_max':max(r['vram'] for r in a)/2**20,
          'heldout_examples':a[0]['heldout_examples'],'matched_capability_time':'not_established'})
        if mode!='dense_867k':
            for r in a:
                d=dense[(task,r['seed'])]
                pareto.append({'task':task,'candidate':mode,'seed':r['seed'],'parameters':r['parameters'],
                  'candidate_accuracy':r['relational_answer_accuracy'],'dense_accuracy':d['relational_answer_accuracy'],
                  'paired_accuracy_delta':r['relational_answer_accuracy']-d['relational_answer_accuracy'],
                  'candidate_loss':r['validation_lm_loss'],'dense_loss':d['validation_lm_loss'],
                  'candidate_seconds':r['seconds'],'dense_seconds':d['seconds'],
                  'equal_capability_acceleration':'not_reached_or_not_repeatable'})
    write_csv(R/'SYNAPSE_RELATIONAL_CURVES.csv',curve,list(curve[0]))
    write_csv(R/'SYNAPSE_RELATIONAL_PARETO.csv',pareto,list(pareto[0]))
    task_means={task:{mode:mean(v,'relational_answer_accuracy') for (t,mode),v in groups.items() if t==task}
        for task in sorted(set(t for t,_ in groups))}
    syn_summary={'stage':'867328 parameters only','tasks':list(task_means),'seeds':[17,37,73],
      'steps':48,'examples_per_job':192,'heldout_examples_per_task_seed':64,
      'mean_accuracy_by_mode':{m:float(statistics.mean(mean(v,'relational_answer_accuracy') for (t,mm),v in groups.items() if mm==m))
          for m in sorted(set(mm for _,mm in groups))},'task_means':task_means,
      'limitations':['Short 48-step screening budget','Answer accuracy is near chance on most tasks','No activation CKA or Hessian interaction measurements yet',
        'No 6.589M or 25.337M relational runs yet','Matched capability acceleration is not established']}
    dump(R/'SYNAPSE_SUMMARY.json',syn_summary)

    # Whole-model dense empirical time curves from existing 12-step matched-token rows.
    dgroups=defaultdict(list)
    for f in ('cuda_stage1_timing_sweep.jsonl','cuda_stage2_memory_sweep.jsonl','cuda_stage3_25m.jsonl'):
        for r in jl(C/f):
            if r.get('mode')=='dense':dgroups[(int(r['d']),int(r['params']))].append(float(r['seconds']))
    pts=sorted((d,statistics.median(ts),params) for (d,params),ts in dgroups.items())
    d=np.array([x[0] for x in pts],dtype=float);t=np.array([x[1] for x in pts],dtype=float)
    scaled=d/1000.;A=np.column_stack([scaled**3,scaled**2,scaled,np.ones_like(scaled)])
    coef=np.linalg.lstsq(A,t,rcond=None)[0];pred=A@coef
    r2=1-float(((t-pred)**2).sum()/((t-t.mean())**2).sum())
    p_all=float(np.polyfit(np.log(d),np.log(t),1)[0]);p_large=float(np.polyfit(np.log(d[-4:]),np.log(t[-4:]),1)[0])
    p_tail=float(np.polyfit(np.log(d[-2:]),np.log(t[-2:]),1)[0])

    matrix=jl(R/'ASYMPTOTE_MATRIX_SWEEP_v2.jsonl');matrix=[x for x in matrix if 'failure' not in x]
    mat_u={(x['n_matrix_dimension'],x['m_batch_rows'],x['X']):x for x in matrix}
    fixed=sorted([x for (n,m,xv),x in mat_u.items() if m==256 and xv==1],key=lambda x:x['n_matrix_dimension'])
    square=sorted([x for (n,m,xv),x in mat_u.items() if m==n and xv==1],key=lambda x:x['n_matrix_dimension'])
    pm_fixed=float(np.polyfit(np.log([x['n_matrix_dimension'] for x in fixed]),np.log([x['measured_compute_seconds_mean'] for x in fixed]),1)[0])
    pm_square=float(np.polyfit(np.log([x['n_matrix_dimension'] for x in square]),np.log([x['measured_compute_seconds_mean'] for x in square]),1)[0])
    pm_fixed_tail=float(np.polyfit(np.log([x['n_matrix_dimension'] for x in fixed[-3:]]),np.log([x['measured_compute_seconds_mean'] for x in fixed[-3:]]),1)[0])
    pm_square_tail=float(np.polyfit(np.log([x['n_matrix_dimension'] for x in square[-3:]]),np.log([x['measured_compute_seconds_mean'] for x in square[-3:]]),1)[0])

    scaling=[]
    direct_files=('cuda_stage1_timing_sweep.jsonl','cuda_stage2_memory_sweep.jsonl','cuda_stage3_25m.jsonl')
    raw=[]
    for f in direct_files:
        for r in jl(C/f):
            if r.get('mode') in ('dense','direct') and int(r.get('x',1)) in (1,2,4):raw.append(r)
    by=defaultdict(list)
    for r in raw:by[(int(r['d']),int(r.get('x',1)),r['mode'])].append(float(r['seconds']))
    for (width,x,mode),times in sorted(by.items()):
        if mode=='direct' and x>1:
            ds=by.get((width,1,'dense'),[])
            if ds:scaling.append({'source':'COLOSSEUM historical 12-step GPU runs','matrix_dimension':width,'X':x,
              'mode':mode,'dense_median_seconds':statistics.median(ds),'candidate_median_seconds':statistics.median(times),
              'equal_token_speedup':statistics.median(ds)/statistics.median(times),
              'matched_quality_speedup':'not measured in this row group'})
    # Add the measured H01 geometry and stage-B points.
    geo=jl(R/'H01_geometry_sweep.jsonl');gg=defaultdict(list)
    for r in geo:gg[(r['overlap_channels'],r['reconcile_cycle'])].append(r)
    dense128=statistics.median([r['seconds'] for r in jl(R/'controls_867k.jsonl') if r['mode']=='dense'])
    for (ov,cy),v in sorted(gg.items()):
        scaling.append({'source':'CHIMERA H01 geometry, paired 867K screen','matrix_dimension':128,'X':2,
          'overlap_channels':ov,'reconciliation_steps':cy,'dense_median_seconds':dense128,
          'candidate_median_seconds':median(v,'seconds'),'equal_token_speedup':dense128/median(v,'seconds'),
          'relative_loss_degradation_vs_dense':mean(v,'loss')/statistics.mean(r['loss'] for r in jl(R/'controls_867k.jsonl') if r['mode']=='dense')-1,
          'matched_quality_speedup':'not reached'})
    b=jl(R/'stage_b_6_589m.jsonl');bd=statistics.median([r['seconds'] for r in b if r['mode']=='dense'])
    bc=statistics.median([r['seconds'] for r in b if r['mode']=='H01_overlap16_reconcile32'])
    scaling.append({'source':'CHIMERA H01 Stage B paired 6.589M screen','matrix_dimension':364,'X':2,
      'overlap_channels':16,'reconciliation_steps':32,'dense_median_seconds':bd,'candidate_median_seconds':bc,
      'equal_token_speedup':bd/bc,'relative_loss_degradation_vs_dense':mean([r for r in b if r['mode']=='H01_overlap16_reconcile32'],'loss')/
          mean([r for r in b if r['mode']=='dense'],'loss')-1,'matched_quality_speedup':'not reached'})
    write_csv(R/'FRAGMENTATION_SCALING.csv',scaling,list(scaling[0]))

    # The empirical X law uses heterogeneous sizes and is exploratory only.
    xdata=[x for x in scaling if x['source'].startswith('COLOSSEUM')]
    xx=np.log([x['X'] for x in xdata]);yy=np.log([x['equal_token_speedup'] for x in xdata])
    b_x=float(np.sum(xx*yy)/np.sum(xx*xx)) if len(xdata) else 0.0
    exponents={'whole_model_dense_runtime':{'matrix_dimension_values':d.tolist(),'median_seconds':t.tolist(),
      'unconstrained_power_exponent_all_sizes':p_all,'unconstrained_power_exponent_d336_to_d720':p_large,
      'unconstrained_power_exponent_d640_to_d720':p_tail,
      'four_term_fit_basis':'n is scaled as d/1000, T=a*n^3+b*n^2+c*n+d',
      'four_term_coefficients_seconds':[float(v) for v in coef],'r_squared':r2,
      'physical_fit_status':'unstable. Negative fitted coefficients make the polynomial unsuitable for crossover extrapolation.'},
      'isolated_matrix_measured_runtime':{'fixed_m_256_power_exponent_all_sizes':pm_fixed,'fixed_m_256_power_exponent_largest_three':pm_fixed_tail,
       'm_equals_n_power_exponent_all_sizes':pm_square,'m_equals_n_power_exponent_largest_three':pm_square_tail,
       'interpretation':'Exploratory CUDA wall-time slopes. Analytical GEMM work exponents are 2 for fixed m and 3 for m=n.'},
      'fragmentation_speedup_power_fit':{'unconstrained_intercept_fixed_at_S1':True,'b':b_x,
       'points':[{'X':x['X'],'S':x['equal_token_speedup'],'source':x['source'],'matrix_dimension':x['matrix_dimension']} for x in xdata],
       'status':'not inferential. Heterogeneous sizes and run protocols prevent a stable scaling law.'},
      'gamma3_gamma2':{'gamma3':None,'gamma2':None,'status':'not identifiable from current component-level measurements. Profiler decompositions do not span X and n together.'}}
    dump(R/'EMPIRICAL_COMPLEXITY_EXPONENTS.json',exponents)

    # Mechanism summaries and overhead records.
    h01=jl(R/'H01_867k_v2.jsonl');hgeo=geo
    h02=jl(R/'H02_consensus.jsonl');h05=jl(R/'H05_rotating_mask.jsonl');h07=jl(R/'H07_error_feedback.jsonl')
    h06=jl(R/'H06_scaffold.jsonl');h0310=jl(R/'H03_H04_H10.jsonl')
    candidate={
      'H01_narrow_overlap16_cycle32':{'mean_loss':mean([r for r in hgeo if r['overlap_channels']==16 and r['reconcile_cycle']==32],'loss'),
        'median_seconds':median([r for r in hgeo if r['overlap_channels']==16 and r['reconcile_cycle']==32],'seconds')},
      'H02_ADMM_consensus':{'mean_loss':mean(h02,'loss'),'median_seconds':median(h02,'seconds'),'mean_penalty_seconds':mean(h02,'penalty_seconds'),'mean_sync_seconds':mean(h02,'consensus_sync_seconds')},
      'H05_rotating_mask':{'mean_loss':mean(h05,'loss'),'median_seconds':median(h05,'seconds'),'min_cumulative_coverage':min(x['cumulative_ffn_parameter_coverage_min'] for x in h05),'mean_effective_rank':mean([x['target_weight_update_rank'] for x in h05],'effective_rank')},
      'H07_error_feedback':{'mean_loss':mean(h07,'loss'),'median_seconds':median(h07,'seconds'),'mean_compression_seconds':mean(h07,'compression_s'),'profiler_matrix_fLOPs_equal':True},
      'H06_SCAFFOLD':{'mean_loss':mean([r for r in h06 if r['mode']=='H06_SCAFFOLD_shared_consensus'],'loss'),
        'median_seconds':median([r for r in h06 if r['mode']=='H06_SCAFFOLD_shared_consensus'],'seconds')},
      'H03_H04_H10':{m:{'mean_loss':mean([x for x in h0310 if x['mode']==m],'loss'),
        'median_seconds':median([x for x in h0310 if x['mode']==m],'seconds'),
        'mean_effective_rank':mean([x for x in h0310 if x['mode']==m],'update_effective_rank')} for m in sorted(set(x['mode'] for x in h0310))}}
    dump(R/'CHIMERA_SCREEN_SUMMARY.json',candidate)
    overhead={'H01_867k_overlap64_cycle8':{'mean_reconciliation_seconds':mean(h01,'merge'),'stored_extra_parameters':65792},
      'H01_867k_overlap16_cycle32':{'mean_reconciliation_seconds':mean([r for r in hgeo if r['overlap_channels']==16 and r['reconcile_cycle']==32],'merge')},
      'H02_ADMM':{'mean_penalty_seconds':mean(h02,'penalty_seconds'),'mean_sync_seconds':mean(h02,'consensus_sync_seconds'),'two_full_replicas':True},
      'H03_periodic_peer':{'mean_peer_forward_seconds':mean([r for r in h0310 if r['mode']=='H03_hierarchical_interaction'],'alignment_seconds')},
      'H04_multigrid':{'mean_coarse_correction_seconds':mean([r for r in h0310 if r['mode']=='H04_multigrid'],'coarse_correction_seconds')},
      'H05_rotating_mask':{'mean_update_mask_bookkeeping_seconds':mean(h05,'mask_update_s'),'matrix_flop_reduction':0.0},
      'H06_SCAFFOLD':{'mean_control_correction_seconds':mean([r for r in h06 if r['mode']=='H06_SCAFFOLD_shared_consensus'],'control_correction_seconds'),
        'mean_consensus_seconds':mean([r for r in h06 if r['mode']=='H06_SCAFFOLD_shared_consensus'],'shared_consensus_seconds')},
      'H07_topk_error_feedback':{'mean_compression_seconds':mean(h07,'compression_s'),'matrix_flop_reduction':0.0}}
    dump(R/'OVERHEAD_DECOMPOSITION.json',overhead)
    dump(R/'CANDIDATE_CROSSOVER_ESTIMATES.json',{'status':'no defensible asymptotic crossover estimate',
      'H01':{'867K equal-token small screen':'narrow overlap16 cycle32 had a speed signal but retained 5.6% loss degradation',
       '6.589M':'seed timing inconsistent. No matched-quality target reached.',
       '25.337M':'not run for H01','crossover_dimension':None},
      'reason':'Two model sizes and short budgets do not identify a stable crossover. Candidate throughput changes with matrix shape and setup.'})

    # Qualification ledger updates from executed evidence.
    ledger=json.loads((R/'HYBRID_CANDIDATE_LEDGER.json').read_text(encoding='utf-8'))
    status={
      'H01':('screened_geometry_and_stageB_no_matched_quality','Narrower 16/32-channel overlaps and cycles 8/16/32 were screened. A 6.589M run was completed. Candidate-specific Stage C was not justified by repeatable matched-quality evidence.'),
      'H02':('screened_no_advance','Two-replica inexact ADMM consensus adaptation ran at 867K. It doubled stored parent weights and added penalty and sync overhead. Quality and runtime were worse in this short screen.'),
      'H03':('screened_adaptation_no_advance','Detached peer-fragment representation alignment ran every eight steps. This is an explicit CHIMERA adaptation, not a published optimizer with inherited guarantees.'),
      'H04':('screened_adaptation_no_advance','Identity-plus-block-average gradient correction preserved measured algebraic rank 128 but added correction work and did not improve quality.'),
      'H05':('screened_rotating_support_no_advance','50 percent rotating-gradient support achieved 100 percent cumulative FFN coverage and rank 128/128 in one weight update. Matrix profiler FLOPs were unchanged.'),
      'H06':('screened_scaffold_no_advance','One-local-step SCAFFOLD shared-parameter adaptation ran against dense-SGD and Phase-II-SGD controls. It was slower and did not improve loss.'),
      'H07':('screened_error_feedback_no_advance','Top-k 50 percent gradient error feedback with AdamW ran. It added compression overhead. Matrix profiler operation count and FLOPs matched Phase II.'),
      'H10':('screened_combination_no_advance','H03 plus H04 ran as an ablation. It did not show a quality or runtime benefit.')}
    for x in ledger['candidates']:
        if x['id'] in status:x['status'],x['latest_result']=status[x['id']]
    (R/'HYBRID_CANDIDATE_LEDGER.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
    tournament=json.loads((R/'HYBRID_TOURNAMENT.json').read_text(encoding='utf-8'))
    tournament['stage_a']['completed_candidates']=['H01','H01_geometry_sweep','H02','H03','H04','H05','H06','H07','H10','dense_parent','phase_ii_direct_x2']
    tournament['stage_a']['pending_candidates']=['H08','H09','H11','H12','H13','H14','H15']
    tournament['stage_b_6_589m']={'status':'screened_H01_geometry16_cycle32_no_advance_to_stageC',
      'seeds':[101,131,163],'steps':24,'tokens_per_run':6144,
      'candidate_mean_loss':mean([r for r in b if r['mode']=='H01_overlap16_reconcile32'],'loss'),
      'dense_mean_loss':mean([r for r in b if r['mode']=='dense'],'loss'),
      'phase2_mean_loss':mean([r for r in b if r['mode']=='direct'],'loss'),
      'candidate_median_seconds':bc,'dense_median_seconds':bd,
      'matched_quality_reached_all_seeds':False,'decision':'Do not run this H01 configuration at 25.337M until a quality-matched or reproducible capability advantage appears.'}
    tournament['stage_c_25_337m']={'status':'not_started_for_CHIMERA_candidates','fresh_seeds':5}
    tournament['stage_d_larger']={'status':'not_started'}
    tournament['champion']=None
    (R/'HYBRID_TOURNAMENT.json').write_text(json.dumps(tournament,indent=2),encoding='utf-8')

    comp={'definition':'For a training step with M token rows and a dense n by n weight, forward plus input and weight backward GEMMs cost approximately 6 M n^2 FLOPs. Optimizer work is O(n^2).',
      'fixed_rows':'M=k gives Theta(k n^2).', 'rows_proportional_to_width':'M=k n gives Theta(k n^3).',
      'fragment_local_update':'One of X output-column fragments costs approximately 6 M n^2/X FLOPs per local step.',
      'equal_per_parameter_update_exposure':'Executing X fragment updates restores approximately 6 M n^2 FLOPs, before integration and optimizer overhead. Thus fragmentation alone does not imply quadratic wall-time speedup.',
      'runtime':'T=C/v(n,M,X,hardware)+Phi(n,X), with throughput v shape-dependent.',
      'N_relation':'For fixed depth, whole-model parameter count N grows approximately with n^2. N is not the matrix dimension.'}
    dump(R/'COMPLEXITY_DECOMPOSITION.json',comp)

if __name__=='__main__':main()
