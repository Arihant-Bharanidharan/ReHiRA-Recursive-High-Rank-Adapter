# Operation COLOSSEUM

## CPU work executed

An instrumented common arena ran 105 neural-network training trials covering
the 15 generation-two and 20 generation-three candidate labels, with three
seeds each. The parent was a fixed 16-32-8 MLP. Torch profiler operator names,
call counts, input shapes and CPU times were recorded. Analytical dense
forward/backward FLOPs were separately calculated from the actual matrix
dimensions. Candidate operators were applied to gradients before SGD updates.

This is a provisional operator-family screen. Several generation-three labels
are represented by simple prototypes, not faithful reproductions of the
published algorithms. The common screen has not yet included Phase II,
generation one, or matched dense/smaller-dense baselines. It therefore cannot
support a 50-way ranking or finalist selection. Transformer screening remains
open.

The previous generation-two file containing hard-coded `flops_relative` values
is retained as historical exploratory evidence and explicitly excluded from
workload conclusions.

## CUDA

The host reports an MX450 and driver 617.14. The established interpreter has
PyTorch 2.6.0+cpu. An isolated virtual environment was created, but the CUDA
12.4 wheel download stalled before installation. No CUDA tensor or optimizer
execution is claimed. The CPU environment and Phase II source remain unchanged.

## Phase II integrity

The archived Phase II serial implementation SHA-256 remains
`be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882`. No source
changes were made. Existing Phase II evidence still has its own original
instrumentation, so its reported costs are not compared directly with this
provisional common arena.


## CUDA recovery and protected Phase II continuation

The earlier CPU-only statement above is historical. The existing CrowdGPT environment was found and used without installing or changing dependencies. It runs PyTorch 2.5.1+cu121 on the NVIDIA MX450. The protected Phase II source hash remains unchanged.

A paired three-seed 867K screen ran eleven runnable modes already present in protected Phase II, alongside dense and smaller-dense controls. The `react` and `magnitude` modes failed their own post-run mask assertions. These runs are Phase II mode comparisons, not a screen of the 50 alternative mechanisms.

Ten runnable Phase II modes then ran at 6,589,384 parameters with three fresh seeds. Five provisional Phase II modes ran at 25,337,056 parameters with five fresh seeds. Separate profiler data records matrix operator shapes and profiler FLOP estimates. A separate memory sweep excludes rank snapshots. FP64 rank diagnostics report full numerical rank at the sampled FFN input projection for the five large-scale modes.

The matched-quality continuation used the dense 12-step validation loss as a paired target. Every tested 25.34M mode reached the target, but none achieved acceleration. Mean matched-quality speedups were below 1.0 for all five modes. Equal-token speedup therefore does not establish a winner.

The full 50-candidate tournament remains incomplete. Existing MLP prototypes include shared or approximate gradient transforms and do not satisfy Transformer implementation-fidelity review. Stage 4 is also blocked because no local GPT-2 checkpoint was found and the installed Transformers package fails to import `AutoModelForCausalLM`. No dependencies were changed. Phase VII is not authorized by the current evidence.

Detailed rows are in `results/colosseum/cuda_phase2_variants.jsonl`, `cuda_stage2_6_6m.jsonl`, `cuda_stage3_25m.jsonl`, and `cuda_stage3_matched_quality.jsonl`. Aggregate data is in `results/colosseum/CUDA_TOURNAMENT_SUMMARY.json` and the Stage 3 frontier is in `results/colosseum/UNIFIED_PARETO_FRONTIER_CUDA.csv`.

The initial inline 6.6M effective-rank statistic used an invalid entropy expression. A separate resumed FP64 pass recomputed it with normalized singular-value entropy. The machine-readable summary uses the corrected pass. Failed intermediate diagnostic rows remain in the append-only rank log.

## Operation SYNAPSE relational qualification addendum

The earlier Transformer qualification above is extended by the separate synthetic relational tournament in `results/chimera/SYNAPSE.md`. At 867K, 6.589M and 25.337M, seven relationship tasks were screened with three paired seeds and identical task-specific exposure across dense, smaller-dense, protected Phase II direct-x2 and H01. The 6.589M and 25.337M runs each completed 84 jobs. At 25.337M, no-gradient validation was used, all jobs completed, peak reserved memory stayed below about 516 MiB, and no universal larger-model advantage appeared.

The SYNAPSE tests are exploratory because they use a 48-step budget, 128 training structures and a finite symbol alphabet with shared task templates. Held-out prompt strings are unique, but held-out relation topologies and compositional rules are not fully disjoint. The smaller dense control outscored the larger dense parent on pooled answer accuracy at 6.589M, while the larger dense parent led at 25.337M. Per-task variation is substantial. Neither result establishes a general size advantage.

Layerwise linear CKA and FP64 effective update rank were measured for 867K and 25.337M checkpoints. CKA means at 25.337M were 0.456 for smaller dense, 0.520 for Phase II and 0.517 for H01 against dense parent activations. Feature-correlation matrix cosine was 0.687 for Phase II and 0.679 for H01, with relative Frobenius errors of 0.909 and 0.917. These are representation-geometry observations and do not establish preserved relational skill. A scoped 867K probe found mean same-batch overlap-gradient cosine 0.870 across 21 H01 task/seed pairs. A central finite-difference mixed-Hessian-vector probe measured mean cross-fragment HVP-to-gradient norm ratio 5.05 with 3.52–10.14 range. The latter is direction-dependent and is not a full Hessian estimate. Correlation-matrix coverage for the smaller dense model and other sizes, broader cross-fragment gradient/Hessian coverage, fresh-seed confirmation and matched-capability acceleration remain open. The 6.589M timing rows are flagged preliminary because their periodic validation built autograd graphs. The corrected 25.337M timing pass avoids this issue.

The common relational Pareto table is `results/chimera/SYNAPSE_PARETO_ALL_STAGES.csv`. Raw resumable training and representation rows are in `SYNAPSE_867K.jsonl`, `SYNAPSE_6_589M.jsonl`, `SYNAPSE_25_337M.jsonl`, `SYNAPSE_REPRESENTATIONS.jsonl`, `SYNAPSE_REPRESENTATIONS_25M_V2.jsonl`, and `SYNAPSE_ACTIVATION_CORRELATION_25M.jsonl`. Scoped 867K interaction probes are `SYNAPSE_FRAGMENT_GRADIENTS_867K.jsonl` and `SYNAPSE_CROSS_HESSIAN_867K_V2.jsonl`. Operation SYNAPSE does not qualify a champion or Phase VII hybrid.
