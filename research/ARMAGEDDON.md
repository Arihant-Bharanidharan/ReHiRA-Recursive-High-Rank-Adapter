# Operation ARMAGEDDON

This phase examines whether independent fragments can reduce the cost of language-model training at comparable quality. Phase I and Phase II evidence is retained. Raw results and scripts are in results/armageddon and experiments/armageddon.

## Computational autopsy

The Phase II 25,337,056-parameter serial model updates 8,736,736 shared attention, embedding and interface parameters at every step. At X = 64 those shared parameters alone are 22 times the nominal N/X budget. The transformer residual path, attention and output head still run on each local update. Full validation concatenates all FFN groups.

Across three seeds, synchronized uninstrumented mean step time was 170.7 ms at X = 1 and 187.7 ms at X = 64. GPU event measurements divide the run into approximate forward, backward, optimizer and other stages. Hook-based breakdowns perturb scheduling and should not be added to the uninstrumented totals. Host submission and GPU event intervals overlap. Validation cost about 73–80 ms per pass. [The raw autopsy](../results/armageddon/autopsy.jsonl) includes transfer probes, synchronization and allocation figures.

## Independent fragments

The implementation creates self-contained causal byte predictors with their own embedding, attention, feed-forward layers, output head and Adam state. Each update runs one leaf. Its parameters are approximately N/X. Every validation runs all leaves and averages their logits. This is an ensemble with a dense output distribution. It is a different final architecture from the single dense network. Quality is measured on the integrated predictor.

All arms use fused AdamW and CUDA graph replay. Graph setup, staging optimizer states, integration and validation are included in the recorded trial time. The direct per-leaf state transfer stays on the GPU. One graph worker executes at a time. Two architectures were tested, one with causal attention and one with a causal token-mixing matrix.

The first 64-step code sweep yielded the following mean results on three seeds. The reference is a 6.60M parameter dense network.

| X | Relative loss change | Mean time | Speedup | Validation loss |
|---:|---:|---:|---:|---:|
| 1 | 0 | 4.938 s | 1 | 2.815 |
| 2 | −1.43% | 2.815 s | 1.75× | 2.775 |
| 4 | +3.39% | 1.651 s | 2.99× | 2.910 |
| 8 | +15.19% | 1.360 s | 3.63× | 3.243 |
| 16 | +36.60% | 0.933 s | 5.29× | 3.846 |
| 32 | +62.4% | 1.100 s | 4.49× | 4.572 |
| 64 | +83.0% | 0.995 s | 4.96× | 5.152 |

At X = 64 each leaf receives one update. This is an equal-total-token experiment. It is not a matched-loss speedup. For X = 2 the initial short-sweep point meets the Tier S relative-loss threshold in this sample. Selection and evaluation use the same three seeds, so this result is exploratory. A smaller dense model must also be considered.

## Cost law

Dense models from 0.14M to 19.81M parameters gave fitted wall-time exponents p = 0.606 at 64 steps and p = 0.618 at 128 steps. Fitted standard errors are 0.035 and 0.051 across nine size means. These are local descriptive fits. Small models include graph setup, validation, differing matrix utilization and possible laptop load. [Raw fit and residuals](../results/armageddon/fits.json) are available.

For the 6.60M short sweep, a log-log fit gives speedup exponent b = 0.374 with standard error 0.076. A nominal t interval using five residual degrees of freedom is approximately [0.178, 0.569]. The points share a dense reference and laptop conditions. This interval does not characterize unseen hardware or quality-matched performance.

A model with constant dense p < 1 and no overhead predicts X^(p−1) < 1 for fully fragmentable work. The observed speedups reflect changes in GPU throughput and shape as well as the arithmetic budget. The proposed f and arbitrary overhead h(X) are not separately identifiable from timing alone. Fitting the zero-overhead formula with f constrained to [0,1] gives f = 0 and large residuals. This is a model failure, not an estimate that no work is fragmentable. The target f ≥ 0.99 cannot be established from these timings.

For equal independent fragments, Σ k(N/X)^p = kN^p X^(1−p). With a fixed token budget, total executed matrix work can remain proportional to ND when every leaf sees all D tokens. If the total number of routed batches stays fixed, each leaf sees fewer updates. Equal leaf exposure costs X times as many batch presentations. Any claimed saving must include full output integration, state movement, evaluation and quality matching.

## Corrections and remaining experiments

The interface variants share embeddings and output parameters and optionally a first transformer block between successive leaf updates. Shared weights and, in most variants, optimizer moments are copied through GPU memory. These variants use extra common state and do not represent fully independent leaves. A high learning-rate setting multiplies the leaf learning rate by min(3, √X). A binary integration tree and flat logit reduction use the same leaf count.

At X = 8, three-seed mean loss was 3.243 for independent leaves, 2.942 with a shared embedding and readout, and 2.926 with a shared first block and higher learning rate. Parameter averaging in the integration tree produced 3.633. A causal first-byte router produced 3.433. This screen supports further testing of shared interfaces. It does not establish that those leaves can train independently.

When each leaf was given the same 16 minibatches, mean wall time rose from 0.574 seconds for one leaf to 5.127 seconds for 64 leaves. Loss also rose from 3.012 to 4.575 because the individual models became smaller. These runs processed X times as many training batch presentations. Numerical logit averaging across flat and recursive trees produced maximum absolute differences of 1.5 × 10⁻⁷ in this probe. This establishes numerical consistency for the averaging operation, rather than successful integration of independently learned representations.

The 320-wide matched-architecture controls gave mean losses of 2.734 for dense, 2.736 for ordinary parameter freezing, 2.835 for HiRA, 2.836 for blockwise Hadamard adaptation and 2.843 for the ReLoRA-style control. These are short, fixed-hyperparameter controls. The packed half-width FFN scored 2.754 in 1.84 seconds versus 2.39 seconds for dense. The static mask scored 2.747 in 2.58 seconds. The RigL-style and locally densified modes scored 2.755 and 2.758, respectively. The latter consumed 3.65 seconds including re-sparsification. These results use dense kernels for masks and a 50% budget only on FFN projection weights. The ReLoRA, HiRA and blockwise controls are simplified implementations, and a proper tuning sweep remains necessary.

The planned asynchronous two-stream experiment stalled the GPU at full utilization without completing its first trial. It was terminated and produced no timing or quality measurement. The remaining single-worker experiments were resumed.

The training runs are short, use byte-level held-out windows, and do not establish foundation-model behavior or downstream intelligence. CPU contention and device clock variation affect measured times. The checkpoint files save model parameters rather than optimizer resume state.

## Held-out code, 256 training steps

This follow-up used five different seeds and Python modules held out during the short sweep. The exact target for each seed was its 6.60M dense model's final validation loss. Each arm was evaluated every 32 steps on 1,024 byte predictions. First crossing times include setup, model construction, training and all validations performed before crossing. Misses are retained.

| Model | Mean final loss | Relative to large dense | Final time | Exact-target crossings | Mean first crossing |
|---|---:|---:|---:|---:|---:|
| Dense 6.60M | 2.554 | Reference | 19.08 s | 5/5 | 19.08 s |
| Two independent leaves, 6.66M total | 2.496 | −2.26% | 13.64 s | 5/5 | 10.70 s |
| Eight independent leaves, 6.51M total | 2.731 | +6.96% | 4.59 s | 0/5 | Censored |
| Eight with shared trunk and LR increase | 2.663 | +4.29% | 4.78 s | 0/5 | Censored |
| Dense 3.33M, same width as each two-leaf model | 2.434 | −4.67% | 11.02 s | 5/5 | 6.48 s |

The two-leaf predictor reaches the large model's target 1.78 times as fast. The smaller dense predictor reaches that target 2.95 times as fast. The final large dense model is not a compute-optimal baseline at this short budget. The quality and inference costs of the ensemble are represented by its integrated logit average, including evaluation of both leaves. The study does not establish a speedup over the best available smaller dense model.

## Verse and checkpoint audit

On the five verse seeds, the large dense mean loss was 2.458 and its mean first crossing of its own final target was 18.65 seconds. The two-leaf mean loss was 2.492, a relative increase of 1.44%. Two of five runs reached their corresponding dense targets within 256 steps. Their mean first crossing was 10.53 seconds. Three runs are censored, so that mean cannot be compared as a complete matched-loss result. The smaller dense model scored 2.354 and crossed all five targets in 8.40 seconds on average. Eight independent leaves and the shared-trunk variant scored 2.741 and 2.664 respectively, and neither reached any of the five targets.

The 95% paired interval for two-leaf relative degradation is −1.57% to +4.45% on verse and −3.21% to −1.30% on code. The mean point estimates are Tier A on verse and Tier S on code. These tiers measure loss degradation. They do not imply equality on downstream tasks or sustained convergence.

During confirmation, the original checkpoint naming scheme used the same filenames for the code and verse datasets. The five verse checkpoints were copied to distinct files and mapped in [verse_checkpoint_map.json](../results/armageddon/verse_checkpoint_map.json). All five code checkpoints were regenerated from their recorded seeds. Each regenerated file reproduced its original SHA-256 exactly, as recorded in [checkpoint_repair.json](../results/armageddon/checkpoint_repair.json). The source now adds a dataset prefix to new confirmation checkpoints. Original trial logs and measured timings were preserved.

The code and verse scores use different byte distributions and must be interpreted separately. The held-out word-start next-byte accuracy in the raw logs is an exploratory proxy. No standard downstream benchmark was run. The independent leaf architecture uses a logit ensemble rather than producing one conventional dense Transformer.

The dense scaling fits use two fixed step budgets. Parameter-proportional training budgets were not run in Phase III. The existing Phase II cached-boundary and synthetic-gradient diagnostics were retained, but a full independent-leaf training ablation with cached boundaries and synthetic gradients remains open. The asynchronous execution attempt did not complete. All adapter and sparse comparisons need longer training and method-specific tuning before their relative quality can be generalized.
