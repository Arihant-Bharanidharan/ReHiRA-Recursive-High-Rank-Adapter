# Phase III update

[Operation ARMAGEDDON](ARMAGEDDON.md) records the computational autopsy, independent-leaf training and matched-loss comparisons. Phase II and Phase I results follow below.

---

# Phase II update · Operation CONVERGENCE

[Read the Phase II findings](CONVERGENCE.md) for the conventional Transformer, five new seeds, sparse modes and GPT-2 residual recovery. [Paired results](../results/convergence/paired.csv) include equal time, tokens, loss and memory constraints. The original report below is retained for comparison.

---

# REHiRA on a 2 GB GeForce MX450

**Decision · The pilot fails the equal-quality speed criterion.** Exact GPT-2 fragmentation worked. A controlled calibration recovered a simple channel distortion. Independent local training executed fewer branch operations, but took longer to reach comparable held-out loss in every paired 25M run. The evidence supports further work on the learning objective and reconciliation. It does not support an X² speed claim.

![Pilot and follow-up time comparisons](../results/targets.png)

## The decisive comparison

The four-branch model has 25,337,056 integrated parameters. At **25,600 bytes** of training, two-fragment REHiRA finished in 9.33 s on average versus 16.16 s for dense. Peak allocated tensor memory fell from 461.5 to 222.1 MiB. Counted matrix operations including validation fell from 4.58 to 2.71 TFLOPs. Mean validation loss rose from 2.6386 to 2.7267 nats/byte. The paired difference was +0.0881 with a descriptive 95% t interval of [+0.0648, +0.1114]. That is about a 9.2% increase in byte perplexity. No fragmented run reached its paired dense endpoint within that budget.

The exploratory follow-up repeated dense for 100 steps and allowed REHiRA 160. The exact target was each seed's dense loss at step 100 in the original pilot. The relaxed threshold adds 0.02 nats/byte, adapting the proposal's token margin to the byte model. Both comparisons use the **first recorded crossing**, even when a later checkpoint worsens. A miss stays a miss.

| Seed | Exact target | Dense exact | REHiRA exact | Dense relaxed | REHiRA relaxed | Training bytes at relaxed crossing, dense / REHiRA |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 2.6063 | 15.28 s | Miss | 13.40 s | 14.67 s | 22,528 / 38,912 |
| 37 | 2.6549 | 9.57 s | 13.00 s | 8.42 s | 11.69 s | 14,336 / 32,768 |
| 73 | 2.6546 | 8.47 s | Miss | 7.29 s | 11.47 s | 12,288 / 34,816 |

Mean time to the relaxed threshold increased **30%**, from 9.70 to 12.61 s. At 160 steps REHiRA's mean difference from the original endpoint was +0.0013. Its paired 95% upper endpoint was +0.0324, above the 0.02 margin. All three observed runs crossed the relaxed threshold, but the small sample does not establish population non-inferiority. These targets were selected using the pilot. The follow-up reused seeds and validation data, so it is exploratory. See the [crossing table](../results/targets.csv) and [full trajectories](../results/extension.json).

## Project Resurrection

### R0 and R1 · Reference and structural controls

The [GPT-2 Small checkpoint](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) matched its published SHA-256. There are 124,439,808 unique trainable parameters. Twelve triangular masks were verified and regenerated with causal attention. The output projection reuses the input token matrix. The inference implementation uses the original Conv1D layout, GELU with tanh approximation, pre-normalization and residual paths.

The reference scored 4.41655 nats/token and 82.8099 perplexity on eight disjoint 128-prediction windows spaced through the last 10% of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). This is a local comparison sample. GPT-2's original training data may overlap it. Median synchronized FP32 latency was 86.3 ms per window, with 537.9 MiB peak allocation in the reference stage. The FP16 run took 193.3 ms per window and agreed on 98.73% of top tokens. All primary experiments used FP32. [Reference outputs](../results/reference.json) include two greedy continuations.

All **20 valid exact cases** reconstructed every weight bit and produced identical logits. Depth and whole-head width supported X = 1, 2, 4, 8. X = 16 and 32 would create empty blocks or split heads. Hybrid depth × width and tensor storage sharding supported all six factors through 32. Shared tensors are counted once. The Q/K/V channels and matching output rows stay aligned, as do MLP expansion and contraction channels. A storage shard need not be executable alone. Exact tests assembled the model before inference.

### R2 and R3 · Constrained analytical recovery

The CPU SVD diagnostic used the 768 × 768 first attention output matrix. INT8 quantization zeroed 184,544 entries. The lost-support lower bound for multiplicative recovery alone is **2.754%** on this matrix. A rank-8 SVD of the original matrix gave 87.07% relative error. Starting from the INT8 base, rank-8 additive residual SVD gave 4.999%, one multiplicative fit 5.054%, a 2 × 2 grid 5.054%, four recursive multiplicative steps 4.990%, and two hybrid steps 4.935%. These adapter comparisons use 12,288 FP64 factor entries each. The unbounded recursion worsened after its second step, even as effective update rank increased. See [singular values and diagnostics](../results/svd.json).

For end-to-end tests we quantized all 48 attention and MLP projection matrices, leaving embeddings, norms and biases intact. Each matrix had X row blocks and one symmetric INT8 scale per block. A target-aware randomized projection with one subspace iteration fit each block. Controls used rank 8 once, rank 4 twice, or rank 2 in each multiplicative and additive branch twice. The multiplicative fit clips the ratio and uses a bounded least-squares step. The decoder receives the codes, scales, factors and untouched tensors. Original projection weights are available to the encoder only. These runs used no gradient updates.

| X | INT8 relative error | Recursive relative error | Recursive perplexity | Top-1 agreement | Effective rank¹ | Payload MB | Encode + decode |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8.43% | 8.08% | 72.32 | 80.18% | 568 | 247.7 | 0.84 s |
| 2 | 7.70% | 7.38% | 75.14 | 83.59% | 548 | 250.3 | 1.01 s |
| 4 | 6.44% | 6.20% | 72.22 | 85.45% | 504 | 255.6 | 1.12 s |
| 8 | 5.15% | 4.99% | 78.29 | 87.79% | 489 | 266.3 | 1.22 s |
| 16 | 4.14% | 4.02% | 77.79 | 89.84% | 475 | 287.5 | 1.54 s |
| 32 | 3.35% | 3.24% | 78.15 | 91.31% | 475 | 330.0 | 2.56 s |

¹ Effective rank is the exponential entropy of the singular values of the **correction** on the first attention output projection. Stable rank, spectra, KL, cosine, maximum errors and cycle histories are in the [raw measurements](../results/resurrection.json). Payload uses decimal MB, excludes file headers and counts unchanged parameters. The dense reference uses 497.8 MB.

Both better quantization scales and a growing factor budget contribute to the decline in error as X grows. At X = 32 the equal-storage additive control achieved 3.07% relative error and 93.07% agreement, outperforming the multiplicative recursion. Even INT8 alone agreed slightly more often than recursive HiRA there. A lower sample perplexity cannot establish identity or general improvement. The logits and predictions changed substantially.

### R4 and R5 · Calibration and qualification

Eight independently sampled groups of channel gains perturbed the first MLP expansion. A disjoint 128-token calibration passage supplied paired linear responses. One analytical scalar per channel recovers a pure gain change, equivalent to rank-one modulation with a fixed left vector. With 2% additive noise relative to each block's weight standard deviation, this correction cannot undo arbitrary changes.

| Intervention | Relative error | Top-1 agreement | Perplexity ratio | Decision |
|---|---:|---:|---:|---|
| Gains | 1.152% | 97.36% | 1.00183 | Fail |
| Gains + calibration | 1.49 × 10⁻⁸ | 100% | 1.00000 | Pass |
| Gains + noise | 1.187% | 97.27% | 0.99983 | Fail |
| Gains + noise + calibration | 0.305% | 99.41% | 0.99860 | Fail |

The transformed gates require relative weight error ≤ 0.001, perplexity ratio ≤ 1.01 and top-1 agreement ≥ 99% together. Only calibrated pure gain recovery passed among transformed cases. It requires reference responses. It does not demonstrate blind recovery of independently trained fragments. No dense corrective residual was stored.

## Fragmented pretraining

We chose a small parallel causal architecture to isolate skipped work. Four independently parameterized attention–MLP branches receive token and position embeddings. The integrated predictor normalizes their mean output and applies one vocabulary projection. The dense control differentiates through all four. X = 2 or 4 groups own disjoint branches and private copies of the input and output modules. On each minibatch only one group executes, training by local next-byte cross-entropy. Every eight steps and at the final step, adapters merge where applicable. A pairwise averaging tree reconciles the local embedding, normalization and readout parameters. Local optimizer moments for those modules remain private. Validation executes the integrated model. Different groups therefore see different minibatches. Independence lasts between merges.

The dataset is split by byte index at 90% for training. Each batch contains four random 64-byte contexts from the training prefix. Sixteen fixed held-out windows yield 1,024 validation predictions. Paired seeds 17, 37 and 73 use the same initial model and batch order across methods. AdamW uses learning rate 0.001, weight decay 0.01 and gradient clipping at 1. Adapters use rank 8 on the branch projections. Biases, norms and input/output modules remain trainable. LoRA adds factors, HiRA multiplies the frozen base by one plus a factor product. ReLoRA-style and recursive HiRA controls merge and reset factor state every eight steps. These are simplified baselines with a common learning rate. Method-specific tuning could change the ranking.

### Equal-budget comparisons

The [summary table](../results/training_summary.csv) includes per-method timing, throughput, paired uncertainty, counted operations, peak allocation and first crossings. The raw [initial](../results/pretraining.json) and [supplemental](../results/controls.json) trials ran in separate randomized sessions. Timing comparisons between sessions are particularly noisy.

Each cell is mean validation loss in nats/byte after 6,144 training bytes. Lower is better.

| Method | 1.09M | 5.12M | 9.92M | 25.34M |
|---|---:|---:|---:|---:|
| Dense | 3.297 | 2.908 | 2.813 | 2.778 |
| LoRA | 4.023 | 3.224 | 3.111 | 2.965 |
| ReLoRA-style | 4.517 | 3.414 | 3.099 | 2.942 |
| HiRA | 4.681 | 3.839 | 3.430 | 3.081 |
| Recursive HiRA, X = 1 | 4.682 | 3.841 | 3.431 | 3.082 |
| Direct full rank, X = 2 | 3.872 | 3.213 | 3.064 | 2.893 |
| Direct full rank, X = 4 | 4.891 | 3.678 | 3.333 | 3.105 |
| REHiRA, X = 2 | 5.228 | 4.718 | 4.378 | 3.880 |
| REHiRA, X = 4 | 5.486 | 5.208 | 5.022 | 4.685 |

Direct local training beat the corresponding multiplicative update at every size and both fragment counts. At 25.34M the X = 2 direct model gave up 0.114 nats/byte relative to dense. Switching from direct updates to recursive HiRA at X = 2 cost another 0.988. This identifies an update-rule problem as well as a fragmentation penalty under the chosen settings. The interaction may change with learning rate, initialization, merge frequency or more tokens per branch.

### Scaling and coupling

The fixed schedule uses 6,144 bytes. The approximately parameter-proportional schedule uses 1,024, 5,120, 10,240 and 25,600 bytes. Fitting log mean wall time against log integrated parameter count at four sizes gave the following descriptive slopes. The 95% OLS intervals have only two residual degrees of freedom. [Log residuals](../results/scaling.json) show the especially poor fixed-budget dense fit.

| Schedule | Dense exponent | Two-fragment exponent |
|---|---:|---:|
| Fixed | 0.04 [−0.89, 0.97] | 0.12 [0.07, 0.17] |
| Approximately proportional | 1.17 [0.76, 1.57] | 1.06 [0.98, 1.15] |

Cubic scaling has no support in this measured range. The smallest runs are dominated by overhead and variable laptop conditions. No pretraining size reached a separately identified VRAM saturation regime. These four points cannot characterize large-model scaling.

A [CPU diagnostic](../results/coupling.json) at initialization found a cross-block Hessian-vector norm 0.674 times the corresponding within-block norm along one gradient direction. Local and global gradients had cosine 0.99995, yet the raw relative discrepancy was 0.994. Accounting for averaging by halving the local gradient reduced it to 0.0102. A synthetic gradient fitted by ridge regression on a separate batch of cached boundary features achieved cosine 0.899 and relative error 0.442. This measures one initial condition. A full training ablation with stale cached boundaries and synthetic gradients remains open. See [derivations and literature](math.md).

![Nine empirical panels](../results/curves.png)

## Accounting and next decision

The MX450 reported 2,048 MiB, compute capability 7.5, driver 617.14 and CUDA driver support 13.4. PyTorch used CUDA 12.4. Phase zero took 121.13 s for the GPU runner including verification and metrics. The independent FP64 spectrum study ran separately. Peak phase-zero allocation was 1,464.8 MiB. Peak reservation reached 2,062 MiB under Windows WDDM, which may use shared memory. Allocator reservation does not measure physical residency. Process peak working set reached 1.52 GB in phase zero. Per-row memory includes resident references and caches.

The 69-trial initial session took 222.53 s and the 63 supplemental controls took 118.09 s, each after a short warm-up. The six follow-up trial clocks totaled 88.15 s. Peak process working set in training was 1.17 GB. The 42 [initial session samples](../results/gpu_samples.csv) averaged 51.9% GPU utilization and reached 88 °C. Samples cover only part of the session. Columns are timestamp, GPU temperature in °C, occupied MiB, utilization percent and power. Windows background activity, thermal variation and concurrent CPU diagnostics during part of the follow-up limit timing precision.

The 25M proportional REHiRA mean includes 0.25 s of merges and 2.77 s of validation. The CPU operator counter follows corresponding forward, backward and validation shapes. It omits unsupported operations, optimizer work, some elementwise work, and integration. The separate base estimate uses dense-equivalent active matrix work. Neither measures hardware instructions. Actual synchronized wall time includes model initialization, optimizer setup, sampled batch preparation, local updates, integration and evaluation. Process startup, shared dataset loading, warm-up, separate profiling, logging and analysis are outside individual trial clocks. NVIDIA board power was unavailable. No energy or financial savings are inferred.

**Recommended next experiment.** Use the strongest simple fragmented control as the starting point. Compare local gradient rescaling and short synchronization intervals with the same four branches and a frozen validation target chosen on separate seeds. Record time to a sustained crossing on a larger unused evaluation set. Treat a lower fixed-budget time as useful only if that target also arrives sooner.
