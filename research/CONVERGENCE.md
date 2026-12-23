# Operation CONVERGENCE

**Decision · Keep direct full-rank updates as the default.** Sharing the readout and overlapping branches substantially improved short-budget quality on the original model. The conventional Transformer used less matrix work and less peak allocation with fragmented FFNs. The experiments did not establish faster convergence to the same validation loss. A separate recovery experiment passed the GPT-2 numerical gates by explicitly storing quantized residuals.

This campaign adds **266 training runs, 21 GPT-2 recovery trials and 24 gradient or update diagnostics** to the Phase I evidence. The count includes 10 post-hoc overlap runs and 10 timing repeats. These repeats reuse seeds. They do not increase the independent sample size. All training ran locally on a 2 GB NVIDIA MX450 in FP32.

[Run instructions](../experiments/convergence/README.md) · [All designs](../results/convergence/summary.csv) · [Paired budgets](../results/convergence/paired.csv) · [Math and limitations](convergence_math.md)

## 1 · What happened at matched quality

![Paired timing results on the original confirmation session](../results/convergence/paired.png)

The confirmation used a conventional 25,337,056-parameter causal Transformer, X = 8 versus dense, five new seeds and separate Python source modules. The 512 MiB ceiling concerns PyTorch tensor allocation. The [protocol](../configs/qualification.md) was fixed before the confirmation run.

| Measurement | Dense | Direct X = 8 |
|---|---:|---:|
| Held-out nats/byte after 24,576 training bytes | 2.7833 | 2.8938 |
| Relative loss degradation | Reference | +3.98% |
| Perplexity ratio | 1.000 | 1.117 |
| Mean full trial time | 11.47 s | 15.45 s |
| Mean setup | 0.85 s | 1.53 s |
| Mean integrated evaluation | 0.86 s | 0.91 s |
| First evaluation ≤ 3.0 nats/byte | 3.16 s | 6.25 s |
| Second consecutive evaluation ≤ 3.0 | 4.36 s | 9.18 s |
| Loss at the last completed check by four seconds | 2.9691 | 3.2528 |
| Loss at equal time within each pair | 2.7833 | 2.9306 |
| Maximum allocated across seeds | 447.0 MiB | 411.2 MiB |
| Estimated matrix operations including validation | 4.063 TFLOPs | 1.923 TFLOPs |

The paired loss difference was +0.1105 nats/byte. The relative estimate is **Tier A**. Its 95% interval spans +2.79% to +5.17%, so the upper endpoint qualifies for **Tier B**. Both arms fit 512 MiB. Only the fragmented arm fit a secondary 430 MiB ceiling. The same model, optimizer policy and batch were used. The equal-time comparison selects each arm's last recorded check by the earlier end of the pair. It makes no assumptions between checkpoints. All checks occurred every eight steps.

The [operator audit](../results/convergence/operator_counts.json) counted 39.16 versus 16.87 GFLOPs per training step, with the same 26.05 GFLOPs per full validation. The fragmented predictor executed fewer eligible matrix operations. It still maintained global attention and all residual interfaces. The peak allocation saving was 8.0%. Comparing that figure to the Phase I 52% saving requires care because the architecture, optimizer and active parameter sets differ.

### Sensitivity to laptop load

Host CPU load reached 100% in a spot check during scaling. Treat absolute times as session-specific. A post-hoc [timing repeat](../results/convergence/timing.jsonl) ran each pair back-to-back, alternating which arm came first. Every recorded validation loss reproduced exactly, while total mean time shifted to 12.89 s dense and 13.05 s fragmented. The paired timing difference interval was −3.67 to +3.99 s. The repeat is too noisy to support a fixed-budget speed claim.

Dense reached 3.0 nats/byte first in all five original pairs and four of five repeated pairs. Repeated mean crossing times were 3.71 s dense and 4.88 s fragmented. Requiring two consecutive checks increased those times to 5.05 and 6.97 s. Repeated mean losses at equal time were 2.778 and 2.897 respectively. The repeat changes the apparent size of the timing penalty, while the learning curves against tokens remain unchanged. The two sessions do not count as ten independent seeds.

## 2 · Which interventions helped

The first screen retained Phase I's four parallel causal branches on Tiny Shakespeare. One group receives the next minibatch. The dense endpoint always averages four branches. We switched to fused AdamW, shared embeddings and a shared readout for the direct implementation. The private baseline preserves per-group copies and averages them every eight steps. Screen runs use 6,144 training bytes and eight 64-byte validation windows with seeds 17, 37 and 73. Re-evaluating the dense controls within Phase II is essential because validation size and optimizer implementation changed.

| Mechanism | Mean loss | Time | Interpretation |
|---|---:|---:|---|
| Dense | 3.246 | 0.911 s | Four branch calls per batch |
| Private direct | 3.829 | 0.616 s | Independent input and output modules slow learning |
| Shared direct | 3.369 | 0.547 s | Two branch calls per batch |
| Adaptive per-fragment LR | 3.274 | 0.607 s | Compensates partly for fewer updates |
| Gradient alignment | 3.364 | 0.801 s | Match the shared-boundary gradient direction using a detached peer |
| Boundary distillation | 3.370 | 0.700 s | Peer activation MSE penalty |
| Knowledge transfer | 3.372 | 0.721 s | Peer distribution KL penalty |
| Synthetic gradients | 3.389 | 0.693 s | Ridge predictor refreshed every eight steps |
| Loss-based scheduling | 3.364 | 0.592 s | Prioritize the higher-loss EMA every fourth step |
| Branch overlap | 3.264 | 0.729 s | Train the active pair and one peer branch |
| Global correction | 3.323 | 0.733 s | Replace every eighth local step with integrated training |
| Recursive averaging, X = 4 | 4.877 | 0.484 s | Four private groups and two averaging levels |
| Adam moment averaging | 3.831 | 0.618 s | Transfer moments as well as private parameters |

The X = 4 tree also changes the number of active branches, so it cannot isolate the effect of averaging depth. Teacher passes and extra backward work are charged to training. The explicit merge column in the CSV counts only the separately timed reconciliation block. Direct serial training has no such block. Its concatenation cost is inside validation. The synthetic correction adds a predicted boundary derivative to the local objective. The peer objective and synthetic fit use current training labels only.

### Replication on five new seeds

| Four-branch method | Loss | Δ nats | Relative loss | PPL ratio | Mean time | Mean / upper tier |
|---|---:|---:|---:|---:|---:|---|
| Dense | 3.2312 | 0 | 0 | 1.000 | 1.177 s | S / S |
| Direct X = 2 | 3.3568 | +0.1257 | +3.89% | 1.134 | 1.269 s | A / B |
| Adaptive LR | 3.2827 | +0.0516 | +1.60% | 1.053 | 0.970 s | A / A |
| Overlap | 3.2520 | +0.0208 | +0.64% | 1.021 | 0.882 s | S / S |

Overlap cut equal-token time by 25% on average, with a paired difference interval of −0.529 to −0.059 s. All five pairs favored overlap at equal tokens. It executed three branches each step. The first branch of each group therefore saw more batches than its partner. The shared interface and overlap weaken strict independence.

A [fresh, post-hoc extension](../results/convergence/overlap_crossings.csv) used each dense endpoint as the exact target. All five overlap runs first reached it at step 32, versus step 24 for dense. Mean crossing time was 0.531 versus 0.486 s. Every pair favored dense. The large shift in absolute time between sessions is further evidence that cross-session speed claims are unreliable. Neither the four-branch predictor nor these tiny holdouts establish downstream intelligence preservation.

### Why high rank did not solve convergence

A direct first update moved the first branch's FFN expansion by 2.079% of its weight norm, versus 0.0291% for pure HiRA. The effective ranks were approximately 120 and 134 respectively. HiRA moved about 71 times less despite its higher effective rank. The [derivation](convergence_math.md) predicts the attenuation from the base matrix scale.

At X = 2, pure, recursive, hybrid and adaptive-rank updates scored 4.761, 4.761, 4.745 and 4.762 nats/byte respectively. All failed the 20% ceiling. Rank adaptation increased every tested projection from four to eight after the first cycle and stayed there. In a [paired scale correction](../results/convergence/normalize.jsonl), adjusting the initial factor scale improved pure HiRA from 4.761 to 4.460. It still scored worse than direct at 3.369. These settings offer no reason to pay for the extra factor operations. A larger tuning study could change the result.

## 3 · Fragmentation and scaling

![Nine diagnostic panels](../results/convergence/convergence.png)

The serial model has four pre-normalized blocks, four attention heads, GELU FFNs, learned position embeddings and a byte vocabulary. It evaluates all attention blocks and one contiguous FFN channel group per layer on each local batch. A dense integrated pass uses every group. X = 1 is the same network with a single full FFN. The 1M pilot tested a 25/75 split as well as balanced halves. The uneven split scored 3.0677 versus 3.0631 for balanced direct. Rescaling sampled contributions by X improved the two-way result to 3.0377 but cost more time. The width sweep uses balanced direct to isolate X.

| 25.34M exploratory sweep | Mean loss | Relative loss | PPL ratio | Seconds | Speed ratio | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| X = 1 | 2.793 | 0 | 1.000 | 8.01 | 1.00× | 449 |
| 2 | 2.941 | +5.33% | 1.159 | 5.32 | 1.50× | 440 |
| 4 | 2.973 | +6.48% | 1.197 | 5.07 | 1.58× | 422 |
| 8 | 2.969 | +6.31% | 1.192 | 8.14 | 0.98× | 411 |
| 16 | 2.908 | +4.11% | 1.122 | 5.11 | 1.57× | 409 |
| 32 | 2.891 | +3.54% | 1.103 | 5.68 | 1.41× | 406 |

The 32-step sweep has only one update per fragment at X = 32. It cannot settle long-run scaling. All 25M timing difference intervals in this table include zero. At 51M, the largest configurations fit on the device. The dense peak was 844 MiB. Unusually good short-run scores at high X can arise if the untrained FFN slices change the relative importance of the shared attention path.

The dense fit in seconds, with N in parameters, is **0.001294 N^0.501**. The paired-seed bootstrap range for p is 0.448–0.538. The ideal fragment law and the measured overhead adjustment produced RMSEs of 13.74 and 13.83 s across 30 cells. A two-exponent fit scored 1.95 s, and a linear shared-work model scored 1.91 s. These are training-set fit errors. The alternatives fit more observations and use more free parameters. The measurements do not support a cubic cost regime or reliable X² savings. [Coefficients](../results/convergence/fits.json) and [per-cell residuals](../results/convergence/residuals.csv) are available.

The 46 serial exploratory cells include the direct grid, pilot interventions and sparse controls. Across these cell means the wall-time/loss frontier contains the 1.09M dense point and the packed 5M-family X = 1 point. The latter physically stores 3.48M parameters. The operation/loss frontier also includes high-X small models. Individual rows in the [summary](../results/convergence/summary.csv) flag time/loss, operations/loss and multidimensional nondominance separately for each stage. They are empirical frontiers without uncertainty adjustment.

### Gradient probes

After 16 serial training steps, mean active-slice gradient cosine ranged from 0.979 to 0.989 for X ≥ 2. Peer gradients on the shared QKV matrix had mean cosine 0.964 at X = 2 and 0.997 at X = 8. One directional cross/self Hessian-vector norm ratio fell from 0.345 at X = 2 to 0.056 at X = 8. The tested local direction remained a descent direction on average. Strong alignment on an active slice does not compensate automatically for infrequent updates or ensure a useful global step. The [raw probes](../results/convergence/diagnostics.json) measure one direction and layer, with no claim of independence.

## 4 · Dense and sparse modes

All sparse variants use a 50% budget over both FFN projection matrices only. Reported times charge masking, growth and integration. The table uses the 5M family with X = 2, 32 steps and three seeds.

| Mode | Loss | Mean seconds | Counted GFLOPs / train step |
|---|---:|---:|---:|
| D · direct full rank | 2.872 | 2.67 | 5.45 |
| S · structured packed channels | 2.930 | 2.50 | 4.19 |
| Static unstructured mask | 2.926 | 1.81 | 5.45 |
| RigL-style drop and growth | 2.937 | 1.87 | 5.45 |
| Magnitude pruning | 2.889 | 2.68 | 5.45 |
| R · local densification and projection | 2.881 | 2.36 | 5.45 |

R starts from a magnitude mask. Additive AdamW steps can move dormant weights. Every eighth step, the projection retains half the entries. The global budget was checked at completion. In the follow-up, sibling masks were integrated recursively before projection. At X = 2 the average number of regrowth events was 195 per run. At X = 4 there were none. The two-level tree and independent projection had nearly identical losses. The structured S control was the only sparse representation here that reduced projection matrix dimensions compared with D at the same X. The faster masked timings do not imply sparse kernel acceleration. The [RigL control](https://proceedings.mlr.press/v119/evci20a.html) uses dense gradients and a fixed growth frequency.

## 5 · Project Resurrection

Phase I's 20 bitwise reconstructions and all original raw logs are retained. Phase II used the same 1,024 GPT-2 prediction positions, the same verified weights and all 48 projection matrices. Each encoder sees the target only while fitting or computing its payload. No gradients were used. Calibration uses paired reference responses from separate text. The entry count includes FP32 scales and unmodified model tensors. MB is decimal and excludes file headers.

| Encoder | Relative weight error | Top-1 agreement | PPL ratio | Payload MB | Gate |
|---|---:|---:|---:|---:|---|
| Grouped INT8 | 0.533% | 98.63% | 0.99648 | 248.3 | Fail |
| Conditioned Hadamard | 0.530% | 98.60% | 0.99572 | 253.0 | Fail |
| Recursive additive | 0.522% | 98.54% | 0.99896 | 253.0 | Fail |
| Adaptive rank | 0.518% | 98.54% | 0.99805 | 254.9 | Fail |
| Paired calibration | 0.776% | 98.80% | 0.99519 | 248.6 | Fail |
| INT8 + 4-bit residual | 0.0372% | 99.80% | 1.00007 | 296.0 | Pass |
| INT8 + 8-bit residual | 0.00205% | 100% | 0.99996 | 338.5 | Pass |

The smallest passing payload uses 40.5% fewer bytes than the 497.8 MB FP32 parameter payload. The second-stage quantizer stores extra information about the original weights. It cannot recover the missing residual from a standalone INT8 file. It is lossy analytical encoding, distinct from exact reconstruction and independent learning. Deterministic encoders repeat the same result across seeds. The [recovery log](../results/convergence/recovery.jsonl) records cycle errors, timings, layer cosines and full metrics.

## 6 · Scope and recommendation

The second corpus contains 2,317,555 training bytes, 158,518 validation bytes and 100,082 held-out bytes from distinct CPython 3.12.6 modules. Evaluations sample eight windows totaling 512 next-byte predictions per split. These are short optimization probes, far below a production training budget. Each timing includes initialization, batch preparation, forward/backward, optimizer, reconciliation and validation. Process startup, one shared input load, warm-ups, profiling and checkpoint archival are separate. GPU board power was unavailable. No monetary or energy estimate is warranted.

**Next experiment.** Take overlap into the serial FFN design with a fixed shared channel subset and rotate the remaining channels. Match actual active width against a narrower dense baseline. Use a larger untouched corpus, randomize pair order, and require a sustained target. Keep the residual codec as a separate engineering result.
