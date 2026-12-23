# Operation ASYMPTOTE

## Status

The bounds and scaling laws in this note are hypotheses. The measurements below do not establish quadratic acceleration, a cubic whole-model cost law, or a crossover point. The Phase II source remains unchanged at SHA-256 `be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882`.

## Complexity variables

- `n` is a matrix dimension or model width.
- `N` is total model parameter count. For fixed depth, the parent models in this benchmark have approximately `N ∝ n²`.
- `X` is the fragmentation factor.
- `C` is executed arithmetic work.
- `v(n,M,X,hardware)` is effective throughput and is shape-dependent.
- `T ≈ C/v + Φ`, where `Φ` includes setup, optimizer bookkeeping, fragment scheduling, reconciliation, integration, and validation.
- `M` is the number of token rows entering a matrix multiply. It is separate from both `n` and `N`.

For an `M × n` activation multiplied by an `n × n` weight, forward plus input-gradient and weight-gradient matrix operations require about `6 M n²` FLOPs. Optimizer work adds an `O(n²)` term. When `M=k` is fixed, this workload is `Θ(k n²)`. When `M=k n`, it is `Θ(k n³)`. This supports a conditional quadratic-to-cubic envelope over those batch-shape assumptions. It does not imply `Θ(N³)` training. In the measured Transformer setup, batch and context are fixed while width changes, so dense linear work has a leading `n²` term. Attention and unaffected operations add other terms.

If a local fragment computes `1/X` of an output matrix, one local update can use roughly `6 M n²/X` GEMM FLOPs. If all `X` fragments receive the same number of updates as the dense parent, the total arithmetic returns to roughly `6 M n²`, before integration and optimizer costs. Reduced work per fragment step therefore does not by itself establish reduced work to equal parameter exposure or equal capability.

## Whole-model finite-size evidence

Existing 12-step GPU dense controls used 3,072 training tokens and the same small byte corpus. Dense median times were approximately 0.343 s at width 128 and 0.422 s at width 364. At widths 640 and 720 they were 3.309 s and 4.196 s. The smaller sizes sit near a runtime floor. At high width, width-dependent matrix work dominates more strongly.

An unconstrained power fit of wall time against width gives exponent 1.176 across all six sizes. Restricting to widths 336–720 gives 3.266. The last two points give 2.017. This spread is evidence that the current finite-size observations do not identify one stable runtime exponent. Run-to-run throughput, kernel shape, launch cost, and collection protocol matter.

The requested four-term fit `T_dense(n)=a n³+b n²+c n+d`, using `n=width/1000`, has coefficients `[-24.7184, 46.3195, -17.2452, 1.8362]` and `R²=0.9992`. Negative coefficients make the fit nonphysical. The high R² is not a valid basis for extrapolation. Its coefficients are retained in `EMPIRICAL_COMPLEXITY_EXPONENTS.json` as a failed identification attempt.

## Isolated matrix experiment

`ASYMPTOTE_MATRIX_SWEEP_v2.jsonl` contains 51 completed isolated CUDA rows on the MX450. Widths reached 8,192 for a single 67.1M-parameter matrix with AdamW. It also tested `M=256` and `M=n`. Each fragmented case gave every parameter fragment eight updates. Total token-row exposure consequently grows with `X`, so the rows are not matched-total-token training speedups. The runs include measured compute time, analytical matrix FLOPs, integration time, and allocated and reserved VRAM. They are isolated matrix workloads, not whole-model results.

Analytical GEMM work has exponent 2 for fixed `M=256` and exponent 3 for `M=n`. Exploratory measured time fits give exponents 0.944 and 1.044 across the full dimension ranges, then 2.446 and 2.347 over the largest three points. Shape-dependent throughput and launch overhead dominate these small samples. These fitted runtime exponents are not asymptotic estimates.

At equal updates per matrix parameter, analytical GEMM FLOPs are constant across `X` by construction. Fragment shapes change throughput and integration cost. No observed isolated-kernel timing is described as whole-model acceleration.

## Fragmentation scaling evidence

The historical Phase II direct x2 equal-token speedups were 1.097 at width 128, 0.929 at width 364, and 1.449 at width 720. Direct x4 measured 0.972 at width 128 and 1.016 at width 364. An exploratory power fit constrained to `S(1)=1` gives `b=0.048` across these heterogeneous points. It is not inferential and is not a stable scaling law. The observed 1.449 at x2 remains a finite-scale measurement.

CHIMERA H01 with overlap 16 and reconciliation every 32 steps measured an equal-token ratio of 1.288 at 867K with about 5.6% validation-loss degradation. At 6.589M, median time was 0.964 s versus 1.039 s for dense, while candidate loss was 2.9631 versus 2.8064. Paired runtimes varied in direction across three seeds. No run reached the dense validation target. No 25.337M H01 result or crossover estimate is available.

The theoretical targets `X`, `X log₂X`, and `X²` remain comparison hypotheses. `γ₃` and `γ₂` in the component-decomposition law are not estimable from present evidence because the profiler does not span both `n` and `X` for each affected component.

## Overhead and compute audit

- H01 overlap 64 with an eight-step cycle spent a mean 28 ms on reconciliation at 867K. Overlap 16 with a 32-step cycle spent a mean 8 ms. This configuration only reconciled once within the 24-step screen.
- H02's inexact ADMM adaptation used two parent replicas and spent about 283 ms in penalty construction and 110 ms in consensus updates at 867K.
- H03 periodic peer alignment added a detached peer forward at each eight-step boundary.
- H04's identity-plus-block-average gradient correction spent about 91 ms in coarse correction.
- H05 rotating masks achieved full cumulative FFN parameter coverage and effective update rank about 94/128 in the measured weight, but its profiler showed the same 102 matrix events and 1.711 GFLOPs as Phase II direct for two steps.
- H07 Top-k error feedback spent about 922 ms in compression at 867K. Its profiler also showed the same 102 matrix events and 1.711 GFLOPs as Phase II direct.

These examples show why masks and gradient compression cannot be credited with matrix arithmetic savings unless the executed kernels and dimensions demonstrate them.

## Crossover and qualification

No candidate-specific crossover is estimated. H01 has two model sizes, short budgets, a validation gap, and inconsistent paired timing at 6.589M. A crossover fit would be speculative.

Candidates are now classified separately as mathematically invalid, architecturally incompatible, poor-convergence, small-scale overhead dominated, empirically unfavourable, or hardware-limited. A poor 867K runtime alone is not a universal falsification. Stage C and larger-scale runs require either credible matched-quality progress or a separately justified scaling mechanism. No champion is qualified.

Full raw and derived records include `COMPLEXITY_DECOMPOSITION.json`, `EMPIRICAL_COMPLEXITY_EXPONENTS.json`, `FRAGMENTATION_SCALING.csv`, `OVERHEAD_DECOMPOSITION.json`, and `CANDIDATE_CROSSOVER_ESTIMATES.json`.

## SYNAPSE quality constraints on scaling claims

The relational tournament adds equal-token observations at 867K, 6.589M and 25.337M parent parameters. The 25.337M synthetic screen used identical task-specific exposure and no-gradient periodic validation. On pooled rows, mean H01 time was 29.97 s versus 24.50 s for dense, and Phase II direct-x2 time was 26.26 s. These are small synthetic-task timings with substantial seed/task variability. They show no H01 acceleration in this workload. They do not estimate `S(X)` or `γ₂/γ₃`, because the screen does not sweep fragmentation factors under matched quality and the same size protocol.

The 6.589M rows are retained with their outcome metrics, but their wall time includes periodic validation passes that built autograd graphs. They are flagged preliminary in `SYNAPSE_PARETO_ALL_STAGES.csv` and excluded from timing-law interpretation. No 124M result is available. Relational accuracy and CKA add quality coordinates to the Pareto analysis, while matched-capability acceleration remains unqualified.

