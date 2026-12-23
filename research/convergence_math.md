# Operation CONVERGENCE · Model and estimands

## Relative loss and perplexity

For each seed s use the paired endpoint difference Δₛ = Lₛ − Lᵈₛ and ratio δₛ = Δₛ/Lᵈₛ. Average the paired δₛ values to assign S (≤1%), A (≤5%), B (≤10%), C (≤20%) or FAIL (>20%). Negative differences fall in S. The stricter column uses the upper endpoint of the two-sided t interval for the paired mean. Tier C is exploratory tolerance. The reported perplexity ratio exp(mean Δₛ) is the geometric mean of paired ratios. A relative percentage in loss can imply a much larger percentage in perplexity. Compare only models on the same tokenization, data split and budget.

Intervals describe variation over training seeds and measured sessions. They omit uncertainty over corpora and architectures. With three or five observations, their Gaussian assumptions are fragile. The exploratory sweep has many comparisons and no multiplicity correction. Qualification uses a separate set of seeds.

## Why updating local copies can be slow

If all X local copies begin at θ and just one moves by Δ before averaging, the mean moves by Δ/X. Even over a cycle with many updates, each independent optimizer sees a different trajectory. Averaging their final parameters is generally different from performing all steps sequentially on a shared readout. Updating a shared embedding and vocabulary projection on every batch removes this dilution while leaving the selected branches local. This sacrifices strict independence at the interface.

If a branch receives only 1/X as many steps with roughly independent zero-mean increments, its RMS displacement after K steps is proportional to η√(K/X). A √X learning-rate multiplier matches that diffusion scale. With a coherent drift, linear X scaling would match displacement instead. Adam, nonstationarity and clipping invalidate a universal multiplier. The exploratory learning-rate rule clips √X times the group's loss EMA relative to the mean EMA into [0.5, 2]. Only branch learning rates change.

## Why multiplicative rank alone may fail

For a first update with left factor B initially zero, the effective matrix change is W ⊙ (ΔB A). In the elementary independent-entry approximation, if the Adam step in B has RMS η and A has RMS σ, the relative Frobenius change is approximately ησ√r. A comparable dense Adam step changes a matrix with RMS 1/√(3 fan-in) by relative size η√(3 fan-in). The two updates may therefore have very different magnitudes even at identical optimizer learning rates and high effective rank. The additional controlled retest rescales the initial right factor to RMS √(3 fan-in/r) while leaving its direction fixed. The approximation predicts a scale, not a useful descent direction. It ignores the dependence of ΔB on A. See the measured [first steps](../results/convergence/first_steps.json).

## Local gradients, interference and HVPs

On the serial Transformer, evaluate local and full cross-entropy gradients on the same batch after 16 steps. The measured fragment is the first FFN input matrix slice. Compare the shared QKV projection's gradients from fragment zero and fragment one, as well as the local and global gradients. Negative peer cosine indicates potential conflict. A positive value does not prove that all fragments agree. X = 1 has no peer.

With v equal to the unit local FFN gradient, automatic differentiation of ⟨∇ₚL, v⟩ gives Hₚₚv and H_qₚv. Here q is the adjacent slice in the first layer, or the next layer for the dense reference. The directional norm ratio is a local coupling diagnostic. It is not an operator norm. The stored ΔL after stepping −0.01v is compared to −0.01⟨∇ₚL,v⟩. These small-model probes use math SDPA for second derivatives, independent of wall-time benchmarks. At X = 32 only half the slices had an update before probing.

## A serial Transformer with separable feed-forward work

For one normalized input h, write an FFN output as b + Σᵢ GELU(h Aᵢ + aᵢ) Bᵢ. Joint inference concatenates the channel matrices and adds b once. A local step evaluates only one summand in each of four blocks. Every step still runs attention, all residual paths, layer norms and the vocabulary head. The FFN slices can receive different inputs after the first block. Their local objective therefore differs from the integrated objective.

A uniform single-slice sample multiplied by X is unbiased for the **one-layer** FFN sum at fixed h. A √X multiplier instead matches variance for uncorrelated zero-mean terms. Neither identity extends through subsequent nonlinearities or implies unbiased network gradients. The small pilot directly tested both multipliers.

For width d, context t, active FFN width w and batch b, a forward matrix-work estimate is

    bt × {4 × [8d² + 4dw + 4td] + 2 × 256d}.

The training estimate triples this, and validation uses w = 4d or the physically packed sparse width. Ignoring attention score products and the head, the active share is approximately 1/3 + 2/(3X). Even before validation this tends to 1/3. The pretraining graph cannot produce unbounded arithmetic savings with X. Masks applied after dense matmuls have no effect on their dimensions. The independent operator counter covers eligible PyTorch operators, excluding unregistered kernels, updates, pruning and IO.

## Sparse projection budgets

The 50% budget applies to the two FFN weight matrices in each block, excluding biases. A compact structured model stores half the channels and the resulting smaller matrices are directly executed. Its initial active channel identities are fixed, not chosen for salience. Static unstructured training instead clamps dormant entries and moments to zero after each step. The [RigL paper](https://proceedings.mlr.press/v119/evci20a.html) motivates the magnitude-drop and gradient-grow control. Here 5% of all entries in each active tile, or 10% of live entries, are replaced once per cycle using dense gradients. We use constant turnover and a short cycle. We do not reproduce the original sparse training schedule or kernels.

The R recurrence is Wₖ₊₁ = Pₖ(Wₖ + Uₖ). A local tile starts with zeros in the dormant positions but its additive updates can change those positions. Every eighth step P retains the largest half by magnitude and projects the corresponding Adam moments. The magnitude control starts dense and first projects at step eight. The tree variant concatenates sibling tiles, retains half at each parent, and redistributes the mask. With X = 4, pruning each two-leaf subtree before the root constrains allocation between subtrees. Once the children have already exhausted the parent budget, the last projection cannot restore dropped entries. This is a test of hierarchical support allocation. Regrowth counts are cumulative mask transitions and may count the same position repeatedly.

## Scaling alternatives

Fit log T = log a + p log N on the five dense cell means. For each N and X predict aNᵖX¹⁻ᵖ. The overhead adjustment is the measured difference vs dense in setup, validation and explicit integration time. It may be negative due to noise. It excludes overhead hidden within each training step. A free Φ per cell would make the claim unfalsifiable.

Two empirical alternatives fit all 30 means. One uses log T = c + p′ log N + b log X. The other uses T = c₀ + c₁ N/10⁶ + c₂ N/(10⁶ X) + c₃ X. The latter describes shared work, shard work and fragment overhead. Both have more degrees of freedom and access to all fragment timings. Their in-sample errors are descriptive. The bootstrap enumerates all 27 ordered resamples of the three paired dense seeds and refits the slope on the resampled cell means. Its percentile range omits thermal, hardware and model-family uncertainty. No asymptotic behavior follows.

## Recovery beyond a single INT8 scale

Use signed symmetric groups of 64 weights and one FP32 scale per group. A separate residual quantizer stores a second set of scales plus packed signed 4-bit codes or signed 8-bit codes. For two successive 8-bit stages with no clipping, each final absolute error is bounded by the original group maximum divided by 254², up to FP32 roundoff. This additional information is charged in full. A groupwise two-stage encoder uses 17 bits per transformed weight, before the unmodified tensors. Its success would say nothing about recovering information that has already been discarded.

The conditioned fit replaces E/Z by EZ/(Z² + λ), with λ = 0.04 mean(Z²), then projects using a randomized range finder and minimizes error along the proposed ray. Rank allocation uses rank six for matrices above a relative squared error of 0.000036 and rank two otherwise. Fixed-rank additive control uses rank four twice. The calibration control uses separate 128-token passages and one gain per output channel. Analytical encoding, calibration using paired responses and gradient training have distinct information budgets.
