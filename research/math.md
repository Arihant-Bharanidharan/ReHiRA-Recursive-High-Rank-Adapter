# Phase III mathematical update

[Fragmentation and convergence](armageddon_math.md) derives the cost and convergence conditions and explains the limits of the measured speedup.

---

# Phase II mathematical update

[Convergence, gradient coupling, structured sparsity and scaling fits](convergence_math.md) extends these notes to the serial Transformer and analytical residual recovery.

---

# Where a saving could come from

For fixed X, a separable cost kNᵖ evaluated at balanced sizes gives kNᵖX¹⁻ᵖ. This changes the coefficient while preserving the exponent in N. For p > 1, moving a unit from the larger of two integer sizes to the smaller reduces the convex sum whenever their gap exceeds one. Repeating gives X−r groups of size floor(N/X) and r one larger. Complete heads, residual widths, and tied parameters constrain this lower bound.

For an overhead Φ and irreducible fraction f, the relative time is f + (1−f)X¹⁻ᵖ + Φ/Tdense. A speedup needs Φ/Tdense < (1−f)(1−X¹⁻ᵖ). At fixed tokens and throughput, each fragment reading all D tokens gives Σ6NᵢD = 6ND. Routing each batch to one of X groups reduces active branch work roughly X-fold. It also reduces the data each branch sees. A quadratic saving would require additional evidence, such as improved throughput or a change in tokens to target. A curve fit across tiny models cannot identify the large-model regime.

## Expressivity and support

Write each matrix as a sum of rank-one outer products. Distributing an elementwise product gives at most rank(U)rank(V) outer products, capped by the smaller dimension. For a rank-one factor uvᵀ the update is diag(u) W diag(v), potentially full-rank with only m+n−1 generic degrees of freedom. A rank-r factor product has at most r(m+n−r) degrees of freedom after accounting for invertible basis changes. On full support, exact one-cycle multiplicative recovery requires the entrywise relative residual to have rank at most r.

Pure recursion gives Wₖ = W₀ ⊙ ∏ₜ(1+BₜAₜ) entrywise. With bounded modulations εₜ < 1 each nonzero magnitude changes by a factor between ∏(1−εₜ) and ∏(1+εₜ). A zero remains zero forever. The relative Frobenius floor is therefore the norm of the target on the lost support divided by its total norm. For the first attention projection the measured floor alone exceeds the 0.1% requirement. An additive branch can fill those positions.

For a proposed block update U, minimize ‖E−αU‖² over 0 ≤ α ≤ 1. The projection of ⟨E,U⟩/‖U‖² onto this interval is optimal, taking zero when U vanishes. The implementation folds it into the left factor. This gives monotonic block error in exact arithmetic for the target-aware encoder. It gives no guarantee for downstream language loss or when the target is unknown.

## Local objectives and reconciliation

For global gradient g and local estimate ĝ, ‖ĝ−g‖ ≤ δ‖g‖ with δ < 1 implies gᵀĝ ≥ (1−δ)‖g‖² by Cauchy–Schwarz. Cross-block terms in the second-order Taylor expansion have total magnitude at most Σᵢ<ⱼ ‖Hᵢⱼ‖₂ ‖Δᵢ‖ ‖Δⱼ‖. The coupling diagnostic probes one direction at initialization and cannot bound these operator norms. Branch averaging changes the derivative scale by 1/X, so raw and rescaled gradient discrepancies are both reported.

Calibration estimates an output gain correction by regressing each reference response on the corresponding perturbed response. Exact positive rescaling is identifiable on nonzero observed channels. Orthogonal perturbations and unseen directions are unconstrained. This requires paired responses, a stronger information assumption than blind reconciliation.

## Relevant work

- [Hoffmann et al., Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) motivates separating fixed and proportional token schedules.
- [Huang et al., HiRA](https://proceedings.iclr.cc/paper_files/paper/2025/hash/48c368f105e8145b945227b73255635a-Abstract-Conference.html) studies multiplicative high-rank parameter-efficient fine-tuning.
- [Yu, Hu and Min, BoHA](https://arxiv.org/abs/2509.21637) studies blockwise Hadamard adaptation. The local row and grid controls here use different fitting rules.
- [Lialin et al., ReLoRA](https://arxiv.org/abs/2307.05695) motivates repeated low-rank updates. Our reset baseline is a simplified implementation.
- [Jaderberg et al., Decoupled Neural Interfaces](https://arxiv.org/abs/1608.05343) motivates the synthetic-gradient diagnostic.

These papers motivate the controls. None establishes the cost law or novelty of this implementation.
