# REHiRA: Recursive High-Rank Adaptation for Fragmented Pretraining

## Abstract

REHiRA investigates whether a fixed parent neural architecture can be optimized
through parameter-space fragments and reconstructed into one unified model. We
separate this question from ensemble prediction and low-rank adapter methods.
Phase I and II provide an exploratory serial Transformer result in which an
overlapping full-rank configuration reached 0.64% relative validation-loss
degradation and a 1.33× equal-budget timing ratio in one configuration. A
separate conventional Transformer audit estimated 52.67% less matrix work.
These figures are configuration-specific. Phase III ensemble experiments and
Phase IV row fragmentation do not establish the same claim. Phase IV GPT-2
split/rejoin controls preserve exact tensor structure and standard inference.
Square-block experiments show that full two-dimensional decomposition preserves
work, while selective interactions trade computation for substantial error.

## Method

Let `M = F(θ)` be a parent model with N parameters. A decomposition `D_X` gives
ownership views over θ. Local transformations operate on those views and an
integration operator `R_X` returns θ′. Qualification requires `F(θ′)` to retain
the parent architecture, tensor shapes, parameter count, tokenizer, and
inference interface.

The core Phase II path fragments FFN channel blocks while retaining shared
attention and the integrated parent readout. The reconstruction path uses exact
state-dict splitting and rejoining, followed by ordinary GPT-2 inference. The
superlinear path tests q×q matrix tiles with X=q² and records omitted
interactions explicitly.

## Results

The controlled A–F systems produced sub-3e-9 one-step reconstruction-update
error under the diagnostic setup. Their off-diagonal Hessian share reached
0.9266 in the residual system, showing why local gradient alignment alone is
insufficient. GPT-2 R0 was exact for X=1,2,4,8 and R8 produced standard logits
from one integrated state. Square full-grid reconstruction was near exact but
retained the parent interaction count. Selective square interaction failed the
functional error gate in the tested control.

## Related work

LoRA freezes base weights and trains low-rank updates for adaptation
([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). ReLoRA studies high-rank
training through a sequence of low-rank updates
([Lialin et al., 2023](https://arxiv.org/abs/2307.05695)). REHiRA's core question
concerns computational fragmentation of a parent parameter space and therefore
requires separate accounting from low-rank adaptation. Block-coordinate and
cyclic local optimization provide relevant optimization context, but do not by
themselves establish a unified-parent reconstruction guarantee.

## Limitations and reproducibility

The evidence is exploratory, uses small byte corpora and short budgets, and is
hardware-sensitive. The current runtime exposes CPU-only PyTorch despite the
host MX450. No GPU acceleration or memory-saturation claim is made. The
repository retains raw Phase I–IV evidence, Phase V JSON records, and isolated
scripts for each track.

## Alternative tournament

An exploratory Natural Selection tournament screened fifteen single-parent
mechanisms under equal token exposure. Consensus optimization, overlapping
square blocks, and adaptive interaction selection passed a 20% quality screen.
Five fresh confirmation seeds produced no reproducible matched-quality
acceleration. Phase II therefore remains the champion. The tournament is
reported as alternative evidence and does not alter the core result.

## CUDA tournament and hybridisation update

The earlier runtime limitation above is superseded by a later isolated CUDA
verification. The protected CrowdGPT environment ran PyTorch 2.5.1+cu121 on an
NVIDIA MX450. COLOSSEUM measurements at 25.337M parameters found equal-token
speedups for the tested Phase II x2 variants, while matched-quality speedups
were 0.605–0.744× relative to dense. No candidate beat dense at matched
validation quality. Phase II remains the protected incumbent. This evidence
does not qualify the full 50-candidate arena.

Phase VII CHIMERA began in a separate experiment branch. A Schwarz-style
overlapping FFN-channel candidate reproduced the dense parent's initial logits
exactly and preserved its 867,328-parameter inference model. At 24 steps and
6,144 tokens over three paired seeds, its mean validation loss was 3.3468
versus 3.1719 for dense, with median runtimes 0.647 and 0.570 seconds. It did
not reach the paired dense validation target within the budget. The candidate
was not advanced. This is a negative screening result and does not change the
Phase II evidence.

The terminology is deliberately qualified. Classical overlapping Schwarz
methods use overlapping subdomains in domain decomposition
([Smith, Bjørstad, and Gropp](https://ntrs.nasa.gov/api/citations/19960020436/downloads/19960020436.pdf)).
H01 is a parameter-subdomain adaptation and has not been shown to inherit the
classical method's convergence guarantees. SCAFFOLD's control variates address
client drift in federated local optimization
([Karimireddy et al., 2020](https://proceedings.mlr.press/v119/karimireddy20a.html)).
Published SHiRA trains a small subset of base weights
([Bhardwaj et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/18c0102cb7f1a02c14f0929089b2e576-Abstract-Conference.html)),
which does not directly meet the all-parent-parameter training constraint.
Error-feedback methods compensate for compressed or delayed gradients
([Karimireddy, Stich, and Jaggi, 2019](https://proceedings.mlr.press/v97/karimireddy19a.html)).
No such compressor is present in the current single-GPU training loop. These
methods remain research leads until a faithful adaptation and complete cost
accounting are specified.

## SYNAPSE relational screening addendum

SYNAPSE adds seven controlled synthetic tasks for associative recall,
multi-hop relationships, transitive inference, compositional reasoning,
long-range dependency, variable binding, and graph relationship prediction.
At 867K, 6.589M, and 25.337M parameters, dense, smaller-dense, protected Phase
II direct-x2, and H01 were screened with three paired seeds, 48 optimizer
steps, and equal task-specific data exposure. The 6.589M and 25.337M stages
completed 84 runs each. The 25.337M stage used no-gradient periodic
validation and peaked below 516 MiB reserved VRAM on the MX450.

These short runs do not establish a general relational capability advantage
for larger models. The smaller dense control led pooled answer accuracy at
6.589M, while the larger dense parent led at 25.337M. Results differ sharply
by task and seed. Training and held-out prompts are distinct, though symbol
alphabets and task templates recur, leaving topology-level memorization
unresolved. At 25.337M, mean layerwise linear CKA against dense-parent
activations was 0.456 for smaller dense, 0.520 for Phase II, and 0.517 for
H01. These similarities are representation diagnostics rather than proof of
preserved reasoning. No matched-capability acceleration or champion is
claimed. A scoped 867K overlap-gradient probe found mean cosine 0.870 between
the two local branches. A finite-difference mixed-Hessian-vector probe found
nonzero cross-fragment coupling for the tested directions. At 25.337M,
feature-activation correlation-matrix cosine was 0.687 for Phase II and 0.679
for H01 against dense. These are partial diagnostics, not full Hessian
characterizations or evidence of capability preservation. Broader interaction
coverage, fresh-seed confirmation, and 124M feasibility remain open.
