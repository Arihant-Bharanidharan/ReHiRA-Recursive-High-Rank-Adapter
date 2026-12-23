# Operation NATURAL SELECTION II

Fifteen second-generation mechanisms were screened on a controlled linear
regression system with a single parent weight tensor, paired seeds, equal
updates and complete parameter coverage. Schwarz overlap, hierarchical
interaction approximation, and multigrid reconciliation advanced in the
provisional quality/compute sort.

Five fresh seeds per finalist gave mean loss changes of −5.14%, −3.08%, and
−0.39% relative to paired dense updates. Schwarz and hierarchical interaction
matched the dense endpoint in five of five seeds. Multigrid matched in four of
five. This is mathematical screening evidence. It does not meet the requested
established MLP and Transformer benchmark requirement, and does not qualify
training acceleration. Phase II remains champion.

Literature context is limited to verified method descriptions. SHiRA is
Sparse High Rank Adapters by Pan et al. at NeurIPS 2024
([paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/18c0102cb7f1a02c14f0929089b2e576-Abstract-Conference.html)).
BHRA is a block-Hadamard high-rank adaptation proposal
([paper](https://arxiv.org/abs/2509.21637)). Butterfly factorizations for fast
linear transforms were studied by Dao et al.
([ICML 2019](https://proceedings.mlr.press/v97/dao19a.html)). Their original
settings do not guarantee full dense update expressivity under REHiRA's
constraints.
