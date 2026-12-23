# Operation SYNAPSE — relational knowledge preservation

## 867K controlled screen

Seven synthetic byte-level tasks were implemented with 128 training structures and 64 held-out structures per seed. Validation prompt strings were checked for exact overlap with training prompts. Each of three seeds used 48 optimizer steps with four examples per batch. Dense 867K, smaller dense 673K, Phase II direct x2, and H01 overlap-16/cycle-32 used the same task-specific training stream for each seed. Per-job checkpoints permit resumption.

The screen reports language-model validation loss, perplexity, relational answer accuracy, runtime, memory, and the held-out count. Mean answer accuracy over the seven tasks was 0.245 for dense 867K, 0.250 for smaller dense, 0.256 for Phase II direct x2, and 0.255 for H01. This aggregate mixes tasks with different chance levels and is only descriptive.

| Task | Dense 867K | Smaller dense | Phase II direct x2 | H01 |
|---|---:|---:|---:|---:|
| Associative recall | 0.125 | 0.188 | 0.135 | 0.135 |
| Multi-hop | 0.156 | 0.156 | 0.156 | 0.161 |
| Transitive inference | 0.495 | 0.495 | 0.536 | 0.536 |
| Compositional reasoning | 0.130 | 0.130 | 0.130 | 0.130 |
| Long-range dependency | 0.146 | 0.135 | 0.156 | 0.146 |
| Variable binding | 0.115 | 0.125 | 0.115 | 0.115 |
| Graph relationship | 0.547 | 0.521 | 0.563 | 0.563 |

The nominal chance levels are approximately 0.125 for eight-way recall and variable binding, 0.2 for five-node multi-hop, 0.25 for four-way composition, and 0.5 for the binary inference tasks. Most results are near or below chance after this short budget. These observations do not establish relational learning or preservation. They also do not show that larger dense models acquire capabilities inaccessible to smaller models.

## Open measurements from the first 867K report

At the time of the first 867K report, the screen was limited to 867K and no representation diagnostics had been measured. The later 25.337M CKA and update-rank evidence is documented below. Update-rank values from other CHIMERA tests are not substitutes for representation preservation.

Relational accuracy is evaluated on independent structures, but the task generator and query format are still a controlled synthetic benchmark. Fresh-seed and longer-budget confirmation is required before capability comparisons. No relational Pareto winner is selected.

Raw rows and checkpoints are in `SYNAPSE_867K.jsonl` and `synapse_checkpoints`. The derived tables are `SYNAPSE_RELATIONAL_CURVES.csv`, `SYNAPSE_RELATIONAL_PARETO.csv`, and `SYNAPSE_SUMMARY.json`.

## Representation diagnostics on the 867K checkpoints

The follow-up pass compares layer activations from the same held-out prompts. It uses linear CKA on 512 sampled token positions per FFN-normalization layer and computes in FP64. Each alternative has 21 paired task/seed rows. H01 overlap copies are averaged into unique parent rows before computing the effective rank of the FFN input-projection update.

| Comparison to dense 867K | Mean layer CKA | Across-row SD | Mean FFN update effective rank |
|---|---:|---:|---:|
| Smaller dense 673K | 0.6901 | 0.0596 | 67.13 |
| Phase II direct x2 | 0.9538 | 0.0163 | 75.91 |
| H01 overlap-16/cycle-32 | 0.9553 | 0.0158 | 75.83 |

This suggests that, under the short screen and sampled prompts, Phase II and H01 activations remain closer to dense 867K activations than the smaller model does. It does not establish relational capability preservation. CKA is sensitive to representation geometry and can be high when answer accuracy is poor. The effective-rank statistic covers one projection family and is not a whole-model rank certificate. Raw diagnostics are in `SYNAPSE_REPRESENTATIONS.jsonl`, with aggregates in `SYNAPSE_REPRESENTATION_SUMMARY.json`.

## 6.589M relational stage

The resumable `SYNAPSE_6_589M.jsonl` queue completed 84 jobs. It compares a 6,589,384-parameter dense parent, a 5,117,056-parameter smaller dense control, Phase II direct x2, and H01 overlap-16/cycle-32. It uses seven held-out task generators, three paired seeds, 48 optimizer steps, 192 examples and 12,288 padded token positions per job. Each job saved model and optimizer state. The runtime includes graph-bearing periodic validation in this first pass, so runtime is explicitly preliminary and should not be used for matched-speed claims.

Across all task/seed rows, mean relational answer accuracy was 0.3170 for dense 6.589M, 0.4010 for smaller dense 5.117M, 0.2783 for Phase II direct x2, and 0.2746 for H01. The smaller dense advantage is heavily influenced by multi-hop results and does not generalize uniformly across the seven tasks. Mean loss was 0.8588, 0.7922, 0.8782 and 0.8796 respectively. These descriptive averages are not a capability or speed qualification.

## 25.337M relational stage

The corrected no-gradient validation queue `SYNAPSE_25_337M.jsonl` completed all 84 jobs. It compares a 25,337,056-parameter dense parent, a 19,570,768-parameter smaller dense control, Phase II direct x2 and H01 overlap-16/cycle-32. All use 48 steps, 192 examples, 12,288 padded token positions and the same task/seed-specific stream. Peak reserved VRAM was approximately 381 MiB for the smaller control and 516 MiB for full-width modes. The maximum observed allocated amount was about 440 MiB for H01.

| Mode | Mean relational accuracy | Mean LM validation loss | Mean measured seconds | Peak allocated VRAM |
|---|---:|---:|---:|---:|
| Dense 25.337M | 0.2961 | 0.9175 | 24.50 | 416 MiB |
| Smaller dense 19.571M | 0.2783 | 0.9143 | 22.65 | 330 MiB |
| Phase II direct x2 | 0.2708 | 0.9147 | 26.26 | 413 MiB |
| H01 overlap-16/cycle-32 | 0.2716 | 0.9111 | 29.97 | 420 MiB |

Across tasks the larger dense model does not dominate consistently. H01 has slightly higher pooled answer accuracy than Phase II but lower than dense, and its mean runtime is higher. These short equal-token runs do not establish matched-capability acceleration. The scalar averages conceal substantial task and seed variation, so the all-stage Pareto file retains task-level rows.

On the 25.337M checkpoints, mean linear CKA against the dense parent was 0.4556 for smaller dense, 0.5200 for Phase II and 0.5165 for H01. Mean effective rank of the reconstructed FFN input-projection updates was 324.8, 400.5 and 400.6 respectively. CKA and update rank are diagnostics of representation geometry and one projection family. They do not establish retained relational skill or unrestricted whole-model update rank.

Feature-wise activation correlation matrices were compared at 25.337M for same-width Phase II and H01 checkpoints. Mean cosine similarity of four layer correlation matrices to dense was 0.6867 for Phase II and 0.6794 for H01 across 21 task/seed pairs each. Mean relative Frobenius errors were 0.909 and 0.917. This indicates noticeable covariance-structure differences alongside the CKA observations. The lower-dimensional control has a different feature dimension, so no direct feature-matrix comparison was made for it. Raw rows are in `SYNAPSE_ACTIVATION_CORRELATION_25M.jsonl`.

Two cross-fragment interaction probes were added at 867K. On same-batch gradients restricted to the duplicated 16-channel overlap, the mean cosine between H01 branch gradients was 0.870 across 21 task/seed pairs, with a 0.701–0.973 range. A central finite-difference mixed-Hessian-vector probe perturbed fragment 0 and measured the resulting gradient change in fragment 1. Across 21 seeded directions, cross-HVP norm divided by the baseline fragment-1 gradient norm averaged 5.05, with a 3.52–10.14 range. The Hessian estimate is direction- and epsilon-dependent and uses one small held-out batch. It indicates nonzero local coupling for this probe, but it is not a full Hessian spectrum or a convergence guarantee. Raw rows are in `SYNAPSE_FRAGMENT_GRADIENTS_867K.jsonl` and `SYNAPSE_CROSS_HESSIAN_867K_V2.jsonl`.

The evidence differs from 867K, where Phase II/H01 CKA was about 0.954–0.955 and the smaller control CKA was 0.690. Size-stage differences and training trajectories prevent direct interpretation as a monotonic size effect.

The held-out prompt strings are disjoint from training strings, but the generator reuses a finite symbol alphabet and task templates. This is weaker than a holdout with disjoint relationship topologies or compositional rules, so memorization has not been ruled out. Feature activation-correlation matrices were measured at 25.337M for same-width Phase II and H01, but not for the smaller control or at other sizes. The gradient and Hessian measurements are scoped probes at 867K, so broader interaction coverage, matched-capability acceleration and fresh-seed confirmation remain open qualification gates.

No 124M run was attempted. The verified MX450 exposes 2,048 MiB. A conventional 124M FP32 Adam run needs at least 16 bytes per parameter for weights, gradients and two optimizer moments, about 1.85 GiB before activations, temporary workspaces or allocator reserve. The current benchmark uses a four-block byte Transformer and does not instantiate the 124M GPT-2 parent. The local GPT-2 checkpoint/import blocker recorded in COLOSSEUM remains. A faithful 124M comparison therefore requires architecture and checkpoint restoration plus an explicitly qualified offload or activation-checkpointing setup.

`SYNAPSE_PARETO_ALL_STAGES.csv` contains task-level runtime, allocated/reserved memory, validation loss and relational accuracy for 867K, 6.589M and 25.337M. It flags the 6.589M timing protocol as preliminary. `SYNAPSE_RELATIONAL_CURVES_ALL_STAGES.csv` preserves each seed-level point for accuracy, loss, perplexity, runtime, memory and exposure. `SYNAPSE_REPRESENTATIONS_25M_V2.jsonl` and `SYNAPSE_REPRESENTATION_SUMMARY_25M.json` contain the consistent FP64 CPU-Gram CKA and update-rank pass. The earlier `SYNAPSE_REPRESENTATIONS_25M.jsonl` is retained as interrupted mixed implementation evidence. `SYNAPSE_ACTIVATION_CORRELATION_25M.jsonl` contains feature correlation comparisons. `SYNAPSE_FRAGMENT_GRADIENTS_867K.jsonl` and `SYNAPSE_CROSS_HESSIAN_867K_V2.jsonl` preserve the scoped cross-fragment probes.

