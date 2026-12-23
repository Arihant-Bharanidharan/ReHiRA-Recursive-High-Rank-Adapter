# REHiRA — Recursive High-Rank Adaptation

REHiRA is a research program investigating fragmented optimization and weight-space integration for neural networks. The repository contains code, configurations, tests, research notes, and compact experimental records. Acceleration and capability preservation remain experimental hypotheses.

## Repository layout

- `src/` shared training and measurement utilities
- `experiments/` convergence, fragmentation, CHIMERA, ASYMPTOTE, and SYNAPSE runners
- `configs/` experiment settings and qualification notes
- `benchmarks/` benchmark fixtures and data descriptions
- `tests/` validation tests
- `research/` manuscript and operation reports
- `results/` compact logs and derived measurements

Large generated model checkpoints and array artifacts are excluded from this branch update. They remain in the local working directory. Python bytecode caches are excluded as well.

## Qualification status

The current evidence does not establish quadratic acceleration or a new champion. See `research/COLOSSEUM.md`, `research/REHiRA_ARXIV_DRAFT.md`, and the experiment reports under `results/chimera/` for measured outcomes and open gates.