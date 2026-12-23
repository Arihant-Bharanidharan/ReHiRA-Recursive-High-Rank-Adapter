# Operation NATURAL SELECTION

Fifteen alternatives were screened on one fixed two-layer parent MLP with
paired seeds, equal token exposure, one integrated parent state, and no
ensemble inference. The Phase II implementation was not modified.

Three candidates passed the exploratory 20% validation-loss gate:

| Candidate | Screen relative degradation | Equal-token speedup |
|---|---:|---:|
| Consensus optimization | 2.93% | 0.17× |
| Overlap square | 13.69% | 0.68× |
| Adaptive interaction | 17.44% | 0.39× |

Each finalist received independent geometry and reconciliation tuning, then
five fresh confirmation seeds. None reached the dense model's final loss in a
way that also produced acceleration. The highest-quality finalist remained
slower than dense. Under the tournament rule, Phase II remains champion.

The other twelve candidates were rejected as alternative failures because they
exceeded the 20% exploratory degradation gate in this controlled parent task.
Those failures do not regress or falsify Phase II.

The tournament is a screening result, not a language-model benchmark. Its
parent architecture is a small MLP. Full GPT-2 and MX450 qualification remain
separate requirements.
