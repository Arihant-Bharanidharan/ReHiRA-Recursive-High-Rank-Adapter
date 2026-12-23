# High-Rank Qualification

The Phase V high-rank control compares a direct full-rank update `ΔW` with

`ΔW = α W ⊙ (BA) + β CD`.

The factor products can be numerically full-rank after addition, but their
independent degrees of freedom are bounded by the factor sizes. Norm correction
removes systematic magnitude mismatch. It does not restore directions absent
from the factor parameterization.

Overlapping ownership was normalized by reciprocal ownership weights. The
overlap count and overhead are recorded in `high_rank_qualification.json`.
This prevents duplicated boundary updates from being silently counted twice.

This is an integration qualification, not a language-model quality result.
The final GPT-2 R8 path remains the original state-dict architecture and uses
one standard forward function.
