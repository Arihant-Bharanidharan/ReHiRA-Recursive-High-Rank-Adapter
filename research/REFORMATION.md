# REHiRA Phase IV · Operation REFORMATION

## Status

The architectural lockdown foundation is implemented under
`experiments/reformation/`. Phase II is restored as the primary development
foundation through `experiments/convergence/serial.py`. Phase III remains
preserved as a diagnostic control.

The archive audit completed with 131 Phase II entries checked and zero content
mismatches. The four historical documents that were extended still contain
their original archive bytes.

## Architectural correction

The Phase II serial implementation owns FFN channel parameter blocks and
concatenates them into one dense FFN during the parent forward pass. Its final
call is `Model(...)(ids, j=None)`. It has one tokenizer, one graph, one output
projection, and one parameter state.

The Phase III `engine.py` implementation stores a two-dimensional bank of
complete predictor states. Its `reduce_logits` function averages predictions
from those states. That is an ensemble control. It does not satisfy the Phase
IV reconstructed-parent definition, so it is excluded from the primary
implementation while retaining all negative evidence.

## Architectural constitution

`constitution.py` provides a decomposition manifest with tensor identifiers,
shapes, ownership spans, coverage, overlap count, and overhead. The qualified
non-overlapping path requires

`sum(fragment parameters) = parent parameters`

and reconstructs the original state-dict schema. Fragments do not expose a
forward method. Inference is always performed by the reconstructed parent.

## Controlled systems

`controlled.py` defines stages A through F for a linear map, multilayer linear
network, nonlinear MLP, residual network, attention block, and conventional
Transformer. It measures local-versus-dense update error, gradient alignment,
update magnitude mismatch, and exact off-diagonal Hessian mass. The distinct
local batches make the diagnostic error term explicit. These are diagnostics,
not a production training claim.

## Operation RESURRECTION II

`resurrection.py` implements R0 exact split/rejoin, R1 controlled ownership
perturbation, R2 independent single-step masked updates, R3 matched dense
single-step update, R4 multi-step local updates, R5 recursive additive
reconciliation, and R6-R8 functional evaluation and standard GPT-2 export.
The R0 result is a structural control. It is not evidence that fragmented
pretraining has learned a reconstruction.

## Executed evidence

The established interpreter was located at
`C:\Users\B.Shanker\AppData\Local\Programs\Python\Python312\python.exe`.
It imports `torch 2.6.0+cpu`. The host has an NVIDIA GeForce MX450, but this
interpreter reports `torch.cuda.is_available() == false`, so GPU timing and
VRAM saturation remain unmeasured.

Stages A-F completed. Relative reconstructed-update error was below 3e-9 in
all six systems. The largest measured off-diagonal Hessian Frobenius share was
0.9266 in the residual system, which is evidence that cross-fragment coupling
can be substantial even when a one-step masked update is numerically close.

Resurrection II completed R0-R8. R0 was bitwise exact for X=1, 2, 4 and 8.
The GPT-2 state contains 124,439,808 parameters. R8 loaded the integrated state
through the standard forward function and produced logits with shape
1×128×50,257. R5 was an additive recursive reconciliation probe, so it is
reported as partial high-rank qualification rather than a completed high-rank
result.

Quadratic Recovery completed as a separate Stage-A single-parent study. Its
balanced row ownership preserved exact FLOP count at every X. The measured CPU
speedup fit was `S(X) = 1.223 X^-0.860`, so the experiment falsified quadratic
savings for this executable graph. That result is a limitation of row
partitioning, not a claim that every possible REHiRA mechanism is impossible.
