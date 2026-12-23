# QUADRATIC RECOVERY

This study tests the missing factor under an architectural constitution. The
parent is one `n × n` linear layer. A fragment owns balanced output rows,
computes its row slice from cached parent input, and copies the update back into
the one parent tensor. The final object retains the original shape and
parameter count. No fragment is used for inference and no predictions are
combined.

## Cost limitation

For row ownership, the forward and backward matrix work is proportional to

`sum_i 6 B n r_i = 6 B n²`

because the row widths `r_i` sum to `n`. Fragment count changes scheduling and
memory residency, but it does not remove the matrix arithmetic. The ideal law
`S(X) = X²` therefore cannot follow from row partitioning alone. It requires a
different graph whose local matrix dimensions shrink in more than one axis,
plus a proof that the missing cross-axis interactions are recovered during
integration.

The executable study is in `results/reformation/quadratic_recovery.json`. It
reports dense parameter-time fits, measured fragment-sum speedups, exact FLOP
accounting, optimizer-state bytes, activation bytes, and offload bytes. The
reported speedup exponent is a CPU measurement of this particular controlled
regime. It is not a GPU or general training law.

## Hardware boundary

The host has an NVIDIA GeForce MX450 with 2,048 MiB, but the established
interpreter exposes `torch 2.6.0+cpu`. GPU timing, VRAM saturation, and
offloading acceleration are consequently unmeasured. The results keep those
quantities separate from the CPU architectural limitation.
