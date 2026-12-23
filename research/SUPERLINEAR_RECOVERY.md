# Track C · SUPERLINEAR_RECOVERY

The square-block hypothesis was tested independently from the Phase II core.
Full q×q execution preserved one parent matrix and reproduced the parent output
to approximately 2.24e-7 relative error. It also retained the full interaction
count, so it did not create a speedup. Selective interaction reduced products
but introduced large output error, reaching at least 0.676 in the control.

The result is classified as ALTERNATIVE FAILURE for selective square-block
execution and HYPOTHESIS FALSIFICATION for the claim that square geometry alone
implies quadratic acceleration. It does not falsify Track A.

The current CPU timing environment cannot qualify MX450 memory saturation,
offloading, or CUDA kernel throughput. Those remain an EXPERIMENTAL BLOCKER.
The exact measured rows and architectural flags are in
`results/reformation/square_fragmentation.json`.
