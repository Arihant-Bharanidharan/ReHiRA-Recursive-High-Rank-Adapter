# Phase II Computational Autopsy

The successful overlap result comes from the serial FFN-channel path, not from
combining complete model predictions. Each layer retains shared attention and
the parent readout. Fragment-owned FFN channel blocks are concatenated for the
integrated parent pass.

The work removed or deferred only the inactive FFN channel work during local
steps. Shared attention, embeddings, interfaces and validation remained. The
saved matrix-work reduction therefore applies to the measured conventional
Transformer configuration and cannot be generalized to all N or X.

The 0.64% overlap result also executes a peer branch and shares interfaces.
That improves short-budget learning, but weakens strict independence. The
post-hoc target extension reached the dense target later for every pair. The
correct conclusion is a core mechanism worth strengthening, with matched-
quality acceleration still unqualified.

Phase III's complete-predictor bank is excluded from the core autopsy because
its final operation averages fragment logits. Phase IV row fragmentation is a
negative control because a row partition preserves the parent GEMM arithmetic.
