# Cross-Fragment Coupling

For a parameter vector split into masks `P_i`, the reported diagnostic is

`c_off = ||H_off||_F / ||H||_F`,

where `H_off` contains Hessian blocks `H_ij` for `i != j`. It measures curvature
mass crossing ownership boundaries. It is not a probability, a causal fraction,
or a proof that every cross-block product is indispensable.

Phase IV measured `c_off = 0.9266` in the controlled residual system. Other
stages were lower, so the result is architecture-dependent. A high value means
that independent local curvature cannot generally be represented by diagonal
fragment updates alone. A low value would permit block-local approximations,
but still would not establish useful language-model convergence.

The practical tests are interaction ablation, cached-boundary staleness,
periodic global reconciliation, and accumulated functional error. Phase V's
square-block control shows the basic tradeoff. Omitting interactions reduces
products, but the output error grows sharply. The next qualified mechanism must
measure error after each reconciliation interval and charge cache generation,
communication, and integration.
