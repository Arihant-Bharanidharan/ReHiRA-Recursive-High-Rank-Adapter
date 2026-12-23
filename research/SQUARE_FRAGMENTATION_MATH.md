# Square Fragmentation Mathematics

Let `N = n²` for one square matrix and let `q` divide each matrix axis. The
total fragment count is `X = q²`, while each tile has shape `(n/q) × (n/q)`.

For a parent product `Y = XWᵀ`, the exact square-grid decomposition is

`Y[i] = Σ_j X[:, j] W[i, j]ᵀ`.

All q² block products are required for exact output. Their arithmetic sum is

`q² · B · (n/q) · (n/q) = Bn²`,

the same leading work as the parent product. Square geometry alone gives no
speedup. It only changes scheduling and memory residency.

If only k blocks per output block are selected, the interaction fraction is
`k/q`, but the omitted terms create functional error. The Phase V control
measured exact full-grid reconstruction at approximately 2.24e-7 relative
output error. Selective interaction produced at least 0.676 relative output
error in the tested setting.

For a claimed `X²` speedup, another mechanism must reduce the number of block
products or their dimensions while preserving the omitted cross-block effect.
That mechanism needs its own error and auxiliary-cost bound.
