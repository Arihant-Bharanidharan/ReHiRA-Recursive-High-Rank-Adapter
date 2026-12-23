# Track A · CORE_REPRODUCTION

Phase II remains the flagship REHiRA path. Its source is preserved in
`experiments/convergence/serial.py`, and the Phase II archive audit checked all
131 archived entries with zero mismatches. The existing verified Phase II
results report the following configuration-specific findings.

| Result | Reported value | Interpretation |
|---|---:|---|
| Overlap relative validation degradation | 0.64% | Five-seed four-branch serial experiment |
| Overlap equal-token time ratio | 1.33× | Same experiment and budget |
| Conventional Transformer matrix-work reduction | 52.67% | Separate experiment |
| Phase I equal-token acceleration | 1.73× | Earlier configuration |
| Phase I peak allocated VRAM reduction | 51.87% | Earlier configuration |

These values are preserved as separate measurements. They are not combined into
one claim. The overlap run executes an active branch and a peer branch and
shares interfaces, so it is a promising core mechanism with an independence
caveat. The post-hoc exact-target extension favored dense timing, which is why
the result remains exploratory.

The current machine exposes the MX450 through `nvidia-smi`, but the established
Python interpreter contains CPU-only PyTorch. A fresh CUDA reproduction was
therefore blocked and no new GPU number is asserted. CPU reconstruction and
mathematical controls are reported separately.

Reproduction command when the verified CUDA environment is available:

```powershell
$env:PYTHONPATH = "$PWD/src"
python experiments/convergence/verify.py
python experiments/convergence/overlap.py
python experiments/convergence/analysis.py
```
