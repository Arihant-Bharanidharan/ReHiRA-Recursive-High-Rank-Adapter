# Reproducing Operation ARMAGEDDON

Run from the REHiRA repository root with the Phase II dependencies and data. The input CPython files and held-out module splits are verified against the Phase II corpus manifest. Run on a single CUDA GPU with at least 2 GB of device memory. Python 3.12, CUDA PyTorch 2.6.0 and safetensors were used for the recorded experiments. Matplotlib produces the figures.

Archive results/armageddon before a fresh run. Completed JSONL jobs are skipped by exact job key. Do not append changed implementations to an existing log.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"
& $py experiments/armageddon/autopsy.py
& $py experiments/armageddon/engine.py
& $py experiments/armageddon/train.py
& $py experiments/armageddon/transfer.py
& $py experiments/armageddon/baselines.py
& $py experiments/armageddon/exposure.py
& $py experiments/armageddon/confirm.py
& $py experiments/armageddon/check.py
& $py experiments/armageddon/analyze.py
& $py experiments/armageddon/compare.py
& $py experiments/armageddon/report.py
~~~

Run the GPU stages sequentially. The asynchronous two-stream variant is retained in the source for diagnosis but excluded from scheduled trials after it hung the GPU. It needs a timeout and stream dependency investigation before reuse. The captured-graph smoke test compares outputs and weight updates against ordinary eager execution. The four-branch Phase II scripts remain available under experiments/convergence.

The short sweep uses the Python validation modules, and the 256-step code comparison uses separate test modules. Verse uses the existing Tiny Shakespeare split. Seeds are specified in configs/armageddon.json. Trial times include setup, graph capture, active optimization, state transfers, reconstruction and full validation. Checkpoint archival is measured separately. Gate samples are recorded separately in conditions.jsonl. Event profiling uses instrumented hooks, and those stage intervals include launch gaps. All time measurements depend on laptop load and GPU clocks.

Selected safetensors checkpoints contain final model banks with per-file SHA-256 checksums in the JSONL. They provide inference weights. Optimizer state is not stored in those files. Raw history records loss and next-byte and word-start byte accuracy. The word-start metric is a simple held-out proxy, not a standard downstream language benchmark.

The [report](../../research/ARMAGEDDON.md), [mathematics](../../research/armageddon_math.md), [fits](../../results/armageddon/fits.json), [summary](../../results/armageddon/summary.csv) and [paired comparisons](../../results/armageddon/paired.csv) explain the results.
