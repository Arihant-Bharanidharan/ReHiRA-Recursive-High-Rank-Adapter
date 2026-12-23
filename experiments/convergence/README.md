# Reproducing Operation CONVERGENCE

Run in a fresh copy of the repository with the Phase I inputs and results. The original reproduction instructions cover PyTorch and the data fetcher. Here Python **3.12.6** is also the source corpus. Use the standard library files from that release with the hashes recorded in results/convergence/corpus.json. Line endings are normalized. The scripts use local files only.

Retain the existing results directory as evidence. For a new run move results/convergence to a separate archive first, retaining a copy of corpus.json in the new folder if you want the input drift check. Files under results outside that folder belong to Phase I. Each stage appends JSONL rows and skips completed job keys for interrupted runs. Use a fresh result folder for changed code or settings. One GPU worker at a time.

~~~powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"
$env:OPENBLAS_NUM_THREADS = '2'
& $py benchmarks/fetch.py
& $py experiments/convergence/screen.py
& $py experiments/convergence/serial.py pilot
& $py experiments/convergence/serial.py scale
& $py experiments/convergence/serial.py sparse
& $py experiments/convergence/check.py
& $py experiments/convergence/confirm.py
& $py experiments/convergence/diagnostics.py
& $py experiments/convergence/recovery.py
& $py experiments/convergence/retest.py
& $py experiments/convergence/overlap.py
& $py experiments/convergence/timing.py
& $py experiments/convergence/analysis.py
& $py experiments/convergence/plot.py
& $py experiments/convergence/verify.py
~~~

The recorded run used Windows, Python 3.12.6 and CUDA PyTorch 2.6.0+cu124 with NumPy 2.5.2 and psutil 7.2.2. Analysis used the host NumPy 2.1.1 and Matplotlib 3.10.3. GPU memory peaks are PyTorch allocated tensors and reserved cache in bytes. Individual clocks include initialization, train batches, validation and integration. Shared corpus construction and process startup happen before the trial. One warm-up precedes each major session. Disk persistence follows the last validation. The checkpoint write and hash time is a separate archive_s field. No CPU weight offload occurs during training. Scale and sparse shared a process, as did unit tests, confirmation and gradient diagnostics. The numerical record is more portable than wall-clock timing.

## Where the evidence lives

- [Design settings](../../configs/convergence.json) and [held-out criteria](../../configs/qualification.md)
- [Phase II report](../../research/CONVERGENCE.md) and [mathematical notes](../../research/convergence_math.md)
- [Aggregates](../../results/convergence/summary.csv) and [paired budgets](../../results/convergence/paired.csv)
- [Scaling coefficients](../../results/convergence/fits.json) and [residuals](../../results/convergence/residuals.csv)
- [Recovery summary](../../results/convergence/recovery_summary.csv)
- [Checkpoint directory](../../results/convergence/checkpoints) with selected integrated and sparse final models. Checkpoints contain model weights and any masks. They support inference and verification. Optimizer resume state is outside the snapshot. Other trials retain the seed and full validation history.

To restore a model from a serial trial, run Python with both src and experiments/convergence on the module search path. Read the metadata row whose checkpoint field matches the filename stem.

~~~python
from serial import Model
from safetensors.torch import load_file
from common import R
model = Model(row["d"], row["x"], row["mode"])
model.load_state_dict(load_file(str(R/"checkpoints"/(row["checkpoint"]+".safetensors"))))
model.eval()
# Calling model(ids) with no shard index evaluates the integrated predictor.
~~~

The optional telemetry file samples wall-clock timestamp, temperature, used MiB, GPU utilization percent, graphics clock MHz and board power via nvidia-smi. It spans part of the campaign only. Telemetry rates depend on the host. There is no power estimate when the board reports N/A.
