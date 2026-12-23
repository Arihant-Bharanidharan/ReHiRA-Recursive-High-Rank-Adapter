"""Resumable CUDA training for modes present in the protected Phase II code."""
import json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path.insert(0, str(ROOT / "experiments" / "convergence"))
sys.path.insert(0, str(ROOT / "src"))
from common import corpus
from serial import run as phase2_run

OUT = ROOT / "results" / "colosseum" / "cuda_phase2_variants.jsonl"
SEEDS = (17, 37, 73)
MODES = [("direct_x2", 128, 2, "direct"), ("direct_x4", 128, 4, "direct"),
         ("variance_x2", 128, 2, "variance"), ("variance_x4", 128, 4, "variance"),
         ("mean_x2", 128, 2, "mean"), ("mean_x4", 128, 4, "mean"),
         ("correct_x2", 128, 2, "correct"), ("uneven_x2", 128, 2, "uneven"),
         ("compact_x2", 128, 2, "compact"), ("static_x2", 128, 2, "static"),
         ("rigl_x2", 128, 2, "rigl"), ("react_x2", 128, 2, "react"),
         ("magnitude_x2", 128, 2, "magnitude")]
JOBS = [(seed, label, d, x, mode) for label, d, x, mode in MODES for seed in SEEDS]

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected interpreter")
    data = corpus("verse")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            done.add((row["seed"], row["candidate"]))
    for seed, label, d, x, mode in JOBS:
        if (seed, label) in done:
            continue
        try:
            torch.cuda.synchronize()
            row = phase2_run(data, seed, d, x, mode, 12, save=False)
            torch.cuda.synchronize()
        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
            row = {"seed": seed, "candidate": label, "d": d, "x": x, "mode": mode,
                   "failure": type(exc).__name__, "reason": str(exc),
                   "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                   "queue_resumable": True}
            with OUT.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps(row), flush=True)
            continue
        row.update({"candidate": label, "device": torch.cuda.get_device_name(0),
                    "torch": torch.__version__, "cuda_build": torch.version.cuda,
                    "paired_seed": seed, "tokens_equal": row["tokens"] == 3072,
                    "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                    "analytical_flops_only": True, "queue_resumable": True})
        with OUT.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps({"seed": seed, "candidate": label, "params": row["params"],
                          "loss": row["loss"], "seconds": row["seconds"],
                          "estimated_flops": row["estimated_flops"], "vram": row.get("vram"),
                          "reserved": row.get("reserved")}), flush=True)

if __name__ == "__main__":
    main()
