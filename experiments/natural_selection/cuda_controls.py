"""Resumable CUDA controls using the archived Phase II implementation."""
import hashlib, json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path.insert(0, str(ROOT / "experiments" / "convergence"))
sys.path.insert(0, str(ROOT / "src"))
from common import corpus
from serial import run as phase2_run

OUT = ROOT / "results" / "colosseum" / "cuda_controls.jsonl"
SEEDS = (17, 37, 73)
JOBS = [(seed, "dense_parent", 128, 1, "dense") for seed in SEEDS]
JOBS += [(seed, "phase2_direct_x2", 128, 2, "direct") for seed in SEEDS]
JOBS += [(seed, "smaller_dense", 112, 1, "dense") for seed in SEEDS]

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected interpreter")
    data = corpus("verse")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            done.add((row["seed"], row["control"]))
    for seed, label, d, x, mode in JOBS:
        if (seed, label) in done:
            continue
        torch.cuda.synchronize()
        row = phase2_run(data, seed, d, x, mode, 12, save=False)
        torch.cuda.synchronize()
        row.update({"control": label, "device": torch.cuda.get_device_name(0),
                    "torch": torch.__version__, "cuda_build": torch.version.cuda,
                    "token_stream": "Phase II verse corpus with paired seed", "queue_resumable": True})
        with OUT.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps({"seed": seed, "control": label, "params": row["params"],
                          "steps": row["steps"], "loss": row["loss"], "seconds": row["seconds"],
                          "allocated_bytes": row.get("allocated_bytes"),
                          "reserved_bytes": row.get("reserved_bytes")}), flush=True)

if __name__ == "__main__":
    main()
