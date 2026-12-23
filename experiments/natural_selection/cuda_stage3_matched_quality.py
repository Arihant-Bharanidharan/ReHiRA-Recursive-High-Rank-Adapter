"""Matched-quality continuation against paired dense 12-step losses."""
import json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path[:0] = [str(ROOT / "experiments" / "convergence"), str(ROOT / "src")]
from common import corpus
from serial import run as phase2_run

BASE = ROOT / "results" / "colosseum"
DENSE = BASE / "cuda_stage3_25m.jsonl"
OUT = BASE / "cuda_stage3_matched_quality.jsonl"
SEEDS = (201, 211, 223, 227, 229)
CANDIDATES = [("mean_x2", 2, "mean"), ("variance_x2", 2, "variance"),
              ("correct_x2", 2, "correct"), ("direct_x2", 2, "direct"),
              ("uneven_x2", 2, "uneven")]

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    target = {}
    for line in DENSE.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r.get("candidate") == "dense_parent" and r.get("seed") in SEEDS:
            target[r["seed"]] = r
    if set(target) != set(SEEDS):
        raise RuntimeError("paired dense 12-step targets are incomplete")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["candidate"]))
    data = corpus("verse")
    # One unmeasured CUDA warm-up, then one worker for the whole queue.
    phase2_run(data, 997, 128, 1, "dense", 2, save=False)
    torch.cuda.synchronize()
    for name, x, mode in CANDIDATES:
        for seed in SEEDS:
            if (seed, name) in done:
                continue
            try:
                row = phase2_run(data, seed, 720, x, mode, 96, save=False)
                torch.cuda.synchronize()
                tgt = float(target[seed]["loss"])
                first = next((h for h in row["history"] if h["loss"] <= tgt), None)
                matched_seconds = first["elapsed"] if first else None
                dense_seconds = float(target[seed]["seconds"])
                row.update({"candidate": name, "target_dense_loss": tgt,
                            "matched": first is not None,
                            "matched_step": first["step"] if first else None,
                            "matched_tokens": first["step"] * 256 if first else None,
                            "matched_seconds": matched_seconds,
                            "matched_quality_speedup": dense_seconds / matched_seconds if matched_seconds else None,
                            "dense_reference_seconds": dense_seconds,
                            "device": torch.cuda.get_device_name(0),
                            "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                            "queue_resumable": True})
            except Exception as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                row = {"seed": seed, "candidate": name, "failure": type(exc).__name__, "reason": str(exc),
                       "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                       "queue_resumable": True}
            with OUT.open("a", encoding="utf8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            print(json.dumps({"seed": seed, "candidate": name, "target": row.get("target_dense_loss"),
                              "matched": row.get("matched"), "step": row.get("matched_step"),
                              "matched_seconds": row.get("matched_seconds"),
                              "speedup": row.get("matched_quality_speedup"), "failure": row.get("failure")}), flush=True)

if __name__ == "__main__":
    main()
