"""Shape/FLOP profiler pass, separate from the unprofiled timing queue."""
import json, os, sys
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path[:0] = [str(ROOT / "experiments" / "convergence"), str(ROOT / "src")]
from common import corpus
from serial import run as phase2_run

OUT = ROOT / "results" / "colosseum" / "cuda_profiler_stage3.json"
JOBS = [("dense_parent", 720, 1, "dense"), ("mean_x2", 720, 2, "mean"),
        ("variance_x2", 720, 2, "variance"), ("correct_x2", 720, 2, "correct"),
        ("direct_x2", 720, 2, "direct"), ("uneven_x2", 720, 2, "uneven")]

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    data = corpus("verse")
    rows = []
    for name, d, x, mode in JOBS:
        try:
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                         record_shapes=True, with_flops=True) as prof:
                row = phase2_run(data, 991, d, x, mode, 2, save=False)
            torch.cuda.synchronize()
            events = []
            for e in prof.key_averages(group_by_input_shape=True):
                if any(k in e.key.lower() for k in ("mm", "matmul", "bmm", "linear", "attention")):
                    events.append({"operator": e.key, "calls": e.count, "input_shapes": e.input_shapes,
                                   "profiler_flops": int(getattr(e, "flops", 0) or 0),
                                   "cpu_time_total_us": e.cpu_time_total,
                                   "cuda_time_total_us": getattr(e, "cuda_time_total", None)})
            rows.append({"candidate": name, "d": d, "x": x, "steps": 2,
                         "profiled_tokens": row["tokens"], "profiler_flops_sum": sum(e["profiler_flops"] for e in events),
                         "events": events, "profiler": "torch.profiler with_flops=True",
                         "device": torch.cuda.get_device_name(0), "note": "profile-only pass; do not use these runtimes"})
            print(json.dumps({"candidate": name, "profiler_flops_sum": rows[-1]["profiler_flops_sum"],
                              "events": len(events)}), flush=True)
        except Exception as exc:
            rows.append({"candidate": name, "d": d, "x": x, "failure": type(exc).__name__,
                         "reason": str(exc), "profiler": "torch.profiler with_flops=True"})
            print(json.dumps(rows[-1]), flush=True)
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf8")

if __name__ == "__main__":
    main()
