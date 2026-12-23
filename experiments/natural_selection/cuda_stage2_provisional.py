"""6.6M continuation for ten runnable protected Phase II modes.

This is explicitly provisional because the other 50-arena mechanisms have not
passed implementation-fidelity review. It does not claim a top-ten selection
from the full 50-candidate arena.
"""
import json, os, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path.insert(0, str(ROOT / "experiments" / "convergence"))
sys.path.insert(0, str(ROOT / "src"))
from common import corpus
import serial as phase2_module
phase2_run = phase2_module.run

OUT = ROOT / "results" / "colosseum" / "cuda_stage2_6_6m.jsonl"
SEEDS = (101, 131, 163)
D = 364
SMALL_D = 336
MODES = [("direct_x2", 2, "direct"), ("direct_x4", 4, "direct"),
         ("variance_x2", 2, "variance"), ("variance_x4", 4, "variance"),
         ("mean_x2", 2, "mean"), ("mean_x4", 4, "mean"),
         ("correct_x2", 2, "correct"), ("uneven_x2", 2, "uneven"),
         ("static_x2", 2, "static"), ("rigl_x2", 2, "rigl")]
JOBS = [(s, "dense_parent", D, 1, "dense") for s in SEEDS]
JOBS += [(s, "smaller_dense", SMALL_D, 1, "dense") for s in SEEDS]
JOBS += [(s, label, D, x, mode) for label, x, mode in MODES for s in SEEDS]

def capture_model():
    captured = {}
    original = phase2_module.Model
    class CaptureModel(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["model"] = self
            captured["initial"] = {k: v.detach().clone() for k, v in self.named_parameters()}
    phase2_module.Model = CaptureModel
    return captured, original

def rank_summary(model, initial):
    weights = torch.cat([part[0].detach() for part in model.parts[0]], dim=0)
    start = torch.cat([initial[f"parts.0.{i}.0"] for i in range(len(model.parts[0]))], dim=0)
    delta = (weights.double() - start.double()).cpu()
    sv = torch.linalg.svdvals(delta)
    if not sv.numel() or float(sv.max()) == 0.0:
        algebraic, effective = 0, 0.0
    else:
        algebraic = int((sv > sv.max() * 1e-6).sum())
        prob = sv / sv.sum().clamp_min(torch.finfo(torch.float64).tiny)
        effective = float(torch.exp(-(prob.square() * prob.clamp_min(torch.finfo(torch.float64).tiny).log()).sum()))
    changed = total = 0
    for name, p in model.named_parameters():
        diff = p.detach() != initial[name]
        changed += int(diff.sum().item())
        total += p.numel()
    return {"diagnostic_matrix": "first_layer_ffn_input_projection_update",
            "diagnostic_shape": list(delta.shape), "algebraic_rank": algebraic,
            "effective_rank": effective, "changed_parameter_fraction": changed / max(total, 1),
            "diagnostic_precision": "FP64"}

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected interpreter")
    data = corpus("verse")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["candidate"]))
    # One unrecorded warm-up removes CUDA context creation from measured jobs.
    torch.cuda.synchronize()
    phase2_run(data, 911, 128, 1, "dense", 2, save=False)
    torch.cuda.synchronize()
    for seed, label, d, x, mode in JOBS:
        if (seed, label) in done:
            continue
        original_model = phase2_module.Model
        try:
            torch.cuda.synchronize()
            captured, original_model = capture_model()
            row = phase2_run(data, seed, d, x, mode, 12, save=False)
            torch.cuda.synchronize()
            row["rank_diagnostics"] = rank_summary(captured["model"], captured["initial"])
            phase2_module.Model = original_model
            row.update({"candidate": label, "device": torch.cuda.get_device_name(0),
                        "torch": torch.__version__, "cuda_build": torch.version.cuda,
                        "paired_seed": seed, "tokens_equal": row["tokens"] == 3072,
                        "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                        "analytical_flops_only": True, "implementation_status": "protected_phase2_mode",
                        "queue_resumable": True})
        except Exception as exc:
            phase2_module.Model = original_model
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
        print(json.dumps({"seed": seed, "candidate": label, "params": row.get("params"),
                          "loss": row.get("loss"), "seconds": row.get("seconds"),
                          "vram": row.get("vram"), "failure": row.get("failure")}), flush=True)

if __name__ == "__main__":
    main()
