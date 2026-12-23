"""Resumable 25.34M continuation for five available Phase II modes."""
import gc, json, os, subprocess, sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
os.environ.setdefault("REHIRA_DATA", str(ROOT.parents[1] / "work"))
sys.path.insert(0, str(ROOT / "experiments" / "convergence"))
sys.path.insert(0, str(ROOT / "src"))
import serial as phase2_module
from common import corpus

OUT = ROOT / "results" / "colosseum" / "cuda_stage3_25m.jsonl"
SEEDS = (201, 211, 223, 227, 229)
D, SMALL_D = 720, 640
MODES = [("mean_x2", 2, "mean"), ("variance_x2", 2, "variance"),
         ("correct_x2", 2, "correct"), ("direct_x2", 2, "direct"),
         ("uneven_x2", 2, "uneven")]
JOBS = [(s, "dense_parent", D, 1, "dense") for s in SEEDS]
JOBS += [(s, "smaller_dense", SMALL_D, 1, "dense") for s in SEEDS]
JOBS += [(s, name, D, x, mode) for name, x, mode in MODES for s in SEEDS]

def capture_model():
    captured = {}
    original = phase2_module.Model
    class CaptureModel(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["model"] = self
            captured["initial"] = {k: v.detach().cpu().clone() for k, v in self.named_parameters()}
    phase2_module.Model = CaptureModel
    return captured, original

def rank_summary(model, initial):
    current = torch.cat([part[0].detach().cpu() for part in model.parts[0]], dim=0).double()
    start = torch.cat([initial[f"parts.0.{i}.0"] for i in range(len(model.parts[0]))], dim=0).double()
    delta = current - start
    sv = torch.linalg.svdvals(delta)
    if not sv.numel() or float(sv.max()) == 0.0:
        algebraic, effective = 0, 0.0
    else:
        algebraic = int((sv > sv.max() * 1e-6).sum())
        prob = sv / sv.sum().clamp_min(torch.finfo(torch.float64).tiny)
        effective = float(torch.exp(-(prob * prob.clamp_min(torch.finfo(torch.float64).tiny).log()).sum()))
    changed = total = 0
    for name, p in model.named_parameters():
        changed += int((p.detach().cpu() != initial[name]).sum().item())
        total += p.numel()
    return {"diagnostic_matrix": "first_layer_ffn_input_projection_update",
            "diagnostic_shape": list(delta.shape), "algebraic_rank": algebraic,
            "effective_rank": effective, "changed_parameter_fraction": changed / max(total, 1),
            "diagnostic_precision": "FP64"}

def telemetry():
    try:
        q = "temperature.gpu,utilization.gpu,memory.used,clocks.current.graphics,clocks_throttle_reasons.active"
        p = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5, check=True)
        return p.stdout.strip()
    except Exception as exc:
        return f"unavailable:{type(exc).__name__}"

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in the selected interpreter")
    data = corpus("verse")
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf8").splitlines():
            r = json.loads(line)
            done.add((r["seed"], r["candidate"]))
    torch.cuda.synchronize()
    phase2_module.run(data, 991, 128, 1, "dense", 2, save=False)
    torch.cuda.synchronize()
    dense_720_ok = any(s == SEEDS[0] and name == "dense_parent" for s, name in done)
    for seed, label, d, x, mode in JOBS:
        if (seed, label) in done:
            continue
        if not dense_720_ok and label != "dense_parent":
            row = {"seed": seed, "candidate": label, "d": d, "x": x, "mode": mode,
                   "failure": "BLOCKED_DENSE_PARENT_OOM", "queue_resumable": True}
        else:
            original_model = phase2_module.Model
            captured = None
            try:
                torch.cuda.synchronize()
                captured, original_model = capture_model()
                row = phase2_module.run(data, seed, d, x, mode, 12, save=False)
                torch.cuda.synchronize()
                row["rank_diagnostics"] = rank_summary(captured["model"], captured["initial"])
                phase2_module.Model = original_model
                row.update({"candidate": label, "device": torch.cuda.get_device_name(0),
                            "torch": torch.__version__, "cuda_build": torch.version.cuda,
                            "paired_seed": seed, "tokens_equal": row["tokens"] == 3072,
                            "phase2_source_sha256": "be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882",
                            "analytical_flops_only": True, "implementation_status": "protected_phase2_mode",
                            "gpu_telemetry_csv": telemetry(), "queue_resumable": True})
            except Exception as exc:
                phase2_module.Model = original_model
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                row = {"seed": seed, "candidate": label, "d": d, "x": x, "mode": mode,
                       "failure": type(exc).__name__, "reason": str(exc),
                       "gpu_telemetry_csv": telemetry(), "queue_resumable": True}
                if label == "dense_parent" and seed == SEEDS[0]:
                    dense_720_ok = False
            finally:
                phase2_module.Model = original_model
                captured = None
                gc.collect()
                torch.cuda.empty_cache()
        if label == "dense_parent" and seed == SEEDS[0] and not row.get("failure"):
            dense_720_ok = True
        with OUT.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print(json.dumps({"seed": seed, "candidate": label, "params": row.get("params"),
                          "loss": row.get("loss"), "seconds": row.get("seconds"),
                          "vram": row.get("vram"), "reserved": row.get("reserved"),
                          "failure": row.get("failure"), "telemetry": row.get("gpu_telemetry_csv")}), flush=True)

if __name__ == "__main__":
    main()
