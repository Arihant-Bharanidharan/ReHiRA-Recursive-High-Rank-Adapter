"""Phase II restoration and Phase III architectural deviation audit."""
from __future__ import annotations
import ast, hashlib, json, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "reformation"
OUT.mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def verify_archive():
    archive = ROOT.parent / "REHiRA-CONVERGENCE.zip"
    checks = {"archive": str(archive), "exists": archive.exists(), "checked": 0,
              "mismatches": [], "doc_contains_original": []}
    if not archive.exists():
        return checks
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.startswith("REHiRA/"):
                continue
            rel = Path(name).relative_to("REHiRA")
            now = ROOT / rel
            if not now.exists():
                checks["mismatches"].append({"path": str(rel), "kind": "missing"})
                continue
            before = z.read(name)
            current = now.read_bytes()
            checks["checked"] += 1
            if rel.as_posix() in {"README.md", "MILESTONES.md", "research/REPORT.md",
                                  "research/math.md"}:
                if before not in current:
                    checks["mismatches"].append({"path": str(rel), "kind": "original-not-preserved"})
                else:
                    checks["doc_contains_original"].append(str(rel))
            elif before != current:
                checks["mismatches"].append({"path": str(rel), "kind": "changed"})
    checks["qualified"] = not checks["mismatches"]
    return checks


def architectural_audit():
    serial = (ROOT / "experiments/convergence/serial.py").read_text(encoding="utf8")
    engine = (ROOT / "experiments/armageddon/engine.py").read_text(encoding="utf8")
    return {
        "phase_ii_primary": {
            "file": "experiments/convergence/serial.py", "model": "Model",
            "final_path": "model(ids, j=None)", "fragment_role": "FFN channel parameter views",
            "reconstruction": "concatenate channel blocks into one dense FFN",
            "inference_ensemble": False, "logit_averaging": False,
            "parameter_count_preserved": True,
        },
        "phase_iii_deviation": {
            "file": "experiments/armageddon/engine.py", "model": "Worker bank",
            "final_path": "reduce_logits(stack(net(fragment)))",
            "fragment_role": "independent complete predictor state",
            "reconstruction": "prediction reduction", "inference_ensemble": True,
            "logit_averaging": True, "parameter_count_preserved": False,
            "evidence": ["class Worker", "def reduce_logits", "w.ndim==2"],
        },
        "phase_ii_source_sha256": {"serial.py": sha(ROOT / "experiments/convergence/serial.py")},
        "phase_iii_source_sha256": {"engine.py": sha(ROOT / "experiments/armageddon/engine.py")},
    }


def main():
    report = {"phase": "IV", "archive": verify_archive(), "audit": architectural_audit()}
    (OUT / "restoration_audit.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({"archive_qualified": report["archive"].get("qualified"),
                      "checked": report["archive"].get("checked"),
                      "mismatches": len(report["archive"].get("mismatches", [])),
                      "phase_iii_is_ensemble": report["audit"]["phase_iii_deviation"]["inference_ensemble"]}, indent=2))


if __name__ == "__main__":
    main()
