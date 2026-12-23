"""Architectural constitution and exact parameter-space fragmentation.

Fragments are storage/update views of one parent state.  They never own a
forward function.  Reconstruction returns the original state-dict schema, so
the standard parent implementation remains the only inference path.
"""
from __future__ import annotations
import json, math, hashlib
from pathlib import Path
from typing import Mapping
import torch


def _balanced(total: int, x: int) -> list[int]:
    q, r = divmod(total, x)
    return [q + (i < r) for i in range(x)]


def build_manifest(state: Mapping[str, torch.Tensor], x: int, overlap: int = 0) -> dict:
    if x < 1:
        raise ValueError("x must be positive")
    names = list(state)
    total = sum(int(state[k].numel()) for k in names)
    sizes = _balanced(total, x)
    starts = [0]
    for n in sizes:
        starts.append(starts[-1] + n)
    fragments = [[] for _ in range(x)]
    cursor = 0
    for name in names:
        n = int(state[name].numel())
        a, b = cursor, cursor + n
        for i in range(x):
            lo, hi = max(a, starts[i]), min(b, starts[i + 1])
            if hi > lo:
                fragments[i].append({"tensor": name, "start": lo - a,
                                     "stop": hi - a, "global_start": lo,
                                     "global_stop": hi})
        cursor = b
    # Optional boundary duplication is explicit and never silently counted as
    # coverage.  It is disabled for the qualified non-overlapping path.
    if overlap:
        for i in range(x - 1):
            if fragments[i] and fragments[i + 1]:
                src = fragments[i][-1]
                dup = dict(src, duplicated_from=i)
                fragments[i + 1].append(dup)
    coverage = sum(e["stop"] - e["start"] for f in fragments for e in f
                   if "duplicated_from" not in e)
    duplicated = sum(e["stop"] - e["start"] for f in fragments for e in f
                     if "duplicated_from" in e)
    return {
        "version": "IV.1", "x": x, "tensor_count": len(names),
        "parameter_count": total, "fragment_parameter_counts": sizes,
        "coverage": coverage, "overlap_parameters": duplicated,
        "overlap_overhead": duplicated / total if total else 0.0,
        "architecture": "parent state-dict schema",
        "inference": "single reconstructed parent",
        "fragments": fragments,
        "tensors": {k: {"shape": list(state[k].shape), "dtype": str(state[k].dtype)}
                    for k in names},
    }


def split_state(state: Mapping[str, torch.Tensor], manifest: dict) -> list[dict[str, list[torch.Tensor]]]:
    out = [{"__manifest__": []} for _ in range(manifest["x"])]
    for i, entries in enumerate(manifest["fragments"]):
        for e in entries:
            t = state[e["tensor"]].reshape(-1)[e["start"]:e["stop"]].detach().clone()
            out[i].setdefault(e["tensor"], []).append(t)
            out[i]["__manifest__"].append(e)
    return out


def join_state(fragments: list[dict], manifest: dict, reference: Mapping[str, torch.Tensor]) -> dict:
    result = {k: v.detach().clone() for k, v in reference.items()}
    for name, meta in manifest["tensors"].items():
        target = result[name].reshape(-1)
        for i, entries in enumerate(manifest["fragments"]):
            at = 0
            for e in entries:
                if e["tensor"] != name:
                    continue
                value = fragments[i][name][at]
                at += 1
                if "duplicated_from" not in e:
                    target[e["start"]:e["stop"]].copy_(value)
        result[name] = target.view(tuple(meta["shape"]))
    return result


def validate_manifest(state: Mapping[str, torch.Tensor], manifest: dict) -> dict:
    expected = sum(int(v.numel()) for v in state.values())
    assert manifest["parameter_count"] == expected
    assert manifest["coverage"] == expected
    assert manifest["overlap_parameters"] == 0
    assert sum(manifest["fragment_parameter_counts"]) == expected
    assert manifest["x"] >= 1
    return {"qualified": True, "parameter_count": expected,
            "x": manifest["x"], "overlap_overhead": manifest["overlap_overhead"]}


def digest_state(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in state:
        h.update(k.encode())
        h.update(state[k].detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
