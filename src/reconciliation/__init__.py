"""Controlled channel drift with optional paired calibration."""
import torch

def drift(w,x,noise):
    # Independent random gains for output channels within each fragment.
    chunks = w.chunk(x,dim=1)
    return torch.cat([v*(1+0.08*torch.randn(v.size(1),device=w.device))
                      +noise*v.std()*torch.randn_like(v) for v in chunks],dim=1)

def align(candidate,features,reference_response):
    pred = features@candidate
    ratios = (pred*reference_response).sum(0)/pred.square().sum(0).clamp_min(1e-20)
    # rank-one modulation with the left vector fixed to ones
    return candidate*ratios,ratios
