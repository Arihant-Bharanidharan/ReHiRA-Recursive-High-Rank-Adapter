# Phase IV · Operation REFORMATION

The Phase IV implementation is isolated under `experiments/reformation` and
`results/reformation`. It restores the Phase II `serial.Model` implementation
as the primary foundation and treats the Phase III predictor bank as a retained
diagnostic control.

From the repository root, with the verified local inputs available in `work`,
run:

```powershell
$env:REHIRA_DATA = (Resolve-Path work).Path
$env:PYTHONPATH = "outputs/REHiRA/src;outputs/REHiRA/experiments/reformation"
py outputs/REHiRA/experiments/reformation/audit.py
py outputs/REHiRA/experiments/reformation/controlled.py
py outputs/REHiRA/experiments/reformation/resurrection.py
py outputs/REHiRA/experiments/reformation/check.py
```

The controlled stages use small CPU systems. GPT-2 R0-R8 uses the original
`model.safetensors` and tokenizer from `REHIRA_DATA`. R0 exact split/join is a
structural control. R1-R5 modify one original projection through ownership
masks, then evaluate the single reconstructed GPT-2 parent with the standard
forward function. No fragment prediction is used at inference.
