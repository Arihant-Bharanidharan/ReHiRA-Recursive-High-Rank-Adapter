# REHiRA Phase VII — Operation CHIMERA

Status: active, screening incomplete. Phase II remains the protected incumbent.

## Scope and integrity

CHIMERA has a separate experiment folder at `experiments/chimera` and results folder at `results/chimera`. It has not changed the protected Phase II file `experiments/convergence/serial.py`. Its SHA-256 before and after CHIMERA screening is `be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882`.

The verified interpreter is `C:\Users\B.Shanker\AppData\Local\CrowdGPT\.venv\Scripts\python.exe`. CUDA is available on the MX450. The local Shakespeare byte corpus is supplied from `work\input.txt` through `REHIRA_DATA`. No package was installed or modified.

## H01 pilot implementation

H01 is implemented as Schwarz-style overlapping parameter subdomains. The implementation is an adaptation of overlapping domain decomposition, not a claim that a PDE Schwarz solver transfers unchanged to neural-network optimization. Four serial Transformer FFNs preserve the parent dimensions. At width 128, the parent has 867,328 parameters. Two local FFN channel regions overlap by 64 of 512 hidden channels per layer. The duplicated copies are averaged at each eight-step reconciliation, including AdamW first and second moments. Inference first averages duplicated channels and executes one dense parent FFN.

Initialisation validation produced exactly identical logits between H01 and the dense parent for the tested batch. The parent has 867,328 inference parameters. Training stores 933,120 parameters because the 64-channel overlap is duplicated across four FFNs. Parameter duplication, reconciliation and validation time are included in the wall-clock run. The initial d=144 pilot rows in `H01_screen.jsonl` are exploratory only and are excluded from the 867K result.

## 867K equal-token screen

Three paired seeds used the same 24-step, 6,144-token budget.

| Mode | Mean validation loss | Median seconds | Mean allocated VRAM | Qualification |
|---|---:|---:|---:|---|
| Dense parent | 3.1719 | 0.570 | 61 MiB | Control |
| Phase II direct x2 | 3.3502 | 0.623 | 60 MiB | Protected reference mode |
| H01 overlap and reconciliation | 3.3468 | 0.647 | 49 MiB | Does not advance |

H01 is 5.5% above dense loss and takes about 1.14 times the dense median runtime. Its mean loss is nearly tied with Phase II direct x2, with no matched-quality timing advantage demonstrated. H01 did not reach the paired dense 24-step target within the 24-step budget for any seed. These short runs are a screening observation, not a matched-quality qualification. The lower allocated-memory reading does not offset the measured slowdown. Reserved VRAM and allocated VRAM remain separate in raw rows. Candidate data transfer and an initial CUDA warm-up were moved outside timing in the final H01 pass.

## Screening status recorded in the original report

The machine-readable ledger lists all fifteen hybrids, their mathematical and architectural gates, source status, and execution status. H02–H15 have not been run. In particular, SCAFFOLD and SHiRA have assumptions that do not automatically satisfy full parent-parameter coverage and single-parent optimization. They remain unqualified pending faithful adaptations. Candidate combinations depending on unqualified components are held from execution.

At the time this section was first written, H02–H15 were listed as unrun. Later append-only evidence below supersedes that sentence for H02–H07 and H10. H08, H09, H11–H15 remain blocked or unrun. H01 has a 6.589M screening result but no matched-quality qualification. No champion is selected.

## Files

- `HYBRID_CANDIDATE_LEDGER.json` records all fifteen candidates.
- `HYBRID_TOURNAMENT.json` records the executed and pending tournament state.
- `component_ablation_matrix.csv` records component evidence and gaps.
- `convergence_correction_diagnostics.json` records the measured convergence comparisons.
- `rank_preservation_diagnostics.json` records tested parameter and inference invariants.
- `matched_quality_pareto.csv` records the available 867K comparisons and the missing matched-quality times.
- `scaling_overhead_analysis.json` records the size-scaling status.
- `H01_867k_v2.jsonl` and `controls_867k.jsonl` preserve the final 867K raw run rows.
- `H01_867k.jsonl` preserves the earlier d=128 timing pass. `H01_screen.jsonl` preserves the d=144 exploratory rows. Neither is used for the final timing summary.

## Append-only evidence update

The protected Phase II source hash was rechecked after the additional experiments and remains `be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882`.

| Candidate | Evidence added | Outcome |
|---|---|---|
| H02 | Two-replica inexact ADMM-style consensus adaptation, three paired seeds | Higher loss and added penalty/synchronization work. No advance. |
| H03 | Detached peer-fragment representation alignment, three seeds | No quality or runtime benefit. Adaptation-specific result only. |
| H04 | Identity plus block-average gradient correction, three seeds | No quality or runtime benefit. Adaptation-specific result only. |
| H05 | Rotating 50% gradient support, three seeds, profiler | Complete cumulative FFN coverage, effective update rank near 94/128, but matrix event count and GEMM FLOPs were unchanged. No arithmetic savings. |
| H06 | One-local-step SCAFFOLD adaptation and SGD controls | Slower with worse short-screen loss. No advance. |
| H07 | Top-k 50% error-feedback adaptation and profiler | Compression overhead dominated. Matrix event count and GEMM FLOPs matched Phase II. No arithmetic savings. |
| H10 | H03/H04 combined ablation, three seeds | No benefit over the controls. |

The raw files listed in `HYBRID_TOURNAMENT.json` preserve the per-seed observations. The labels above describe these concrete adaptations and do not claim exact reproduction of every published method's distributed assumptions.

H01 overlap-16/cycle-32 at 6.589M had mean loss 2.9631 versus dense 2.8064, with median runtime 0.9642 s versus 1.0392 s. The paired runtime directions were inconsistent and no seed reached the dense loss target. This is a quality-gap result, not matched-quality acceleration.

H08, H09, H11, H12, H13, H14, and H15 remain outstanding. They are not credited as screened. Some compose mechanisms whose standalone tests were unsuccessful or whose policies are not yet defined. Completing them requires a declared equation and instrumentation before the run. The 867K and Stage B tests do not qualify 25.337M progression.

Operation SYNAPSE now adds separate relational task screening and representation diagnostics at 867K and 25.337M. The 6.589M and 25.337M relational queues each completed 84 jobs. These results do not qualify H01 or select a CHIMERA champion. See `SYNAPSE.md` and `SYNAPSE_PARETO_ALL_STAGES.csv` for the task-level evidence and remaining gates.

