# COLOSSEUM CUDA results

## Runtime and protected reference

The verified runtime was `C:\Users\B.Shanker\AppData\Local\CrowdGPT\.venv\Scripts\python.exe` with PyTorch 2.5.1+cu121 and CUDA 12.1 on the NVIDIA GeForce MX450. CrowdGPT dependencies were left unchanged.

The protected Phase II source hash was `be11bbd054ca5b4c5faf145c82884c4f001b1297c65f460b97c55a5fde43b882` before and after the runs. The equal-token runs used the same Phase II Shakespeare byte stream and 3,072 training tokens.

Dense and smaller-dense controls were present at every size. The 867K controls were dense_parent 867,328 parameters, loss 3.5772, 0.365 seconds, smaller_dense 672,928 parameters, loss 3.7207, 0.463 seconds. The 6.6M controls were dense_parent 6,589,384 parameters, loss 2.9719, 0.424 seconds, smaller_dense 5,630,944 parameters, loss 2.9797, 0.399 seconds. The 25.34M controls were dense_parent 25,337,056 parameters, loss 3.0308, 4.258 seconds, smaller_dense 20,064,256 parameters, loss 2.9977, 3.362 seconds.

## Stage 1 at 867,328 parameters

This stage executed eleven runnable modes already present in protected Phase II with three paired seeds. It did not execute the 50 alternative mechanisms. `compact_x2` changes parent parameter count. `static_x2` leaves parameters masked. `react_x2` and `magnitude_x2` fail the protected implementation assertion.

| Mode | Mean validation loss | Relative loss change | Warm unprofiled seconds | Analytical FLOP fraction | Effective rank | Parent update fraction | Qualification |
|---|---:|---:|---:|---:|---:|---:|---|
| compact_x2 | 3.7345 | 4.4% | 0.370 | 57.0% | 90.0 / 128 | 100.0% | architecture_parameter_count_reduced |
| correct_x2 | 3.6947 | 3.3% | 0.250 | 75.6% | 94.3 / 128 | 100.0% | eligible_phase2_variant |
| direct_x2 | 3.7039 | 3.5% | 0.307 | 73.3% | 94.7 / 128 | 100.0% | eligible_phase2_variant |
| direct_x4 | 3.7608 | 5.1% | 0.351 | 60.0% | 102.3 / 128 | 100.0% | eligible_phase2_variant |
| mean_x2 | 3.6921 | 3.2% | 0.358 | 73.3% | 95.3 / 128 | 100.0% | eligible_phase2_variant |
| mean_x4 | 3.8190 | 6.8% | 0.386 | 60.0% | 102.3 / 128 | 100.0% | eligible_phase2_variant |
| rigl_x2 | 3.7317 | 4.3% | 0.424 | 73.3% | 122.5 / 128 | 72.8% | eligible_phase2_variant |
| static_x2 | 3.7468 | 4.7% | 0.469 | 73.3% | 115.8 / 128 | 69.8% | permanently_masked_parameters |
| uneven_x2 | 3.7044 | 3.6% | 0.244 | 73.3% | 94.4 / 128 | 100.0% | eligible_phase2_variant |
| variance_x2 | 3.6967 | 3.3% | 0.350 | 73.3% | 95.0 / 128 | 100.0% | eligible_phase2_variant |
| variance_x4 | 3.7728 | 5.5% | 0.369 | 60.0% | 102.4 / 128 | 100.0% | eligible_phase2_variant |

The failed modes were `react_x2` and `magnitude_x2`, each across three seeds. Both raised `AssertionError` in the protected Phase II zero-mask check.

## Stage 2 at 6,589,384 parameters

Ten available Phase II modes ran with three fresh seeds and dense plus smaller-dense controls. An earlier d=320 probe at 5,117,056 parameters is retained as a superseded scale probe and is not counted as Stage 2. This is a provisional continuation, not a top-ten selection from the 50-candidate arena. Peak allocation and timing are from the separate no-rank-snapshot pass. Rank uses FP64 spectra from the first-layer FFN input projection.

| Mode | Mean validation loss | Relative loss change | Mean seconds | Analytical FLOP fraction | Peak allocated MiB | Numerical rank | Effective rank |
|---|---:|---:|---:|---:|---:|---:|---:|
| correct_x2 | 3.2351 | 8.9% | 0.463 | 73.7% | 149.0 | 364 / 364 | 256.9 |
| direct_x2 | 3.2419 | 9.1% | 0.439 | 71.3% | 136.0 | 364 / 364 | 258.8 |
| direct_x4 | 3.3214 | 11.8% | 0.423 | 56.9% | 129.4 | 364 / 364 | 282.4 |
| mean_x2 | 3.2026 | 7.8% | 0.386 | 71.3% | 136.0 | 364 / 364 | 258.8 |
| mean_x4 | 3.3660 | 13.3% | 0.468 | 56.9% | 129.4 | 364 / 364 | 283.1 |
| rigl_x2 | 3.2867 | 10.6% | 0.570 | 71.3% | 140.0 | 364 / 364 | 345.8 |
| static_x2 | 3.2931 | 10.8% | 0.541 | 71.3% | 140.0 | 364 / 364 | 326.1 |
| uneven_x2 | 3.2588 | 9.7% | 0.460 | 71.3% | 141.5 | 364 / 364 | 263.3 |
| variance_x2 | 3.2153 | 8.2% | 0.365 | 71.3% | 136.0 | 364 / 364 | 258.4 |
| variance_x4 | 3.3407 | 12.4% | 0.443 | 56.9% | 129.4 | 364 / 364 | 283.0 |

`static_x2` does not meet full parent-parameter coverage. Its changed-parameter fraction is below 0.68.

## Stage 3 at 25,337,056 parameters

Five provisional modes ran with five fresh paired seeds. The dense parent averaged 3.0308 validation loss and 4.258 seconds per 12-step run. Every tested mode stayed below 20% relative validation-loss degradation and showed full numerical rank at the measured projection.

| Mode | Mean validation loss | Relative loss change | Mean equal-token seconds | Peak allocated MiB | Effective rank | Mean matched-quality speedup |
|---|---:|---:|---:|---:|---:|---:|
| correct_x2 | 3.2898 | 8.5% | 3.116 | 459.2 | 529.7 / 720 | 0.693 |
| direct_x2 | 3.2822 | 8.3% | 2.913 | 427.9 | 532.0 / 720 | 0.689 |
| mean_x2 | 3.3352 | 10.1% | 3.326 | 427.9 | 532.3 / 720 | 0.605 |
| uneven_x2 | 3.2821 | 8.3% | 3.424 | 443.3 | 533.0 / 720 | 0.744 |
| variance_x2 | 3.2837 | 8.3% | 3.097 | 427.9 | 532.4 / 720 | 0.623 |

The matched-quality target was the same seed’s dense 12-step validation loss. All 25 candidate-seed runs reached that target, typically after 24 to 40 steps. No candidate beat dense at matched quality.

## Separate profiler pass

This two-step profiler pass used `torch.profiler` with FLOP estimation and recorded matrix-operation input shapes. Counts are profiler-supported estimates and are separate from unprofiled timing.

| Mode | Profiler-supported FLOPs across two steps | Operator-shape events |
|---|---:|---:|
| dense_parent | 102,676,561,920 | 44 |
| mean_x2 | 77,196,165,120 | 44 |
| variance_x2 | 77,196,165,120 | 44 |
| correct_x2 | 77,196,165,120 | 44 |
| direct_x2 | 77,196,165,120 | 44 |
| uneven_x2 | 77,196,165,120 | 40 |

## Hardware and integrity notes

Peak allocated memory on the 25.34M runs ranged from about 428 to 459 MiB for the five modes. Peak reserved memory ranged from about 472 to 512 MiB. Sampled GPU temperatures were 59 to 63 °C. The reported throttle field was retained in the row-level telemetry. A final `nvidia-smi -q -d PERFORMANCE` check showed hardware and software thermal slowdown inactive, with zero thermal slowdown time.

The first 6.6M inline effective-rank calculation was incorrect. It is superseded by the separate FP64 rank replay in `cuda_rank_retest.jsonl`. The initial failed rank-wrapper rows remain as negative evidence.

## Qualification outcome

The 50-candidate arena is incomplete because the existing candidate prototypes are not faithful Transformer implementations. Stage 4 was not run because no local GPT-2 checkpoint was found and the installed Transformers package failed to import `AutoModelForCausalLM`. No dependencies were modified.

Phase II remains the protected incumbent. No new champion is qualified, and Phase VII remains blocked. The measurements do not establish matched-quality acceleration for the tested Phase II variants.

Raw run rows are in `results/colosseum`. The machine-readable summary is `CUDA_TOURNAMENT_SUMMARY.json`. The consolidated 25.34M frontier is `UNIFIED_PARETO_FRONTIER_CUDA.csv`.
