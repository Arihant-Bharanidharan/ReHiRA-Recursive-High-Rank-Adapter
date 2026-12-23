# Phase II held-out protocol

Defined after the four-branch and 1M serial screens, during the exploratory scaling sweep and before the confirmation run. The confirmation uses independent seeds 101, 131, 163, 197 and 211. The code split uses separate modules for exploration and final scoring. Test batches are read for measurement only. No early termination, tuning, ensembling or optimization uses the test labels.

Compare the 25M serial model at X = 1 and 8. This width is inside the 512 MiB tensor allocation envelope and is the largest Phase I comparison. At X = 8, each eight-step evaluation cycle visits every fragment once and executes 1/8 of the FFN channels. The 32-step sweep is exploratory. Confirmation uses 96 steps with full-predictor validation every eight steps.

- Equal tokens means 24,576 training bytes.
- Equal wall time uses the last completed checkpoint for each arm by the earlier completion of each seed pair. Report idle time and steps. Also compare all arms at 4 seconds where available. Never interpolate unobserved losses.
- Equal loss means the first completed evaluation at or below 3.0 nats/byte. Include misses. Examine sustained crossings separately.
- Equal memory means a common 512 MiB ceiling on peak allocated PyTorch tensors including validation, without changing the batch. A second descriptive comparison applies a 430 MiB ceiling. Neither cap is a claim about driver reservation.
- Report the tier of the mean paired relative change and the tier at the upper end of the paired 95% t interval. These are local results for a single architecture, budget and laptop.

Repeat the 1M learning-rate and overlap candidates on the original verse split with the new seeds. This is a seed replication on data already seen during development.
