# Magnitude-based MLP activation sparsification in Marin 32B

This experiment tests whether dense Marin 32B preserves next-token predictive performance at the active-coordinate retention fraction reported by Tigges et al. (2026). See `DESIGN.md` for the hypotheses, controls, fixed data, statistical analysis and decision rules.

## Inputs

Use Python with PyTorch, Transformers, Accelerate, NumPy and DuckDB (data preparation only). Record the exact installed versions with the run. The main run requires a BF16-capable CUDA GPU with adequate memory and maintainer approval of the compute allocation.

Generate the manifests from the pinned atlas revision if they are not already available:

```sh
python prepare_sparsification_passages.py
python prepare_sparsification_calibration.py
```

The required SHA-256 digests are:

- `marin-sparsification-passages.json`: `0f5d724d8720b92abaf5ddf7a682cd897c6b9ee6c4626f62357b6a1cd5cfe3a7`
- `marin-sparsification-calibration.json`: `b0c9eb6415770ee2f11f4422d3ff2934895cca213e4aa6b7c58ba6f93ba25d12`

The runner checks both digests and split separation before loading the model. The preparation scripts do not require a GPU.

## Execution

Run the CPU tests from this directory:

```sh
python -m unittest -v
```

After maintainer approval, run within an external allocation limit of at most two H200 GPU-hours, including setup. Pass the available remaining time in seconds (at most 7200) to the runner. For example, if the entire 7200-second allocation remains:

```sh
python run_experiment.py --manifest marin-sparsification-passages.json --calibration marin-sparsification-calibration.json --output-dir run --max-seconds 7200
python summarize_results.py --manifest marin-sparsification-passages.json --results run/evaluation.json > run/summary.json
```

The runner loads the pinned model once, fits static rankings on the independent calibration split, executes all pilot conditions, and proceeds only when the pilot passes (including the random_1382_48 positive control exceeding 5% relative loss increase) and the pilot normalized paired standard deviation at the fixed 4% prediction is at most 6.4 percentage points, and the projected evaluation fits the remaining allocation with a 25% reserve. An external wall-clock limit is required because an individual forward or model load cannot be interrupted by the runner's between-forward checks. A failed or incomplete run does not establish a primary verdict. A genuine precision-gate failure ends this request without main evaluation; a larger study requires a new preregistration. If an implementation error is corrected, retain and publish the failed pilot records, error, correction and code revision; use a new output directory, the unchanged manifests, seeds and thresholds, and approved compute. Repeat the pilot and require all gates to pass. Do not rerun a genuine precision failure to obtain a passing estimate. The run metadata includes code hashes and Git HEAD when available.

`run.json` records execution status, environment, allocation decision, timing and peak memory. `rankings.json` records the frozen full-calibration rankings and calibration-half overlap and BOS-ranking diagnostics. `pilot.json` and `evaluation.json` contain per-document metrics and coverage checks. The summary reports paired bootstrap bounds, the primary verdict, secondary static comparisons, early-target sensitivity, the prospective prediction assessment, the pilot precision gate and document influence diagnostics (leave-one-out and exclusion of the 12 lowest intact-loss documents). Top-1 agreement at 4,992 is interpreted against the descriptive 95% threshold separately from the primary verdict; forward KL and uncertainty are also reported.

The post-training sensitivity evaluation is excluded because no provenance-verified manifest was pinned. No model weights are modified, and dense operations still execute; this experiment does not measure an inference speedup.
