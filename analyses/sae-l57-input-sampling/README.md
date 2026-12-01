# Marin layer-57 SAE input sampling

See the [analysis report](../../explanations/sae/l57-input-sampling.md) for the findings and limitations. The two archived JSON files are byte-preserving gzip copies of the local CPU outputs. `expanded_summary.csv` contains the 76 pooled and per-document rows. The two executed Python source files are unchanged from the run. The directory-specific `.gitattributes` preserves their recorded SHA-256 digests across Git checkouts.

## Verify the saved results

From this directory, install the listed dependencies and run:

```bash
python -m unittest -v
python verify_results.py
```

The verifier checks archived pilot and source hashes, sample disjointness, the neuron-group partition, expanded error ratios, code similarities and the summary CSV. It does not access model weights, independently reconstruct activations, or repeat inference. The 23 implementation tests passed on the contributor's Windows environment before the expanded run.

## Repeat the expanded evaluation

The runner requires the archived original pilot JSON and five pinned cached Hugging Face files. Downloading the exact input files requires approximately 7.79 GB of transfer if not already cached. The following commands create a separate reproduction directory and populate it from the archived pilot manifest using the pinned revisions:

```bash
python prepare_reproduction.py reproduction
python -u extend_sampling.py --root reproduction
```

The preparation step verifies file sizes and SHA-256 digests, and reuses cached files when available. The evaluation reads cached files only; it refuses to overwrite an existing output. No SAE training or Marin forward pass is required. Floating-point results may vary slightly with hardware or BLAS implementation; the output also includes runtime measurements. The archived output is the record of the original run, not a byte-identical target for a new execution.

## Regenerate the summary CSV

```bash
python generate_expanded_summary.py --output regenerated_summary.csv
```

The generator reconstructs the 76 summary records from the archived expanded JSON. The original CSV is left unchanged. `verify_results.py` checks the committed CSV against the archive.

## Sparse-target reconstruction

`sparse_target_fvu.py` re-encodes only the atlas-style top-64 condition on the original 192 follow-up positions. It uses the pinned cached inputs and checks the original archive and source hashes. It reports centered FVU and the uncentered error ratio against both dense and zero-filled sparse targets, with an archived-code comparison. The supplementary results are in `sparse_target_results.json`.

```bash
python sparse_target_fvu.py --self-test
python sparse_target_fvu.py --root reproduction --output reproduction/sparse_target_results.json
```

Prepare `reproduction` as above before running the supplementary script. The original cache directory containing `pilot_results.json` and `hf_cache` can also be used as `--root`. The supplementary script does not download inputs or overwrite existing outputs.
