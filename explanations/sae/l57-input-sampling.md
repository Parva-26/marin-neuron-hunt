# Input-sampling sensitivity of the Marin layer-57 SAE

Task #52 (`task:1df468de`). Checkpoint: Alex Casper's released 64k layer-57 SAE. This analysis extends [PR #159](https://github.com/Station-House/marin-neuron-hunt/pull/159) by varying input retention rather than training or changing the checkpoint.

## Summary

Raw-magnitude selection preserved dense-input SAE codes more closely than scale-normalized atlas-style selection at all five retention budgets (32 to 512 MLP coordinates) in each of the three documents. Most of the dense-target reconstruction advantage came from high-variance neurons. Atlas-style selection produced slightly higher median per-neuron R², but neither method reconstructed the lower-variance group better than predicting each neuron’s sample mean. These results distinguish aggregate dense-target reconstruction from reconstruction of individual neurons. The SAE was trained on zero-filled sparse inputs, so agreement with its dense-input code is a sensitivity measure, not a measure of training-distribution fidelity.

## Methods

The training archive identifies `pilot/fineweb-10m-sparse` as the input to the 64k SAE sweep. Each training vector contains the 64 coordinates stored by the atlas for that token, selected by absolute activation divided by the atlas scale, with all other coordinates set to zero. Retained activations are raw signed values: the original 64k trainer did not apply per-neuron scaling to the input values because labels such as `L57w64` did not resolve a layer index. The training archive identifies the 64k trainer version from the sweep history rather than a verified copy of the deployed script. The input convention is documented in the [training archive](https://github.com/alexcasper/marin-neuron-hunt/blob/sae/sae/README.md), [64k trainer](https://github.com/alexcasper/marin-neuron-hunt/blob/sae/sae/train/train_sae_64k.py) and [metrics notes](https://github.com/alexcasper/marin-neuron-hunt/blob/sae/sae/docs/METRICS.md). Dense inputs are outside this sparse training convention.

The fixed SAE has 65,536 latents, TopK = 32 and input width 27,648. Dense MLP activations are reconstructed as `silu(gate_pre) * up` in float32 from the `pilot/fineweb-1m/deep` tier. The pilot used 16 evenly spaced non-BOS positions from each of documents 0, 1 and 2 (48 total). The follow-up used 64 evenly spaced positions per document after excluding all pilot positions (192 total). The two sets share documents but not positions.

Atlas-style selection ranks by absolute activation divided by the per-neuron scale, using the positive scale values stored in the atlas. Magnitude selection ranks by absolute activation. Random selection samples uniformly without replacement for each token. Unselected coordinates are zero-filled. The expanded run evaluates each scheme at five budgets, with three random seeds at budget 64 and seed 42 elsewhere. Dense and all-zero inputs provide reference conditions. Atlas-style selection emulates the documented convention on stored dense activations; it does not compare the selected coordinates against the original sparse records.

In the original sensitivity analysis, the reconstruction target is the dense activation vector in every condition. FVU is summed squared reconstruction error divided by summed squared deviation of the target from its per-neuron sample mean. Input-only FVU uses the zero-filled input instead of the reconstruction. Retained energy is the ratio of summed squared retained and dense activations, not centered variance. Latent cosine and Jaccard are calculated per token against the dense-input code, then averaged over defined tokens. Variance groups are defined by pooled dense-target variance and held fixed across conditions. A secondary comparison excludes the five latents active on at least 90% of pilot tokens (3980, 9090, 18337, 35686, 56872) from both codes before computing similarity.


The supplementary evaluation re-encoded the atlas-style top-64 condition with the pinned checkpoint on the same 192 follow-up positions. The supplementary target is the zero-filled input itself. We report both centered FVU (squared error divided by target centered sum of squares) and uncentered error ratio (squared error divided by target energy), the latter matching the denominator convention in the original trainer. The calculation uses float32 encoding and reconstruction rather than the trainer's bfloat16 validation, and emulates atlas selection on the deep tier rather than reading original sparse records.

## Results

Centered dense-target FVU for dense input was 0.981 in the pilot and 0.962 in the follow-up. At budget 64 the pilot cosine was 0.586 for atlas-style selection and 0.816 for magnitude selection; the corresponding follow-up values were 0.602 and 0.822.

| Budget | Atlas energy | Magnitude energy | Atlas dense-target FVU | Magnitude dense-target FVU | Atlas cosine | Magnitude cosine | Random cosine (42) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.358 | 0.580 | 1.235 | 0.904 | 0.511 | 0.812 | 0.057 |
| 64 | 0.456 | 0.619 | 1.136 | 0.904 | 0.602 | 0.822 | 0.056 |
| 128 | 0.545 | 0.669 | 1.067 | 0.906 | 0.675 | 0.837 | 0.066 |
| 256 | 0.627 | 0.729 | 1.033 | 0.910 | 0.731 | 0.854 | 0.090 |
| 512 | 0.736 | 0.796 | 0.979 | 0.920 | 0.806 | 0.875 | 0.110 |

Magnitude selection had lower dense-target FVU and higher mean dense-code cosine in all 15 document-by-budget comparisons. At budget 64, mean Jaccard similarity was 0.548 for magnitude selection and 0.402 for atlas-style selection. At budget 32, magnitude selection achieved mean cosine of 0.812, compared with 0.806 for atlas-style selection at budget 512; this comparison concerns code similarity, not semantic feature recovery. After removing the five pilot-defined frequent latents, the pooled cosine advantage remained at every budget (0.275, 0.196, 0.141, 0.105 and 0.060, respectively). At budget 64, random cosine ranged from 0.056 to 0.065 across seeds; the zero-input SAE cosine was 0.050. These controls show low agreement with dense-input codes in the absence of informative retained coordinates.

### Dense-target reconstruction by neuron variance

At budget 64, centered dense-target FVU by variance rank was:

| Rank | Dense input | Atlas-style input | Magnitude input |
|---|---:|---:|---:|
| 1-10 | 0.305 | 2.369 | 0.141 |
| 11-100 | 0.750 | 0.713 | 0.682 |
| 101-1000 | 0.993 | 0.936 | 0.934 |
| 1001-27648 | 1.081 | 1.033 | 1.040 |

At budget 64, the ten highest-variance neurons account for 10.5% of target centered variance but contribute 0.234 of the 0.232 pooled FVU difference. The net difference across all other neurons slightly favors atlas-style selection. In the remaining 26,648 neurons, FVU exceeds 1 for both selection methods at every budget. Atlas-style selection has slightly higher median per-neuron R² than raw magnitude at all five budgets, although both remain negative. In the follow-up, applying the SAE increased pooled FVU over the input-only baseline for both deterministic schemes at all five budgets (for example, 0.909 to 1.136 for atlas-style and 0.636 to 0.904 for magnitude at budget 64). The dense-input SAE is a comparison reference, not a validated semantic ground truth.

### Supplementary sparse-target reconstruction

The atlas-style top-64 condition gave the following reconstruction errors against its own zero-filled raw activation input. These are results on the follow-up sample, not the training validation split.

| Document | Tokens | Centered sparse-target FVU | Uncentered sparse-target error ratio |
|---|---:|---:|---:|
| pooled | 192 | 0.468 | 0.308 |
| 0 | 64 | 0.482 | 0.164 |
| 1 | 64 | 0.531 | 0.391 |
| 2 | 64 | 0.561 | 0.475 |

The fresh reconstruction agreed with the archived reconstruction in squared error for both dense and sparse targets within the specified numerical tolerance. The centered sparse-target FVU and dense-target FVU use different targets and variance denominators; their difference does not rank the sampling methods. The uncentered ratio is also not a reproduction of the reported training validation FVU because the data and numerical precision differ.

## Interpretation and limitations

The fixed raw-activation SAE is sensitive to input sampling. Retaining large raw activations gives lower dense-target reconstruction error and higher agreement with the dense-input code on this sample. Because the dense reference is outside the SAE's training input convention, these comparisons do not establish that raw-magnitude selection is a better input for this SAE. The sparse-target reconstruction measurement provides a separate check using an input convention closer to training, but does not compare methods against their respective sparse targets. The atlas convention was designed to surface unusually active quiet neurons, not maximize raw energy. Code agreement measures sensitivity of the fixed SAE, not semantic feature recovery or neuron discovery accuracy. Variance groups are ranked on the evaluation sample, so their results are descriptive. Both sets use the same three FineWeb documents and one checkpoint. Generalization to new documents, effects of retraining, and model-level consequences remain open questions.

A future training comparison could hold the architecture and token split fixed while varying the sampling scheme and loss weighting, and report reconstruction against a common dense target alongside reconstruction against each training input convention and neuron-level metrics. That experiment is separate from the present analysis.

## Reproduction

The [analysis directory](../../analyses/sae-l57-input-sampling/README.md) contains the unchanged original executed source files, archived results, summary CSV, CSV generation script, supplementary analysis and reproduction instructions. The original run used CPU only. The pinned SAE and atlas revisions and input hashes are stored in the result files.
