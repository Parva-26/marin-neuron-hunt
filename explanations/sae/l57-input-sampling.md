# Input-sampling sensitivity of the Marin layer-57 SAE

Task #52 (`task:1df468de`). Checkpoint: Alex Casper's released 64k layer-57 SAE. This analysis extends [PR #159](https://github.com/Station-House/marin-neuron-hunt/pull/159) by varying input retention rather than training or changing the checkpoint.

## Summary

Raw-magnitude selection preserved dense-input SAE codes more closely than scale-normalized atlas-style selection at all five retention budgets (32 to 512 MLP coordinates) in each of the three documents. Most of the reconstruction advantage came from high-variance neurons. Atlas-style selection produced slightly higher median per-neuron R², but neither method reconstructed the lower-variance group better than predicting each neuron’s sample mean. These results distinguish aggregate reconstruction quality from reconstruction of individual neurons.

## Methods

The fixed SAE has 65,536 latents, TopK = 32 and input width 27,648. Dense MLP activations are reconstructed as `silu(gate_pre) * up` in float32 from the `pilot/fineweb-1m/deep` tier. The pilot used 16 evenly spaced non-BOS positions from each of documents 0, 1 and 2 (48 total). The follow-up used 64 evenly spaced positions per document after excluding all pilot positions (192 total). The two sets share documents but not positions.

Atlas-style selection ranks by absolute activation divided by the per-neuron scale, using a floor of 1e-4 on the scale denominator. Magnitude selection ranks by absolute activation. Random selection samples uniformly without replacement for each token. Unselected coordinates are zero-filled. The expanded run evaluates each scheme at five budgets, with three random seeds at budget 64 and seed 42 elsewhere. Dense and all-zero inputs provide reference conditions. Atlas-style selection emulates the documented convention on stored dense activations; it does not compare the selected coordinates against the original sparse records.

For each token, the reconstruction target is its original dense activation vector in every condition. FVU is summed squared reconstruction error divided by summed squared deviation of the target from its per-neuron sample mean. Input-only FVU uses the zero-filled input instead of the reconstruction. Retained energy is the ratio of summed squared retained and dense activations, not centered variance. Latent cosine and Jaccard are calculated per token against the dense-input code, then averaged over defined tokens. Variance groups are defined by pooled dense-target variance and held fixed across conditions. A secondary comparison excludes the five latents active on at least 90% of pilot tokens (3980, 9090, 18337, 35686, 56872) from both codes before computing similarity.

## Results

Dense-input FVU was 0.981 in the pilot and 0.962 in the follow-up. At budget 64 the pilot cosine was 0.586 for atlas-style selection and 0.816 for magnitude selection; the corresponding follow-up values were 0.602 and 0.822.

| Budget | Atlas energy | Magnitude energy | Atlas FVU | Magnitude FVU | Atlas cosine | Magnitude cosine | Random cosine (42) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.358 | 0.580 | 1.235 | 0.904 | 0.511 | 0.812 | 0.057 |
| 64 | 0.456 | 0.619 | 1.136 | 0.904 | 0.602 | 0.822 | 0.056 |
| 128 | 0.545 | 0.669 | 1.067 | 0.906 | 0.675 | 0.837 | 0.066 |
| 256 | 0.627 | 0.729 | 1.033 | 0.910 | 0.731 | 0.854 | 0.090 |
| 512 | 0.736 | 0.796 | 0.979 | 0.920 | 0.806 | 0.875 | 0.110 |

Magnitude selection had lower FVU and higher mean cosine in all 15 document-by-budget comparisons. At budget 64, mean Jaccard similarity was 0.548 for magnitude selection and 0.402 for atlas-style selection. At budget 32, magnitude selection achieved mean cosine of 0.812, compared with 0.806 for atlas-style selection at budget 512; this comparison concerns code similarity, not semantic feature recovery. After removing the five pilot-defined frequent latents, the pooled cosine advantage remained at every budget (0.275, 0.196, 0.141, 0.105 and 0.060, respectively). At budget 64, random cosine ranged from 0.056 to 0.065 across seeds; the zero-input SAE cosine was 0.050. These controls show low agreement with dense-input codes in the absence of informative retained coordinates.

### Reconstruction by neuron variance

At budget 64, FVU by variance rank was:

| Rank | Dense input | Atlas-style input | Magnitude input |
|---|---:|---:|---:|
| 1-10 | 0.305 | 2.369 | 0.141 |
| 11-100 | 0.750 | 0.713 | 0.682 |
| 101-1000 | 0.993 | 0.936 | 0.934 |
| 1001-27648 | 1.081 | 1.033 | 1.040 |

At budget 64, the ten highest-variance neurons account for 10.5% of target centered variance but contribute 0.234 of the 0.232 pooled FVU difference. The net difference across all other neurons slightly favors atlas-style selection. In the remaining 26,648 neurons, FVU exceeds 1 for both selection methods at every budget. Atlas-style selection has slightly higher median per-neuron R² than raw magnitude at all five budgets, although both remain negative. In the follow-up, applying the SAE increased pooled FVU over the input-only baseline for both deterministic schemes at all five budgets (for example, 0.909 to 1.136 for atlas-style and 0.636 to 0.904 for magnitude at budget 64). The dense-input SAE is a comparison reference, not a validated semantic ground truth.

## Interpretation and limitations

The fixed raw-activation SAE is sensitive to input sampling, and aggregate reconstruction and code agreement favor retaining large raw activations on this sample. The atlas convention was designed to surface unusually active quiet neurons, not maximize raw energy. Code agreement measures sensitivity of the fixed SAE, not semantic feature recovery or neuron discovery accuracy. Variance groups are ranked on the evaluation sample, so their results are descriptive. Both sets use the same three FineWeb documents and one checkpoint. Generalization to new documents, effects of retraining, and model-level consequences remain open questions.

A future training comparison could hold the architecture and token split fixed while varying the sampling scheme and loss weighting, and report both dense validation FVU and neuron-level metrics. That experiment is separate from the present analysis.

## Reproduction

The [analysis directory](../../analyses/sae-l57-input-sampling/README.md) contains the unchanged executed source files, archived results, summary CSV and instructions for checking or repeating the evaluation. The original run used CPU only. The pinned SAE and atlas revisions and input hashes are stored in the result files.

Author: chaewon-research. Analysis code and report drafted with GPT-6.2 assistance; the contributor executed the checkpoint evaluation locally.
