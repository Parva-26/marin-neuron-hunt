# Context-matched logit-lens enrichment in Marin 32B

Task #47 (`task:9ff12663`), Use Existing Lenses.

## Question

Does agreement between a neuron's logit lens and the next corpus token persist after matching the firing token and its preceding context? This analysis extends [PR #240](https://github.com/Station-House/marin-neuron-hunt/pull/240), which compared lens hits with corpus frequencies and random same-layer neurons. Here the reference rates are conditioned on local token context.

## Results

Three poles show large residual enrichment in both directions of a document split: L43-N22771+, L44-N12797- and L49-N22962+. Smaller positive differences occur for L44-N10594+ and L49-N22962-, while L44-N10594- has only one matched hit per split and L44-N12797+ has none. L43-N22771- has no recorded tail firings at the selected threshold.

The primary descriptive comparison uses at least 20 reference occurrences of the two-token context. The unconditional, one-token and two-token rates use the same supported firing positions. All rates and differences below are percentages and percentage points (pp), respectively. O and R denote original and reversed document splits.

| Pole | Split | Matched/eligible | Docs | Hits | Observed % | Unconditional % | One-token % | Two-token % | Excess pp | Conditional 95% interval (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L43-N22771- | O | 0/0 | 0 | 0 | NA | NA | NA | NA | NA | NA |
| L43-N22771- | R | 0/0 | 0 | 0 | NA | NA | NA | NA | NA | NA |
| L43-N22771+ | O | 220/326 | 199 | 182 | 82.7273 | 0.1907 | 2.1795 | 8.6257 | 74.1016 | [68.7007, 79.2994] |
| L43-N22771+ | R | 194/305 | 173 | 162 | 83.5052 | 0.1906 | 2.6288 | 9.8791 | 73.6261 | [68.1524, 78.6667] |
| L44-N12797- | O | 501/815 | 347 | 186 | 37.1257 | 0.3470 | 1.9537 | 11.8021 | 25.3236 | [21.4952, 29.0291] |
| L44-N12797- | R | 442/670 | 318 | 157 | 35.5204 | 0.3453 | 1.9837 | 10.3871 | 25.1333 | [21.2046, 28.9648] |
| L44-N12797+ | O | 985/1409 | 519 | 0 | 0.0000 | 0.0014 | 0.0001 | 0.0001 | -0.0001 | [-0.0003, 0.0000] |
| L44-N12797+ | R | 952/1340 | 465 | 0 | 0.0000 | 0.0006 | 0.0001 | 0.0000 | 0.0000 | [0.0000, 0.0000] |
| L44-N10594- | O | 967/2140 | 34 | 1 | 0.1034 | 0.0067 | 0.0079 | 0.0086 | 0.0948 | [-0.0144, 0.4261] |
| L44-N10594- | R | 640/1676 | 31 | 1 | 0.1562 | 0.0077 | 0.0127 | 0.0040 | 0.1522 | [-0.0076, 0.4071] |
| L44-N10594+ | O | 1023/2529 | 49 | 16 | 1.5640 | 0.0063 | 0.0147 | 0.0159 | 1.5481 | [0.8324, 2.5045] |
| L44-N10594+ | R | 597/1485 | 37 | 7 | 1.1725 | 0.0112 | 0.0376 | 0.0212 | 1.1513 | [0.4019, 2.3665] |
| L49-N22962- | O | 904/2158 | 541 | 5 | 0.5531 | 0.0678 | 0.0444 | 0.0479 | 0.5052 | [0.0665, 1.0404] |
| L49-N22962- | R | 871/2075 | 560 | 9 | 1.0333 | 0.0694 | 0.0468 | 0.0457 | 0.9876 | [0.4045, 1.6865] |
| L49-N22962+ | O | 103/141 | 89 | 21 | 20.3883 | 0.0114 | 1.8012 | 6.5794 | 13.8089 | [6.5759, 22.0688] |
| L49-N22962+ | R | 101/145 | 88 | 26 | 25.7426 | 0.0113 | 1.3765 | 4.8895 | 20.8531 | [12.6636, 30.0111] |

The intervals resample held-out documents with matched cases, keeping the reference rates fixed. They are descriptive conditional intervals, not multiplicity-adjusted hypothesis tests. In particular, a zero-width interval for a zero-hit sample does not imply a zero population effect.

## Sensitivity to reference support and document concentration

For the three large-effect poles, the two-token excess remains positive at minimum reference counts of 5, 20, 50 and 100 in both splits. The same holds for L44-N10594+ and L49-N22962-. L44-N10594- is not consistently positive at the highest support threshold. The samples change with the threshold, so these comparisons are sensitivity checks, not comparisons on identical positions.

| Pole | Split | Excess range across support thresholds (pp) | Equal-document excess (pp) | Omit most positions (pp) | Omit most hits (pp) |
|---|---|---:|---:|---:|---:|
| L43-N22771- | O | NA | NA | NA | NA |
| L43-N22771- | R | NA | NA | NA | NA |
| L43-N22771+ | O | 71.6572 to 81.3985 | 74.3568 | 74.2125 | 73.8483 |
| L43-N22771+ | R | 70.4053 to 80.0701 | 73.1924 | 73.1477 | 73.1477 |
| L44-N12797- | O | 25.0654 to 26.1674 | 22.5698 | 25.1923 | 25.1923 |
| L44-N12797- | R | 22.2658 to 27.0903 | 24.7737 | 24.9886 | 24.7817 |
| L44-N12797+ | O | -0.0001 to -0.0001 | -0.0001 | -0.0001 | -0.0001 |
| L44-N12797+ | R | 0.0000 to 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| L44-N10594- | O | 0.0659 to 0.1585 | 0.5831 | 0.1169 | -0.0086 |
| L44-N10594- | R | -0.0069 to 0.1996 | 0.0251 | -0.0047 | -0.0047 |
| L44-N10594+ | O | 1.4216 to 2.0995 | 4.0425 | 1.5467 | 1.3074 |
| L44-N10594+ | R | 1.0365 to 1.2830 | 4.3925 | 1.3778 | 1.0943 |
| L49-N22962- | O | 0.5052 to 0.7596 | 0.2052 | 0.5165 | 0.3963 |
| L49-N22962- | R | 0.7316 to 1.1740 | 0.4976 | 0.9991 | 0.8748 |
| L49-N22962+ | O | 12.7663 to 16.9324 | 16.3344 | 14.3376 | 13.0669 |
| L49-N22962+ | R | 20.0560 to 21.4914 | 24.0585 | 21.6538 | 20.1411 |

## Activation magnitude

The median signed tail magnitude is estimated on eligible recorded reference firings, separately for each pole and split. Held-out cases on the primary matched sample are divided at that median. The three large-effect poles show larger excess rates above the median in both splits. L49-N22962+ has a negative excess below or at the median in both splits and a positive excess above it. The strata can differ in context composition; this is an observational comparison within the recorded tail, not a causal dose-response test.

| Pole | Split | Lower n | Lower excess (pp) | Higher n | Higher excess (pp) |
|---|---|---:|---:|---:|---:|
| L43-N22771- | O | NA | NA | NA | NA |
| L43-N22771- | R | NA | NA | NA | NA |
| L43-N22771+ | O | 95 | 66.5614 | 125 | 79.8322 |
| L43-N22771+ | R | 95 | 70.2269 | 99 | 76.8878 |
| L44-N12797- | O | 229 | 13.2818 | 272 | 35.4618 |
| L44-N12797- | R | 228 | 14.8117 | 214 | 36.1301 |
| L44-N12797+ | O | 425 | -0.0002 | 560 | 0.0000 |
| L44-N12797+ | R | 454 | 0.0000 | 498 | 0.0000 |
| L44-N10594- | O | 425 | -0.0132 | 542 | 0.1795 |
| L44-N10594- | R | 368 | 0.2669 | 272 | -0.0029 |
| L44-N10594+ | O | 469 | 1.4717 | 554 | 1.6128 |
| L44-N10594+ | R | 304 | 1.2863 | 293 | 1.0113 |
| L49-N22962- | O | 440 | 0.1814 | 464 | 0.8123 |
| L49-N22962- | R | 425 | -0.0411 | 446 | 1.9679 |
| L49-N22962+ | O | 42 | -5.1808 | 61 | 26.8838 |
| L49-N22962+ | R | 56 | -2.0613 | 45 | 49.3687 |

## Longer context and within-document matching

Three-token matching uses a common case subset with at least 20 reference occurrences for each context length. Three-token reference positions also require a valid second predecessor; the two-token reference rates retain their original eligibility criteria. The excess for L44-N12797- decreases from 28.95 to 22.02 pp in O and from 22.30 to 13.44 pp in R. L43-N22771+ retains a large excess but only 42 and 19 cases remain. L49-N22962+ has no supported case in O and only one in R. This limits conclusions about longer contexts.

| Pole | Split | Three-token n | Coverage % | Two-token excess (pp) | Three-token excess (pp) | Within-document n (min 5) | Within-document n (min 20) |
|---|---|---:|---:|---:|---:|---:|---:|
| L43-N22771- | O | 0 | NA | NA | NA | 0 | 0 |
| L43-N22771- | R | 0 | NA | NA | NA | 0 | 0 |
| L43-N22771+ | O | 42 | 12.88 | 64.9072 | 64.5744 | 6 | 0 |
| L43-N22771+ | R | 19 | 6.23 | 63.3437 | 61.7521 | 7 | 0 |
| L44-N12797- | O | 117 | 14.36 | 28.9520 | 22.0224 | 30 | 0 |
| L44-N12797- | R | 134 | 20.00 | 22.3005 | 13.4449 | 23 | 1 |
| L44-N12797+ | O | 383 | 27.18 | 0.0000 | 0.0000 | 10 | 0 |
| L44-N12797+ | R | 369 | 27.54 | 0.0000 | 0.0000 | 19 | 0 |
| L44-N10594- | O | 251 | 11.73 | -0.0020 | 0.0000 | 113 | 8 |
| L44-N10594- | R | 142 | 8.47 | -0.0034 | -0.0160 | 91 | 5 |
| L44-N10594+ | O | 187 | 7.39 | 2.6691 | 2.6629 | 113 | 6 |
| L44-N10594+ | R | 144 | 9.70 | 0.6857 | 0.6861 | 58 | 3 |
| L49-N22962- | O | 133 | 6.16 | -0.0742 | -0.2760 | 25 | 1 |
| L49-N22962- | R | 95 | 4.58 | 3.1167 | 3.1355 | 29 | 4 |
| L49-N22962+ | O | 0 | 0.00 | NA | NA | 3 | 0 |
| L49-N22962+ | R | 1 | 0.69 | 0.0000 | 0.0000 | 0 | 0 |

Within-document matching excludes the recorded target-pole tail positions and requires the same two-token context in other eligible positions in that document, with external two-token support of at least 20. It is a descriptive sensitivity check using the evaluation documents, not a held-out prediction. At the stricter within-document threshold, no pole/split has more than eight cases. Document and topic effects remain unresolved.

## Method

- Data: [Marin 32B Neuron Atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas), revision `6402b9eb747e285b2809d0c51a1b1b8bc2da27a8`, prefix `pilot/fineweb-10m-sparse`.
- Neurons: L43-N22771, L44-N12797, L44-N10594 and L49-N22962, both signs. The four neurons were chosen from PR #240 to include contrasting prior lens findings, not sampled randomly.
- Use stored `top_ids` for positive and `bottom_ids` for negative activations from the atlas logit lens. The hit outcome is whether the observed next corpus token is one of those ten IDs.
- Join sparse activations to token metadata by `token_idx`. Compute the signed SwiGLU activation `a = gate * sigmoid(gate) * up`. For pole sign `s` (+1 or -1), select recorded positions where `s * a` reaches the corresponding positive-magnitude atlas q999 threshold.
- Require consecutive token indices and positions within the same document for the preceding, current and next token. Three-token matching additionally requires the second predecessor.
- Split the 4,883 documents using NumPy seed 47: 2,441 reference documents and 2,442 evaluation documents, then swap their roles. The two directions use the same corpus and are not independent replications. There are 9,990,618 eligible two-token positions.
- For each held-out firing, estimate the hit probability from all eligible reference positions with identical current token or identical preceding/current token pair. Excess is the mean observed hit indicator minus the corresponding empirical reference probability. Unconditional rates use all eligible reference positions. Reference positions are not verified non-firings.
- Compute token-weighted and equal-document-weighted excess; omit the document with the most matched positions and the document with the most hits separately. Bootstrap 10,000 resamples of matched evaluation documents with replacement, seed 4701, holding reference rates fixed.

## Interpretation and limitations

The lens identifies tokens that occur more often at some recorded strong activations than at reference positions sharing short local contexts. The excess varies substantially across poles and magnitude groups. For L44-N12797-, longer context attenuates the association; for other poles, coverage is too limited for firm conclusions.

The atlas sparse tier retains up to 64 neurons per token position. Missing entries are not known zero activations, and the analysis is conditional on recorded tail firings. Atlas thresholds and lens rankings are provided by the dataset. The document split separates reference-rate estimation from case evaluation but does not make the previously selected neuron set independent of prior corpus findings. Matching does not control the entire preceding sequence, topic, near-duplicate documents or other neurons. Reference-rate uncertainty is not included in the bootstrap. Rare hits and zero-hit samples require particular care. The observed continuations are corpus tokens, not model output probabilities. No intervention was performed; the results do not establish causal effects or whether any computation can be removed.

## Reproduction

Run from this directory with Python 3.12 and the versions used for the recorded run (`duckdb==2.0.1`, `numpy==2.5.5`). The script reads Parquet data from the pinned Hugging Face revision through DuckDB and requires network access. It uses CPU only.

```sh
python -m pip install duckdb==2.0.1 numpy==2.5.5
python -X utf8 analyze.py --output reproduced.json
python -m unittest test_analysis.py
```

`results.json` contains the original expanded evaluation, including the reference document IDs and all sensitivity results. The tests check exact matching on synthetic examples and consistency of the saved summary counts and rates.
