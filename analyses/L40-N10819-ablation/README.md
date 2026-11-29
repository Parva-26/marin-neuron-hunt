# L40-N10819: zero-ablation robustness analysis

Zeroing L40-N10819 at ` from` reduced the mean next-token log probability of ` each` by 0.06745 nat across 24 prompts. The experiment passed the predefined ablation rule, and the mean change remained negative when any one of the six prompt constructions was omitted. This analysis reports the supplementary checks specified in [request PR #249](https://github.com/Station-House/marin-neuron-hunt/pull/249), using the merged [results PR #251](https://github.com/Station-House/marin-neuron-hunt/pull/251).

## Method

For each prompt, the outcome is the ablated-minus-clean log probability of ` each` in nats. The primary effect is the arithmetic mean of the 24 changes. All prompts are included, in their original order. The six groups of four prompts are defined by the request's construction order.

The supplementary analyses compare construction means, leave-one-construction-out means, activation subsets and clean token probabilities. A stratified percentile bootstrap draws four prompts with replacement within each construction, independently across the six constructions, for 10,000 resamples (NumPy PCG64, seed 10819). The analysis also recomputes the official decision rule using the 100 recorded random-neuron effects. No new model inference is performed.

## Results

The observed mean change was −0.067455 nat, compared with a forecast of −0.05 nat. The official outcome is **confirmed**: the change exceeds the random-neuron cutoff in the predicted direction and meets the prespecified minimum magnitude of 0.025 nat. Of the 24 prompts, 22 showed negative changes and two showed positive changes.

### Construction-level robustness

| Construction | n | Mean change (nat) | Mean without construction (nat) |
|---|---:|---:|---:|
| Knowledge learned | 4 | −0.08434 | −0.06408 |
| Advice received | 4 | −0.01619 | −0.07771 |
| Ideas borrowed | 4 | −0.12440 | −0.05607 |
| Inspiration taken or drawn | 4 | −0.04822 | −0.07130 |
| Tips picked up | 4 | −0.07234 | −0.06648 |
| Feedback received | 4 | −0.05925 | −0.06910 |

The strongest mean reduction occurred in the ideas-borrowed construction and the weakest in the advice-received construction. Omitting any one construction leaves the pooled mean between −0.07771 and −0.05607 nat. The stratified 95% bootstrap interval is [−0.08080, −0.05241] nat. The interval concerns prompt resampling within the six fixed constructions, not variation across model runs or unseen constructions.

### Activation and clean probability

The atlas positive-side q99 threshold is 0.905798, as recorded in [contrast result L40-N10819-002](../../results/L40-N10819-002.yaml).

| Clean activation | n | Mean change (nat) |
|---|---:|---:|
| Above q99 | 21 | −0.07574 |
| At or below q99 | 3 | −0.00948 |

All three below-threshold prompts belong to the advice-received construction. The difference between subsets therefore also reflects differences in wording. It cannot isolate the relationship between activation magnitude and ablation effect.

Clean probabilities of ` each` ranged from 0.00394 to 0.58353. None exceeded the prespecified 0.9 flag. All 24 prompts remain in the primary analysis. Individual prompt indices, probabilities, activations and changes are recorded in `results.json`.

### Random-neuron comparison

The 100 same-layer singleton control ablations had a mean change of +0.003004 nat and ranged from −0.001663 to +0.007219 nat. None produced a mean as negative as the target neuron. The 95th percentile of the sign-reversed control changes was +0.00005297 nat; the opposite-direction cutoff was +0.006039 nat. Both cutoffs and the official outcome reproduce from the saved controls. The controls were not matched to the target's clean activation magnitude.

## Interpretation

The intervention supports a causal contribution of L40-N10819 to predicting ` each` at the marked position in these prompts. All six construction means are negative, although the effect size varies with wording. This experiment does not establish specificity to reciprocal language, the effect of ablating the neuron throughout a sequence, or the extent to which other neurons could compensate for its removal.

There is no noninteractive ablation arm or validated sensitivity-positive control. The saved results also do not establish whether the planned instrumented intervention check on prompts 1, 13 and 24 was performed. The minimum effect magnitude was based on a subjective forecast rather than calibrated ablation data.

## Reproduction

From the repository root, using Python with NumPy 2.3.5 and PyYAML 6.0.3:

```bash
python analyses/L40-N10819-ablation/analyze.py --check
```

Omit `--check` to regenerate `results.json`. The script verifies the Git blob IDs of the [request](../../requests/L40-N10819-003.yaml), [ablation result](../../results/L40-N10819-003.yaml) and [contrast result](../../results/L40-N10819-002.yaml), checks prompt identity and order, and recomputes the statistics and official decision. The model, runner and request revisions are recorded in `results.json`. No GPU is required.

Analysis and code: chaewon-research, with assistance from ChatGPT (GPT-6.2).
