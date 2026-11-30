# Stored logit-lens rankings and archived steering effects

Task #56 (`task:1b272712`), Use Existing Lenses.

## Question

When a Marin 32B neuron is steered toward a chosen pole, do the target tokens named in existing steering requests appear in the corresponding stored logit-lens tail, and does the intervention increase their aggregate next-token log probability?

This is a retrospective comparison of seven steering requests found by a GitHub code search for `"type: steering" path:results` in `Station-House/marin-neuron-hunt`. All seven requests explicitly use the lens when choosing target vocabulary. The comparison checks those choices against recorded model interventions; it does not measure general lens accuracy on independently selected targets.

## Results

Twenty-four of 27 neuron-target pairs appear in the ten stored tokens promoted by the steered pole. The other three are absent from both stored tails; none appears in the opposite tail. All seven archived interventions have positive mean effects and exceed their recorded same-layer random-neuron 95th-percentile baselines.

| Neuron pole | Archived result | Raised-tail hits | Positive prompt effects | Mean effect (nats) | Random baseline p95 (nats) | Minimum to maximum (nats) |
|---|---|---:|---:|---:|---:|---:|
| L42-N5277+ | [003](../../results/L42-N5277-003.yaml) | 4/4 | 24/24 | 0.6113 | 0.0342 | 0.1519 to 0.8855 |
| L46-N25911+ | [001](../../results/L46-N25911-001.yaml) | 2/2 | 20/20 | 1.0599 | 0.0485 | 0.8933 to 1.3184 |
| L48-N20456+ | [003](../../results/L48-N20456-003.yaml) | 6/6 | 20/20 | 0.8632 | 0.0212 | 0.5891 to 1.2945 |
| L48-N7738- | [001](../../results/L48-N7738-001.yaml) | 2/2 | 20/20 | 1.3969 | 0.0633 | 0.9459 to 1.6381 |
| L54-N9222- | [001](../../results/L54-N9222-001.yaml) | 4/4 | 20/20 | 1.1259 | 0.0483 | 0.8304 to 1.8699 |
| L57-N25368+ | [001](../../results/L57-N25368-001.yaml) | 4/5 | 12/12 | 1.3658 | 0.0567 | 0.6741 to 1.8312 |
| L57-N5873+ | [001](../../results/L57-N5873-001.yaml) | 2/4 | 12/12 | 0.7589 | 0.0289 | 0.5844 to 0.9497 |

The effect for each prompt is the mean change in log probability over the request's specified tokens. Positive prompt effects do not imply that every target token increases. There are 128 prompt instances but only 68 distinct marked prompt strings.

### Targets outside the stored lens tails

For L57-N25368+, ` medical`, ` doctors`, ` physician` and ` healthcare` have stored raised-tail ranks 1, 5, 7 and 9. The token ` health` (ID 2890) is not in either stored tail.

For L57-N5873+, `ality` and `-re` have ranks 4 and 2. The tokens ` reality` (ID 8903) and ` re` (ID 312) are absent from both stored tails. The leading spaces matter for tokenization.

Both L57 requests have positive aggregate steering effects on all 12 prompts. The archived results do not retain separate effects for each named token, so they cannot establish whether the three unlisted tokens were individually promoted. Absence from a stored tail is not a negative lens score or evidence of causal failure.

### Shared prompts

Twenty prompt strings occur in three requests, twenty occur in two, and twenty-eight occur once. The following comparisons use only the exact shared marked prompts; the target lists and steering magnitudes still differ.

| A | B | Shared prompts | Mean A minus B (nats) | A greater than B |
|---|---|---:|---:|---:|
| L42-N5277+ | L48-N20456+ | 20 | -0.2325 | 1/20 |
| L46-N25911+ | L48-N7738- | 20 | -0.3370 | 2/20 |
| L46-N25911+ | L54-N9222- | 20 | -0.0660 | 7/20 |
| L48-N7738- | L54-N9222- | 20 | 0.2709 | 17/20 |

These are descriptive comparisons, not tests of whether one neuron is intrinsically more steerable than another. No independence-based significance test is used.

### Natural firings and forced steering

The earlier [lens-neuron-explanations analysis](../lens-neuron-explanations/README.md) reported that for L48-N20456+ the next corpus token was in the lens top ten at only 1.1% of sampled tail firings (7% of the strongest 100). Here all six selected steering targets lie in the stored raised tail, and the mean aggregate steering effect is +0.8632 nats. The two measurements use different contexts and readouts: observed corpus continuation versus next-token log probabilities after an intervention. The contrast illustrates why weak natural next-token enrichment should not be equated with an absence of causal steering effects.

## Method

1. Read the seven archived results at repository revision `8b59654853b1607fc56237ca128bf8fbdba6525d` and each corresponding request at the result's recorded request commit. The scope is the seven search-discovered records, not an exhaustive survey of all attempted interventions.
2. Use the tokenizer from `marin-community/marin-32b-base@f19b346615212ff9a6d92c10861a9cdb100cbf97`, encoding each target without special tokens as in `runner/prompts.py`. Verify single-token targets, prompt ordering, model revision, random-control counts and consistency of reported mean effects and outcomes.
3. Read the stored `top_ids`, `top_vals`, `bottom_ids` and `bottom_vals` from `pilot/fineweb-10m-sparse/summaries/logit_lens.parquet`. For positive steering, rank the upper tail by descending value; for negative steering, rank the lower tail by ascending value. Resolve ties by token ID. A token absent from the two tails receives no exact rank or score.
4. Compare the stored lens membership to each request's target list. Use the archived mean log-probability change over promoted targets and its recorded random-neuron baseline. All seven requests use `k=4`, 100 same-layer random neurons and no `expect_down` targets; actual imposed activations vary by neuron.
5. Recompute descriptive summaries from the prompt-level effects, counting exact prompt reuse and comparing shared prompts separately. No new model inference is required.

## Reproduce

The lens file is from the [Marin 32B Neuron Atlas](https://huggingface.co/datasets/Station-house/marin-32b-neuron-atlas). The original upload revision is `5784119fe3ae13952ac733de38efafa22d7369db`. The download is accepted only if its length is 118,835,713 bytes and its SHA-256 matches:

```
7152097f01fa7790bb2493589a8579e572eb21c3eabbf3c500a995ed288c6705
```

From this directory:

```sh
python -m pip install duckdb pyyaml transformers
python analyze.py --output results.json
python summarize.py
python -m unittest -v test_summary
```

Alternatively, supply a downloaded copy of the lens file with `--lens-file /path/to/logit_lens.parquet`. The submitted `results.json` was generated using a local checksum-verified copy with DuckDB 2.0.1. `summarize.py` and the tests work offline using that JSON; they do not require the 119 MB atlas file or model weights.

## Limitations and next test

The seven requests use targets selected with the lens, and the archive is a selected sample of interventions. The agreement is conditional on this selection. The recorded random-neuron control compares the mean intervention effect for the selected target set with effects from 100 same-layer neurons. The archive does not retain individual random-control effects for these steering requests, so the published 95th percentiles are used as reported. This comparison does not test token-ranking accuracy across the vocabulary. The archived runner stores an aggregate target effect per prompt; it does not provide token-level changes. The stored lens provides only the two ten-token tails, not the full vocabulary scores. Neither a missing token nor a difference between mean effects across neurons is sufficient to identify lens error.

A useful follow-up would hold the prompts and intervention fixed, measure separate changes for individual tokens in the promoted tail, the opposite tail and independently chosen control tokens, and include more than one intervention magnitude. This would directly test whether signed lens ranking is informative about causal token-level effects.

Analysis code and write-up prepared with ChatGPT assistance. The original steering requests were contributed by `gowrish-kumar-61` (L42-N5277 and L48-N20456), `tumanian` (L46-N25911, L48-N7738 and L54-N9222), and `alexcasper` (both L57 neurons). This analysis uses their archived results.
