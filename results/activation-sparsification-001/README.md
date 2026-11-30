# activation-sparsification-001: magnitude-based MLP activation sparsification

Request: [`requests/activation-sparsification-001.yaml`](../../requests/activation-sparsification-001.yaml) (PR #261, design:
`requests/activation-sparsification-001/DESIGN.md`, Experimentation Wizard session `ds_StDp35E7YujCzqVBxw1FFo`).
Result: [`results/activation-sparsification-001.yaml`](../activation-sparsification-001.yaml), outcome **inconclusive**.

Question (Tigges et al. 2026, "Neurons as an Interpretable Basis"): if Marin 32B keeps only the largest 4,992 of 27,648
MLP activations per token in every layer (18%, the fraction Goodfire kept in Qwen), does next-token loss rise by at most 5%,
and does that beat keeping random coordinates by more than 5% of intact loss?

**Answer: right on the line.** Loss rose 5.09%, with one-sided 95% bounds of 4.6% to 5.6%, so the 5% criterion is
neither met nor refuted. Random retention at the same budget is far worse (about +690%), so the second criterion passes
easily, as the design expected.

| Kept per token and layer | Relative loss | One-sided 95% bounds | Forward KL | Top-1 agreement |
|---|---|---|---|---|
| 13,824 (50%) | +0.2% | 0.19 to 0.27 | 0.007 | 0.96 |
| 6,912 (25%) | +2.3% | 2.05 to 2.54 | 0.060 | 0.89 |
| **4,992 (18%)** | **+5.1%** | **4.6 to 5.6** | 0.127 | 0.84 |
| 3,456 (12.5%) | +10.8% | 9.9 to 11.7 | 0.267 | 0.78 |
| 2,160 (7.8%) | +36% | 33.4 to 38.8 | 0.848 | 0.62 |
| 1,382 (5%) | +111% | 104 to 118 | 2.54 | 0.37 |

Intact loss is 2.258 nats per token over 256 documents × 256 targets.

- The author predicted +4% (80% interval 1% to 12%) at 4,992. The result is inside it. At 2,160 they predicted 3% to 25%;
  +36% is a prediction miss, so loss climbs steeply below about 12% retention.
- Top-1 agreement at 4,992 is 0.84, below the descriptive 95% bar, so "largely preserves the model's predictions" doesn't hold.
- Excluding the first 16 or 32 targets doesn't change the picture (+5.3% each, bounds about 4.8% to 5.8%).
- Static control (the same frozen top coordinates at every token): +218% at 4,992 and +327% at 2,160, far worse than per-token
  selection. By the preregistered rule these are **inconclusive**, because the two calibration halves share only 1,746 of
  the top 4,992 coordinates in the worst layer (the rule needs 3,994 in every layer). Layers 44 to 56 are the least stable.
- The design's follow-up for an unresolved loss criterion is a separately preregistered precision study on new documents,
  not extending this sample.

## Gates

All pilot gates passed before the evaluation: exact full-retention logits and intervention integrity at every layer and
position, positive control (random 1,382, seed 48) at +1,089% (threshold 5%), pilot paired SD 4.04 pp (limit 6.4), and
projected evaluation time 1,588 s within the 5,400 s available. The full run took 1,090 s on one H200.

## Method and deviation

The request's own `run_experiment.py` and `summarize_results.py` at `2a2a0671`, unmodified, on one Modal H200 through
[`modal_261.py`](modal_261.py). Both manifests were rebuilt from the pinned atlas revision and matched their SHA-256 hashes.
The one deviation: weights load from the bf16 copy of `marin-community/marin-32b-base@f19b346` on the `marin-neuron-atlas`
Modal volume (identical weight map, fp32 cast to bf16) instead of the hub's 130 GB fp32 checkpoint. The runner casts to bf16
anyway ([`deviation.json`](deviation.json)).

## Files

Here: `summary.json` (all bounds, per-layer overlaps, BOS diagnostics, document influence), `run.json` (environment,
timing, gates), `pilot.json`, `deviation.json`, `modal_261.py`.

In the activations bucket, `experiments/activation-sparsification-001/`:

- `run-2026-11-29/`: everything above plus `evaluation.json` (per-document loss, KL and agreement for all 28 conditions)
  and `rankings.json` (frozen static rankings).
- `intact-dense-v1/`: dense activations of the intact model for all 296 documents (calibration, pilot, evaluation) ×
  257 tokens, BOS included. MLP activations (`down_proj` input, 27,648 fp16) for layers 00 to 63 and the residual stream for
  layers 00 to 64, 257.6 GB. Token and document tables are in the text bucket under the same prefix.
