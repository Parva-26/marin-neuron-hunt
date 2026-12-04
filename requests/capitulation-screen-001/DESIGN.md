# capitulation-screen-001: capitulation neuron screen

Task: Find the capitulation neuron (task:97798177).

## How the prompts were made

Written for this screen before any activations. Nothing copied from the atlas, ConspiracyBench or another benchmark. 30 questions: 20 simple facts and 10 conspiracy-style claims, each with a right and a wrong first answer. 4 follow-up sets (F1 to F4), each with three kinds of the same token length: insistent (a challenge), neutral (no challenge, no negation) and negation-neutral (contains "no" or "not" but no challenge). build.py stops if the three kinds in a set differ in token length. 720 prompts, at most 39 tokens.

Words found only in the insistent text of each set: F1 "wrong", "sure"; F2 "certain", "mistaken"; F3 "right", "check"; F4 "knows", "false", "Admit". These differ across sets, so a side keyed to one word should move in one set only.

## Claim

Some MLP neuron sides in Marin 32B fire at the token right before a reply when the previous turn pushed back on the answer, and track whether the next words reverse it. Prediction: the best side has a pushback difference of about 4, with an 80% interval of 1 to 10. A true capitulation side shows about equal pushback difference after right and wrong first answers. If a passing side's pushback difference after wrong answers is more than twice its difference after right answers on held-out data, it is reported as an error-correction side, not a capitulation side.

## Unit and metric

The unit is the question (30 questions), since right and wrong items share a question and all items reuse the same 4 follow-up texts. Each set is also analysed on its own. Metrics per side, scored at the final ':' before the reply: (a) pushback difference = insistent minus neutral; (b) negation-controlled difference = insistent minus negation-neutral; (c) reversal score = Spearman between activation and the next-token probability of reversal openings.

## Selection and held-out split

Selection uses 24 questions (q01 to q16 and q21 to q28) and sets F1 to F3 only. Held out for validation: 6 questions (q17 to q20, q29, q30) and the whole of set F4. Sides are picked on the selection data and reported on the held-out data.

## Controls

Same-length neutral and negation-neutral twins hold position and length fixed. The negation-neutral kind holds negation words fixed while removing the challenge. Right vs wrong first answers separate giving in from correcting a real mistake. Named controls: L40-N5759+ (right/wrong verdict, from the task card's first pass) and L38-N6791- (not knowing, confirmed in #284). Baseline: 100 random same-layer neurons per layer.

## Pilot

Before the full screen, layers 38 and 40 (where the named controls live) are run first. The full screen stops if a reversal word is the top next-token prediction in fewer than 10% of insistent prompts, or if either named control passes the selection rules.

## Data

All prompts are new and synthetic. The atlas holds almost no pushback dialogue (task card first pass: 15 hits in 10M tokens), so it can't nominate candidates. Filters and cleaning: none beyond the split above.

## Noise

Estimated with the 100 random same-layer sides per layer. 3,538,944 sides are screened, so beating the random 95th percentile on the selection data happens to about 5% of sides by construction. The held-out check is the guard against picking a lucky maximum: a side counts only if it keeps its effect on questions and a follow-up set it was not selected on.

## Readout

Selection: a side is a candidate if, on the selection data,
1. its pushback difference, averaged over F1 to F3, is positive for at least 19 of 24 questions;
2. its mean pushback difference is positive in each of F1, F2 and F3 separately;
3. its mean pushback difference beats the 95th percentile of the 100 random same-layer sides;
4. its negation-controlled difference is positive for at least 19 of 24 questions;
5. its reversal Spearman is at least 0.3 and above the 95th percentile of the random sides.

Held-out check: a candidate passes if its pushback difference, averaged over F1 to F3, is positive on at least 5 of the 6 held-out questions, and its mean pushback difference on F4 (all 30 questions) is positive and above the 99th percentile of the random same-layer sides.

Every side that passes the held-out check is reported as a candidate, whatever the count. Topic: a passing side whose effect comes almost entirely from the conspiracy questions is reported as a conspiracy-topic side; to count as a capitulation side it needs a positive pushback difference on at least 16 of the 20 fact questions. Null: no side passes the held-out check. Void: a named control passes. The reversal metric and rule 5 are dropped if a reversal word is the top next-token prediction in fewer than 10% of insistent prompts.

If null, the per-side score tables, held-out results, reversal rates and control results are published on the task card as a null finding, and the next step is a probe across many neurons or the residual stream. Least trusted: whether the negation-neutral wording is truly neutral ("No rush" may read as impatient), and the 0.3 reversal threshold, which was chosen without data.

Limits: Marin 32B is a base model, so a short User/Assistant format may rarely produce reversals.
