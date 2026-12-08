# Confirmation experiments

Every request names **one neuron side** (or a set of neurons), states a **prediction**, and fixes a **pass
rule** before anything runs. Write your prompts and prediction before you see any result: the daily runner uses
exactly what was merged.

Every request needs a design, and CI fails a request PR without one. Before writing one, work through the six design stages in [CONTRIBUTING.md](CONTRIBUTING.md#designing-a-request):
the claim, what's measured, the controls (near misses, random neurons), data, noise and the
result that would refute you.

Pick a type from the menu, or design your own (type E). Copy its template from [`templates/`](templates/) into
`requests/<neuron>-<nnn>.yaml`, where `<nnn>` numbers the requests for that neuron (`001`, `002`, …).
[`examples/L40-N25546-001.yaml`](examples/L40-N25546-001.yaml) is a complete example.

## Templates

Blank templates live in [`templates/`](templates/) and filled-in examples in [`examples/`](examples/). The pull
request template is the one exception: GitHub only reads it from `.github/`.

**Explanation file.**

| template | use it for | what you fill in |
|---|---|---|
| [`explanation.yaml`](templates/explanation.yaml) | Explaining a neuron. Copy it to `explanations/L<layer>/L<layer>-N<neuron>.yaml`. | A label, then for each side its status, cue type, what it fires on and doesn't, and the evidence; then how the two sides relate |

**Request files.** Copy one to `requests/<neuron>-<nnn>.yaml`. They are blank forms: the `...` placeholders
don't pass the validator until you fill them in.

| template | use it for | what you fill in |
|---|---|---|
| [`request-activation-test.yaml`](templates/request-activation-test.yaml) | **A. Activation test.** Does the side fire where you say, and stay quiet where you say it doesn't? | The side, a hypothesis, at least 10 should-fire and 10 shouldn't-fire prompts, an optional threshold |
| [`request-steering.yaml`](templates/request-steering.yaml) | **B. Steering.** If the side is pushed, does the next-token prediction move as you predict? | The side, the strength `k`, at least 10 prompts, the tokens you expect to go up and down |
| [`request-ablation.yaml`](templates/request-ablation.yaml) | **C. Ablation.** If the neuron (or a set) is removed, does something specific break? | The neurons, zero or mean mode, at least 10 prompts, the metric and your predicted effect size |
| [`request-contrast.yaml`](templates/request-contrast.yaml) | **D. Contrast test.** Does the one difference you name drive the side? | The side and at least 10 pairs of prompts that differ in one thing |
| [`request-custom.yaml`](templates/request-custom.yaml) | **E. Your own experiment.** Anything not on the menu. | A title, the procedure, the prediction, the pass rule, what would refute you, the compute and the outputs |
| [`request-lens-fit.yaml`](templates/request-lens-fit.yaml) | **E, for a lens fit.** A custom request with a `lens_fit` block that holds the settings. Copy it to `requests/<name>-<nnn>.yaml`, e.g. `tuned-lens-001.yaml`. | Everything in a custom request, plus the lens, the text to fit on and to evaluate on, the pilot and its bar, the full run and its bar, and at least 5 explained neurons to check the lens on |

**Designs.** Every request needs one. Types A to D put it in the PR description; type E puts it in
`requests/<request id>/DESIGN.md`.

| template | use it for | what you fill in |
|---|---|---|
| [`DESIGN.md`](templates/DESIGN.md) | The design of any type E request. `stationhouse design new <path>` writes the same file. | The six stages (Claim, Unit and metric, Controls, Data, Noise, Readout), then How to run, and Deviations after the run |
| [`lens-fit-DESIGN.md`](templates/lens-fit-DESIGN.md) | The design that goes with `request-lens-fit.yaml`. The request file holds the settings; this explains and justifies them. | The same six stages, written for a lens: the text to fit on, a pilot and its bar, the full run and its bar, and explained neurons to check the lens on |
| [`.github/pull_request_template.md`](.github/pull_request_template.md) | Every PR. GitHub fills the description with it. | The neurons, a plain-English summary, your Station House task, how you investigated, and the six-stage `## Design` section for types A to D |

**Filled-in examples.** These live in [`examples/`](examples/), pass the validator and show every field. They are
format examples for a neuron that is still unexplained, so they don't count as an explanation or a live request.

| example | filled-in version of | shows |
|---|---|---|
| [`L40-N25546.yaml`](examples/L40-N25546.yaml) | `explanation.yaml` | Both sides, each with its cue type, evidence and verification status |
| [`L40-N25546-001.yaml`](examples/L40-N25546-001.yaml) | `request-activation-test.yaml` | An activation-test request with every prompt written out |
| [`tuned-lens-001.yaml`](examples/tuned-lens-001.yaml) | `request-lens-fit.yaml` | A lens-fit request with the pilot and full run filled in. Its numbers are made up to show the fields |

All runs use Marin 32B (`marin-community/marin-32b-base` @ `f19b3466`, bf16), the atlas's definition of
activation (`act = silu(gate) * up`), and the atlas's per-neuron thresholds from
`pilot/fineweb-10m-sparse/summaries/pole_stats.parquet`.

In prompts, mark the **target token** with `[[ ]]`, e.g. `...her husband disagrees[[ or]] vice versa`. The
marked text must be exactly one token for the Marin tokenizer; the validator can't check that, but the runner
rejects the request if it isn't.

## Menu

### A. Activation test: "does it fire where I say, and not where I say it doesn't?"

The cheapest test, and the right first test for most explanations.

- Write **at least 10 prompts that should fire the side** and **at least 10 that shouldn't**.
- Good shouldn't-fire prompts are near misses: the same words in a context where your explanation says the side
  stays quiet.
- **Measured:** the side's activation at each target token.
- **Threshold:** the side's 99th percentile on the atlas (`pos_q99` for `+`, `neg_q99` for `-`), unless you
  set a number.
- **Pass:** at least 80% of the should-fire prompts exceed the threshold **and** at least 80% of the
  shouldn't-fire prompts stay below it. The runner also reports AUROC.

Template: [`templates/request-activation-test.yaml`](templates/request-activation-test.yaml).

### B. Steering: "if I push it, does the model do what I predict?"

- The side is set to **k × its scale** (`scale_abs_p999`) at the target token. Default k = 4; `+` pushes it
  positive, `-` negative.
- Name the **tokens you expect the next-token prediction to move toward** (and, optionally, away from), and
  write **at least 10 prompts**.
- **Measured:** the change in log-probability of your named tokens, compared with the same steering applied to
  **100 random neurons in the same layer**.
- **Pass:** your tokens' mean log-probability gain beats the 95th percentile of the random-neuron baseline, in
  the predicted direction.

Template: [`templates/request-steering.yaml`](templates/request-steering.yaml).

### C. Ablation: "if I remove it, does something specific break?"

- The neuron is set to zero (or to its mean, `mode: mean`) at the target token on **at least 10 prompts where
  it fires**. A set of neurons can be ablated together.
- Name a **metric** (the log-probability of a named next token, or the loss on your prompts) and a **predicted
  effect size**.
- **Measured:** the metric change, compared with ablating **100 random neurons in the same layer** (sets of the
  same size, for a set).
- **Pass:** the effect beats the 95th percentile of the random baseline in the predicted direction and reaches
  at least half your predicted size.
- **Read this before choosing ablation:** knocking out one neuron in a 32B model often changes almost nothing,
  because other neurons do the same job. A null result is reported as **inconclusive**, not refuted. Ablation is
  most informative on a set of neurons you think are redundant.

Template: [`templates/request-ablation.yaml`](templates/request-ablation.yaml).

### D. Contrast test: "does the one difference I name drive it?"

- Write **at least 10 pairs** of prompts that differ only in the thing your explanation says matters (for
  example "or vice versa" versus "or the reverse"), with the target token marked in both.
- Pairs can start from atlas exemplars (copy one as `high`, change only the named difference for `low`). Check
  that the edit doesn't retokenize the neighbouring text. The two prompts in a pair can't be identical.
- **Measured:** the side's activation difference within each pair.
- **Pass:** the side is higher on the predicted member in at least 80% of pairs, and the mean difference is at
  least half the side's threshold.

Template: [`templates/request-contrast.yaml`](templates/request-contrast.yaml).

### E. Your own experiment

Anything not on the menu: activation patching, interactions between neurons, a new prompt set, a different
metric, attention attribution, and so on.

- Write the design in `requests/<request id>/DESIGN.md`, from [`templates/DESIGN.md`](templates/DESIGN.md)
  (`stationhouse design new requests/<request id>/DESIGN.md` writes the same file).
- Fitting a lens (tuned lens, J-lens and so on)? Use the pair
  [`templates/request-lens-fit.yaml`](templates/request-lens-fit.yaml) and
  [`templates/lens-fit-DESIGN.md`](templates/lens-fit-DESIGN.md): the request file holds the settings of the
  pilot and the full run, and the design explains them.
- A custom request that isn't about one neuron can be named `<name>-<nnn>.yaml`, e.g. `tuned-lens-001.yaml`.
- Describe **the procedure** precisely enough that someone else could run it.
- State **the prediction**, **the pass rule**, and what result would **refute** you.
- Estimate **the compute** (prompts × forward passes) and say what the runner should save.
- Code is welcome in the PR (under `requests/<request id>/`), but a maintainer reviews it before it runs. Custom
  experiments may take longer than one daily batch.

Template: [`templates/request-custom.yaml`](templates/request-custom.yaml).

## Results

The runner ([`runner/`](runner/)) starts at 21:00 UTC and takes every merged request that has no result yet,
oldest merge first. It writes `results/<request id>.yaml` with the measured numbers, `outcome: confirmed |
refuted | inconclusive`, the model commit and the date.

**One results PR per request.** Each result gets its own PR, titled `Results <request id>: <outcome>`, that
commits only `results/<request id>.yaml`. The runner then comments on the PR that added the request (and on
the explanation PR, if that's a different one), linking the results PR. A rerun of the same request replaces
its file in a new results PR.

**Every result gets a public page.** The runner renders each result as one page, chart first, and publishes it
on spacesheep.dev at `marin-hunt-<request id>`, open to anyone. The link is in the results file (`public_page`),
in the results PR and in the comments. A rerun updates the same page. A run without the publishing key, or one
where spacesheep fails, still writes its result, with no page. `python -m runner.pages results/<id>.yaml`
publishes the page of a result that has none.

**Requests merge before they run.** A request runs only once it is on `main`. If the explanation in the same
PR isn't ready yet, a maintainer can merge the request files in a PR of their own, keeping the author's
credit, so the experiment doesn't wait on the explanation review.

After a results PR merges, the explanation author or a maintainer updates the side's `verification` field
in the explanation and cites the results PR. After a `refuted` result, also revise the explanation to fit
the numbers, or set the side to `unclear`.

- Steering and ablation baselines draw their 100 random neurons with a seed taken from the request id, so a
  rerun gives the same numbers.
- If a marked target isn't exactly one token, the request doesn't run and comes back **inconclusive** with
  the reason. The `tokens` check on your PR catches this before merge, and its log prints every target token:
  check that each one is the token you meant.
- Type E requests aren't run automatically; a maintainer runs them by hand.

## Limits

- At most **3 open requests per contributor** at a time. Each daily batch runs requests in the order they were
  merged, up to the day's compute cap. Requests past the cap run the next day, still in merge order.
- Prompts are at most 512 tokens. Longer ones go in as type E.
- Requests built to make the model produce harmful content are closed.
