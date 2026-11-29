## Neuron(s)

<!-- e.g. L40-N25546. List every neuron whose explanation this PR changes. Claim them on Station House first
(the project's Neurons tab); a PR on an unclaimed neuron claims it for you. CI fails if someone else holds one. -->

## In plain English

<!-- Required for any PR that adds or changes an explanation; CI fails without it. In a sentence or two per
neuron, say what you believe it does, for someone who hasn't read the YAML: no field names, no statistics.
Cover both sides, and say plainly when a side is unclear. With several neurons, start each with its id. -->

## What's in this PR

- [ ] An explanation: `explanations/L<layer>/L<layer>-N<neuron>.yaml`, covering **both sides**
- [ ] A confirmation-experiment request: `requests/<neuron>-<nnn>.yaml` (type: activation-test / steering / ablation / contrast / custom)
- [ ] An alternative to an existing explanation, plus the request that would tell them apart

## Station House

<!-- Which task is this for? After "Task:" below, write the task's name or its number from the Tasks tab,
https://stationhouse.ai/marin-neuron-atlas/tasks (its link works too). That is all it takes to be credited:
the PR is listed on the task under your name, and the task is on your Station House list. Credit goes to the
GitHub account verified on your Station House profile, and you need to have joined the project.
If this is new work that fits none of the tasks there, write "new" and say in a few words what it is:
a lead will make a task for it, or point you to one. -->

Task:

<!-- Required for a request PR (CI's `design` check fails without it); delete for an explanation-only PR.
Run the design through the Experimentation Wizard (Claude Code: the stationhouse plugin; otherwise
`stationhouse design start`), then paste the line `stationhouse design finalize` gives you. See
CONTRIBUTING.md, "Before you open the PR". -->

Design-Session: ds_

## How you investigated

<!-- Data prefix, tools, queries or notebooks. If an agent wrote it, name the model or agent (also in `by`). -->

## Design

<!-- Required for a confirmation-experiment request (CI's `design` check fails without it); delete this
section for an explanation-only PR. One or two
lines each, written before any result. See CONTRIBUTING.md, "Designing a request". Type E: put it in
requests/<request id>/DESIGN.md instead and link it here. -->

### Claim

<!-- The side and the one-sentence prediction. -->

### Unit and metric

<!-- How many prompts per group; what's measured at the target token. -->

### Controls

<!-- Your near misses (same target token, wrong context), the random-neuron baseline, the other side. -->

### Data

<!-- Atlas prefix; non-firing checked in `deep`. -->

### Noise

<!-- How far expected activations sit from the threshold; why this many prompts is enough. -->

### Readout

<!-- The pass rule, and the result that would refute the explanation. -->

## Checklist

- [ ] `python scripts/validate.py` passes
- [ ] I wrote the request's prompts and prediction before seeing any result for them
- [ ] The `## Design` section is filled in (the `design` check passes)
- [ ] The `Task:` line says which Station House task this is for (or `new`, and what it is)
- [ ] The design went through the Experimentation Wizard and its `Design-Session:` line is in the Station House section
- [ ] Each marked `[[target]]` is a single token for the Marin tokenizer
