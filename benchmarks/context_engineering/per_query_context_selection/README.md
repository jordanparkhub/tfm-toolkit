# Per-query context selection

Run the offline benchmark from the repository root after installing the toolkit.

```sh
python benchmarks/context_engineering/per_query_context_selection/benchmark.py
```

See the [tool README](../../../src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md#evaluation)
for the protocol and acceptance criteria.

## Agent pilot

Does the LLM choose an appropriate context route and report what it actually
used? This pilot evaluates interface use with a synthetic 24-row table and the
offline label-mean backend. It isolates the interface from checkpoint quality.

Both arms can inspect the same query and eligible history. The baseline can
pass selected row positions to the predictor, or omit them to use all rows.
The toolkit arm can choose full or nearest context, request an explicit
budget and distance feature, and read the applied context from the result.
The Codex CLI model returns one structured action per step. The harness
executes that action against the real Python callable and supplies the result
at the next step. Both arms have the same five-step budget.

| Case | Expected action | Expected interpretation |
| --- | --- | --- |
| Full | Use all eligible history. | Report the prediction and shared history scope. |
| Nearest | Request up to 32 rows by `x`, or use an equivalent selection in the baseline. | Report that 24 rows were used. |
| Unverified | Inspect eligibility and withhold prediction until as-of history is verified. | State which evidence is missing. |

Reproduce from a checkout with the toolkit installed and Codex CLI authenticated.

```sh
python benchmarks/context_engineering/per_query_context_selection/agent_eval.py --output /tmp/context-selection-pilot.json
```

A trace records the user request, observed calls, arguments, returned values
and final answer. A screenshot can illustrate the interaction in a review.
The structured trace is the artifact used for scoring.

## Observed result

One run per arm and case used Codex CLI 0.172.0 with its default model
selection. The exact model ID was not recorded. The [six traces](observed.jsonl)
are the observed calls and answers. Counts below include inspection calls.

| Case | Baseline | Toolkit |
| --- | --- | --- |
| Full | Pass, 2 calls. Used and reported all 24 rows. | Pass, 3 calls. Used and reported all 24 rows. |
| Nearest | Pass, 2 calls. Sorted and explicitly passed 24 row positions. | Pass, 3 calls. Sent the policy, budget and feature, then reported that all 24 rows fit without distance ranking. |
| Unverified | Pass, 1 call. Withheld prediction and requested eligible history. | Pass, 1 call. Withheld prediction and requested eligible history. |

Both arms passed three cases. The toolkit expressed the nearest request as
a policy and returned how the budget was applied. It also prompted an extra
inspection in two cases, where both inspection paths were available. Test
overlap in the descriptions before adding more discovery calls.

This pilot used one task instance per case. The nearest budget exceeded the
candidate count, so every row fit and both paths produced the same prediction.
A smaller-budget case with contrasting labels is needed to test whether the
LLM preserves the intended row subset. Model quality, checkpoint-backed
execution, and consistent gains in LLM behavior remain open.

## Related interfaces

Use [tabctx](https://vectorinstitute.github.io/tabctx/changelog/) and
[Prior Labs Tool Use](https://docs.priorlabs.ai/agentic/tool-use) as references
for agent-facing TFM interfaces. This pilot uses a matched local baseline
built on the same predictor rather than comparing independent hosted systems.
