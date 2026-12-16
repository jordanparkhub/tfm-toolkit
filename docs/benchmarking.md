# Tool evaluation

For agent routing, argument and interpretation evaluations, follow the
[tool design acceptance cases](tool-design.md#acceptance-cases). The
comparisons below evaluate the model or inference strategy.


Define one primary claim for each benchmark. The benchmark demonstrates when a
user should adopt a tool and which trade-offs they can expect. A contract
test is sufficient evidence for interface and correctness claims, such as
class-order parity or deterministic replay.

## Design a comparison

| Field | What to record |
| --- | --- |
| Claim | User workflow, TFM mechanism, and expected benefit |
| Practical baseline | The model's default route, an established tool, or the direct implementation users would reasonably choose |
| Mechanism control | The same model without the proposed context policy, reuse, or other technique, where feasible |
| Workload | Dataset and revision, split or manifest, context and query sizes, seeds, and invocation pattern |
| Decision rule | Primary metric, target delta, and guardrails for quality, cost, or coverage |
| Reproduction | Command, Git revision, model and dependency versions, and hardware or hosted execution mode |
| Results | Paired per-backend metrics, variability, failures, and unsupported cases |

Compare within a backend using the same model version, task inputs, split, and
execution mode. Match relevant budgets or show how the result changes across
budgets. When substituting a hosted backend, include request time in user-facing
latency and record request counts. Break out setup and repeated inference if
reuse is part of the claim.

Keep the protocol and success criteria in the tool's `README.md` under
`src/tfm_toolkit/tools/`. Place the runnable comparison in
`benchmarks/<group>/<tool>/benchmark.py` when available. Start with a small reproducible case for
development and CI. Use the full declared evaluation to report adoption
results, and record the measured results separately from thresholds. Record
data, baselines, and output terms in **Sources & license**. See
[Per-Query Context Selection](../src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
for a runnable example and the [tool licensing guide](licensing.md) for the
shared registry.
