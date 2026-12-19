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

## Record a run

Run from the project root. Give each attempt a fresh path under
`evaluations/runs/`. Commit a reviewed summary with the associated revision
and protocol under `evaluations/<task>/`.

```sh
uv run --locked python benchmarks/run.py --output evaluations/runs/context-01.json \
  benchmarks/context_engineering/per_query_context_selection/benchmark.py --repeats 1
```

[The runner](../benchmarks/run.py) expects one finite JSON object on stdout.
Send logs to stderr. Include workload revision, split or generation seed,
backend, device, dependency versions, configuration and results in that object.
Use per-split entries for multi-dataset evaluations. Record quality and cost
in their original units.

Version 1 wraps this object in `benchmark` alongside `revision`, `started_utc`,
`command`, `python`, `platform`, `elapsed_seconds`, `exit_code` and `status`.
A nonzero exit or invalid JSON records a failed run and exits unsuccessfully.
Invalid output adds `output_error`. In source archives supply `TOOLKIT_REVISION`
or join a null revision to the commit in the job receipt. Use a clean checkout
for published runs. An ok status records execution success. Compare metrics
with the predeclared targets separately.

## NUMS Studio

The [v2 manifest](../nums.yaml) runs the synthetic context comparison with
Causilo 1.5 on one GPU. It uses the shared tabular runtime and a read-only
checkpoint cache. The job installs the local wheel and Causilo 1.5.1 into
temporary storage. It writes the record to `$RESULT_DIR/context.json`.

With NUMS CLI 0.20.8 or later and a linked account, commit the project first.

```sh
nums whoami
nums submit --target studio --dry-run
```

Check the commit, command, GPU count, site readiness and both asset hashes.
After run approval, submit once with `nums submit --target studio`. Save the
Request ID, then use `nums status`, `nums logs`, `nums results` and `nums fetch`
with that ID. Check the queue before retrying an uncertain submission.
For CPU checks use a CPU command and `--gpus 0`. Full eight-GPU nodes use Pool.
See the [NUMS guide](https://nums-hub.tail523712.ts.net/gpu/docs/).
