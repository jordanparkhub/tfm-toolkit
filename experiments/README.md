# Research experiments

Use one directory per question. Write down the hypothesis, baseline, split,
seed and cost budget before tuning. Include the command, observations and a
decision to continue, revise or stop. Keep temporary output under `runs/`.

For example, use a development split to compare two anomaly scores. Once the
method is chosen, freeze its settings and move the evaluation to
[`benchmarks/`](../docs/benchmarking.md). Move reusable algorithms into
`src/tfm_toolkit/` with tests and an example. Keep independent evaluation
data out of parameter selection.
