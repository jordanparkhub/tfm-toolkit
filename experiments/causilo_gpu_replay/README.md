# Reusing a Causilo forward for PDP, ICE and What-if

Can repeated explanations run faster without changing edited-row predictions?
This optional experiment keeps each prediction group intact. It captures the
neural forward for a fixed query shape, then copies new values on every call.
The normal estimator still encodes each table and combines the predictions.
The regular Toolkit backend and its defaults are unchanged.

## Run

Install the Toolkit with its Causilo extra in a dedicated environment. The
experiment used Python 3.12, Causilo 1.5.1 standard, PyTorch 2.14.1 and one
NVIDIA H100. Cache the authorized model locally before running the offline demo.

```sh
python experiments/causilo_gpu_replay/test_replay.py
python experiments/causilo_gpu_replay/example.py
```

The first command checks session guards without a model or GPU. The second
uses a synthetic table, seed 20261211, 128 context rows, 32 background rows
and 32 held-out rows. It compares ordinary automatic replay and one scoped
GPU session on the same fit. The budget is one pass per method, five grid
settings, nine two-feature settings and two named edits. Check all class
probabilities, individual curves, means and What-if changes for exact agreement.
The GPU demo matched the reference with 16 replays and zero fallbacks. It is
a correctness example. Timing claims require independent repeated measurements.

## Decision and limits

Keep this opt-in. A session can amortize setup over several sweeps. Small
one-off edits may cost more and graph storage increases GPU memory use.
Compare first-use latency including setup, warm p95 and peak incremental
memory separately. Use the same acceleration on both sides when isolating
the cost of the explanation algorithm.

Use a single worker, an immutable full-context fit, a single resident cache,
deterministic CUDA and a stable input shape. Configure determinism before
CUDA initialization. The first graph output is checked against the ordinary
forward. New shapes use ordinary prediction. Inspect the returned status
before claiming acceleration. Do not mutate model weights, fit state or
CUDA settings during capture. The experiment depends on internal interfaces
of the pinned SDK and must be revalidated before an SDK upgrade.
