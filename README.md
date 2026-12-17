# TFM Toolkit

![Status: experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental repository.** APIs, tools, and results are subject to change without notice.

TFM Toolkit helps LLMs decide how to use tabular foundation models, execute
those decisions and explain what the results support. Its tools expose choices
such as which labeled rows a model should see for each prediction. See the
[tool design criteria](docs/tool-design.md) for what belongs in the toolkit.

See the [architecture guide](docs/architecture.md) for the Python API and agent tools.

## Quickstart

Run the examples from the repository root.

Compare full context with the three nearest labeled rows for each query in the
[runnable example](examples/context_engineering/nearest_context.py).

```sh
python -m pip install -e .
python examples/context_engineering/nearest_context.py
```

The default example uses synthetic data and an offline mean predictor to show
how context selection changes the inputs.

### Tool calling

Run the offline walkthrough to inspect eligible history, choose a context
policy and see which rows were applied.

```sh
python examples/context_engineering/agent_example.py
```

### Local Causilo inference

Install the optional extra and choose Causilo explicitly:

```sh
python -m pip install -e '.[causilo]'
python examples/context_engineering/nearest_context.py --backend causilo
```

Causilo downloads its checkpoint on first use. See the
[shared registry](docs/licensing.md#shared-registry) for checkpoint terms.

### Python API

To predict on your own CSV files, use the
[copyable Python example](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md#use-your-own-data).

With the optional Causilo extra installed, build a predictor for your labeled
context. `X_context` and `X_query` are pandas DataFrames with the same feature
columns. `y_context` is a Series aligned to `X_context`.

```python
from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.context_engineering import NearestContext

predictor = Predictor(
    backend=Causilo("regression", device="cpu"),
    context_policy=NearestContext(n_neighbors=3),
)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
```

`fit` prepares labeled inference context and any selection state. The TFM's
weights stay fixed. `predict` returns a Series in query order. Omit
`context_policy` to prepare and reuse one full-context predictor.

## Explain regression predictions

[Feature Shapley](docs/feature-shapley.md) explains how each feature
contributed to a prediction under the selected context.

```sh
python examples/interpretability/feature_shapley.py
```

## Tools

[Per-Query Context Selection](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
is the reference tool. Its README ties together the modeling decision, public
Python API, tool-call contract, acceptance cases and offline benchmark.

## Contributing

To add or change a tool, start with [CONTRIBUTING.md](CONTRIBUTING.md).
