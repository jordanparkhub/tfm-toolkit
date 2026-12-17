# TFM Toolkit

![Status: experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental repository.** APIs, tools, and results are subject to change without notice.

TFM Toolkit helps researchers and AI agents choose which labeled rows a
tabular foundation model sees and explain how features contribute to its predictions.

## How it works

```mermaid
flowchart LR
    A[Tabular data] --> B[Context Engineering]
    B --> C[TFM Prediction]
    C --> D[Interpretability]
    D -. Refine context .-> B
```

| Question | Method | Example |
| --- | --- | --- |
| Which labeled rows should each query use? | [Nearest Context](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md) | [Select rows](examples/context_engineering/nearest_context.py) |
| Which features contributed to a regression prediction or class probability? | [Feature Shapley](docs/feature-shapley.md) | [Explain a prediction](examples/interpretability/feature_shapley.py) |

## Quickstart

Run the examples from the repository root.

Compare full context with the three nearest labeled rows for each query in the
[runnable example](examples/context_engineering/nearest_context.py).

```sh
python -m pip install -e .
python examples/context_engineering/nearest_context.py
python examples/interpretability/feature_shapley.py
```

Both examples use synthetic data and run offline.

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
from tfm_toolkit.interpretability import FeatureShapley

# Choose the three nearest labeled rows for each query.
policy = NearestContext(n_neighbors=3)

# Predict and retain the selected context for explanation.
predictor = Predictor(backend=Causilo("regression", device="cpu"), context_policy=policy)
predictor.fit(X_context, y_context)
run = predictor.predict_with_context(X_query, retain_for_explanation=True)
print(run.predictions)

# Explain each prediction with its original context fixed.
result = FeatureShapley(masker="missing", random_state=42).explain(run)
print(result.values)
```

Use `predictor.predict(X_query)` for predictions alone. Omit `context_policy`
to use all labeled rows. To explore a different context, change the policy
and rerun the example.

[Explore a prediction](docs/prediction-analysis.md) to see feature contributions,
change input values, remove selected context rows, or search for input edits
that reach a target prediction.

## Tools

[Per-Query Context Selection](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
is the reference tool. Its README ties together the modeling decision, public
Python API, tool-call contract, acceptance cases and offline benchmark.

## Contributing

See [Contributing](CONTRIBUTING.md), [Architecture](docs/architecture.md) and
[Tool design](docs/tool-design.md).
