# TFM Toolkit

![Status: experimental](https://img.shields.io/badge/status-experimental-orange)

> [!WARNING]
> **Experimental repository.** APIs, tools, and results are subject to change without notice.

TFM Toolkit helps researchers and AI agents choose which labeled rows a
tabular foundation model sees, then explore what drives its predictions.

## How it works

```mermaid
flowchart LR
    A[Tabular data] --> B[Context Engineering]
    B --> C[TFM Prediction]
    C --> D[Feature Effects]
    C --> E[Context Effects]
    C --> F[Counterfactuals]
```

The three analyses start from the same prediction run and the context it used.

| Step | Question it answers |
| --- | --- |
| [Context Engineering](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md) | Which labeled rows should the model use for this query? |
| [Feature Effects](docs/prediction-analysis.md#explore-one-prediction) | Which input values contributed, and how would the prediction change if I varied one? |
| [Context Effects](docs/prediction-analysis.md#explore-one-prediction) | How would the prediction change if I removed one of the selected context rows? |
| [Counterfactuals](docs/prediction-analysis.md#explore-one-prediction) | Which allowed input edits would bring the model prediction to my target? |

## Quickstart

Run the examples from the repository root.

Compare full and nearest context, then run all three analyses on a single
prediction in the [prediction analysis example](examples/interpretability/prediction_analysis.py).

```sh
python -m pip install -e .
python examples/context_engineering/nearest_context.py
python examples/interpretability/prediction_analysis.py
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
from tfm_toolkit.interpretability import context_effects, feature_effects

# Choose the three nearest labeled rows for each query.
policy = NearestContext(n_neighbors=3)

# Predict and retain the selected context for explanation.
predictor = Predictor(backend=Causilo("regression", device="cpu"), context_policy=policy)
predictor.fit(X_context, y_context)
run = predictor.predict_with_context(X_query, retain_for_explanation=True)
print(run.predictions)

# Explore the first query's input values and selected context rows.
print(feature_effects(run, query_position=0).attribution.contributions)
print(context_effects(run, query_position=0).removals)
```

Use `predictor.predict(X_query)` for predictions alone. Omit `context_policy`
to use all labeled rows. To explore a different context, change the policy
and rerun the example.

To search for input edits, pass the allowed feature values and your target
to `counterfactuals`. See the [prediction analysis guide](docs/prediction-analysis.md)
for the full workflow and [Feature Shapley](docs/feature-shapley.md) for the
underlying attribution method.

[Compare queries at fixed context](docs/prediction-analysis.md#compare-queries-at-fixed-context)
with `partial_dependence` for individual curves and their average or `what_if`
for named input edits. Both preserve query groups by default. Use
`analyze(run, query_position=0).what_if(edits)` to explore scenarios for one prediction. For a classifier, `partial_dependence_by_class` and
`what_if_by_class` share each probability prediction across all classes.
The [response example](examples/interpretability/responses.py) runs offline.

Explore one question at a time with [`analyze(run)`](docs/prediction-analysis.md#explore-one-question-at-a-time)
and combine completed results in an [interactive dashboard](examples/interpretability/interactive_prediction_analysis.py).

## Tools

[Per-Query Context Selection](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
is the reference tool. Its README ties together the modeling decision, public
Python API, tool-call contract, acceptance cases and offline benchmark.

## Contributing

See [Contributing](CONTRIBUTING.md), [Architecture](docs/architecture.md) and
[Tool design](docs/tool-design.md).
