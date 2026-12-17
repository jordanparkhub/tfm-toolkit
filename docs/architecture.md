# Toolkit architecture

## From context to prediction

1. A Python caller chooses a backend and optionally a context policy.
   [NearestContext](../src/tfm_toolkit/context_engineering/nearest.py) prepares
   distance scales from eligible context and selects row positions per query.
2. [Predictor](../src/tfm_toolkit/core/predictor.py) validates the tables and
   groups queries with identical selections. A backend prepares one batch
   predictor for each group. With full context it prepares once during fit.
3. `predict_with_context` returns a `PredictionRun`. Its predictions and context
   selections follow query position, even with duplicate index labels.
   Context positions refer to the fitted table in its original row order.
   By default the run stores predictions and positions only. With
   `retain_for_explanation=True` it also holds a copy of the queries and
   references to their prepared predictors and fitted context. This lets
   [Feature Shapley](feature-shapley.md) reuse the original context.

## Where code belongs

| Package | Responsibility |
| --- | --- |
| `core` | Predictor, result types and protocols shared by policies and adapters |
| `backends` | Provider calls and the offline demo backend |
| `context_engineering` | Python policies that determine which data the model sees |
| `interpretability` | Feature effects, context effects and counterfactuals for regression and class probabilities |
| `tools` | Agent decisions, schemas, validation and result descriptions |

The Python API works independently of agent tools. The
[context selection tool](../src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
uses a `ToolkitSession` to hold the host's backend and copies of the bound
queries and verified history. The host determines eligibility. The tool
reports selection positions relative to that history.

## Running and extending the examples

Run scripts in `examples/<group>/` and `benchmarks/<group>/<tool>/` from the
repository root. Keep contract tests, observed agent traces and model
measurements separate. See [contributing](../CONTRIBUTING.md).

Use `from tfm_toolkit.context_engineering import NearestContext` for new code.
The old `tfm_toolkit.prediction` and
`tfm_toolkit.tools.context.per_query_context_selection` paths forward to the
same implementations. The package mappings in `pyproject.toml` keep the old
example and benchmark commands available in installed wheels.
