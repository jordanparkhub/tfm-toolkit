# Feature Shapley for regression

Explain each query using its original context. Masking a feature never changes
which neighbors the model sees.

```python
from tfm_toolkit.interpretability import FeatureShapley

run = predictor.predict_with_context(X_query, retain_for_explanation=True)
result = FeatureShapley(
    masker="background", background=X_reference,
    estimator="permutation", random_state=42,
).explain(run)
```

## Read the result

For each query, `base_values + values.sum(axis=1)` recovers the prediction
up to rounding. Columns follow fitted feature order. Rows follow query
position, even with duplicate index labels. Contributions depend on the
baseline and do not establish causality.

| Masker | Hidden features | Baseline |
| --- | --- | --- |
| `missing` | Set to missing | Prediction with every feature missing |
| `background` | Fill from one reference row at a time | Mean prediction over reference rows |

Use `missing` only if the backend accepts all-missing queries. For
`background`, supply a nonempty DataFrame with matching features and
compatible types. Mixing reference and query values can break correlations.

## Choose an estimator

| Estimator | Computation | `standard_errors` |
| --- | --- | --- |
| `exact` | All subsets, up to 10 features | `None` |
| `permutation` (default) | Average marginal changes over random orders (128 by default, minimum 2) | Monte Carlo error only |

For M distinct subsets and B reference rows, `n_evaluations` counts M rows
per query with missing masking or (M − 1) × B + 1 with background masking.
`batch_size` limits rows per call. Each retained run keeps one prepared
predictor per distinct context in memory.

Backends must declare `task="regression"` and score rows independently.
Prepared predictors must remain valid across calls. Replay must match the
recorded prediction within `rtol=1e-6, atol=1e-8`.

[Offline example](../examples/interpretability/feature_shapley.py) ·
[Tests](../tests/interpretability/test_feature_shapley.py)

## Sources & license

[SHAP framework](https://arxiv.org/abs/1705.07874) ·
[Missing masking method](https://github.com/nums-ai/causilo/pull/34) ·
[Causilo terms](licensing.md#shared-registry)
