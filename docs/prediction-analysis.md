# Explore one prediction

| Question | Entry point | Acceptance case |
| --- | --- | --- |
| Which inputs contributed and how does the prediction respond to their values? | `feature_effects` | Contributions reconstruct the prediction and the response at the original input matches it. |
| What happens if a selected example is removed? | `context_effects` | Removal preserves the order of remaining examples and reports unevaluable subsets. |
| How do selected examples contribute above a reference context? | `context_contributions` | With reference rows fixed, contributions sum to the difference from the reference prediction. |
| Which allowed edits reach a prediction target? | `counterfactuals` | Candidates respect allowed values and return the smallest successful edits within the evaluated grid. |

Create the run with `predictor.predict_with_context(queries, retain_for_explanation=True)`.
Pass `query_position` when the run contains multiple queries. Classification
uses the predicted class by default. Pass `class_label` to inspect another
class probability.

```python
from tfm_toolkit.interpretability import context_effects, counterfactuals, feature_effects

features = feature_effects(run, features={"weekly_sessions": [2, 5, 8, 11, 14]})
print(features.attribution.contributions)
print(features.response_curves["weekly_sessions"])

context = context_effects(run)
print(context.removals)

edits = counterfactuals(
    run, class_label="churn", target=0.4, direction="at_most",
    allowed_values={"weekly_sessions": [5, 8, 11, 14]},
)
print(edits.candidates)
```

- **Feature effects** uses per-query Shapley attribution with up to 16
  deterministically sampled selected context rows as background by default.
  Pass a `FeatureShapley` instance as `explainer` to set the masker or
  estimator. With no explicit feature grid, the response curve covers the
  highest-ranked numeric feature with available context values. Pass a list
  of feature names to infer grids for specific features. Call
  `feature_contributions` or `feature_response` for either step on its own.
- **Context effects** removes each selected row and scores the same query
  without selecting a replacement row. Use `row_positions` to limit the
  number of fits. The `error` column describes removals the backend could
  not score, including subsets with fewer than two classes. Changes are
  measured from the original prediction to the reduced-context prediction.
- **Context contributions** uses Shapley to attribute the prediction above
  a fixed reference subset. Pass its original row positions as
  `reference_positions`. Choose a reference that the backend can score,
  including at least two class labels for classification. Exact mode covers
  up to ten other rows. For larger contexts, pass `n_permutations` to sample.
- **Counterfactuals** holds the selected context fixed and evaluates the
  supplied finite grid, trying fewer edited features first. Candidates are
  ranked by edit count and then by distance. Numeric distances are scaled
  by the range of the allowed values and the current value. Other changes
  cost one. An empty change set means the original prediction already meets
  the target. `search_complete=False` means the budget ended before the
  entire grid was checked. A result describes a model prediction at the
  edited input.

[Runnable example](../examples/interpretability/prediction_analysis.py)
