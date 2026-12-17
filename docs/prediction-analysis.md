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

## Plot a classification example

Install the optional Causilo backend and Matplotlib, then save a PNG from
the repository root. Causilo downloads its checkpoint on first use.

```sh
python -m pip install -e '.[causilo]' matplotlib
python examples/interpretability/plot_prediction_analysis.py --output churn-analysis.png
```

The figure shows feature contributions, the response to changing weekly
sessions, the closest allowed change that reaches the target, and the
largest changes among eight context row removals.

## Explore the same analysis interactively

Generate a browser page with the Causilo backend installed. The page loads
Observable Plot and contains the calculated results. Changing the controls
in the browser uses those results.

```sh
python -m pip install -e '.[causilo]'
python examples/interpretability/interactive_prediction_analysis.py --output churn-analysis.html
```

Change a feature or its value to inspect the response curve, select a
context row to see its removal effect, or send a counterfactual candidate to
the response curve. Use `--fragment` to generate the embeddable markup.

## Explore one question at a time

Use `analyze` on a run created with `retain_for_explanation=True`. Selecting
a query and reading its prediction require no new inference. For multiple
queries, specify `query_position`. Classification defaults to the predicted
class. Supply `class_label` to explain a different probability.

```python
from tfm_toolkit.interpretability import analyze

a = analyze(run, query_position=0, class_label="churn")
print(a.prediction)
a.feature_effects()
a.feature_response("weekly_sessions", range(15))
a.context_effects()
a.counterfactuals(target=0.4, allowed_values={"weekly_sessions": [5, 8, 11, 14]})
a.dashboard()
```

Run any analysis independently as the last expression in a trusted notebook
cell for its interactive view. Read the underlying Python object with
`.result`. For example, `a.feature_effects().result.contributions` returns
the Shapley series. Standalone `feature_effects(run)` still combines
attribution and response curves.

| Question | Session behavior |
| --- | --- |
| What if one input changed? | `feature_response(name)` uses values from selected context. Pass explicit values if no grid is available. |
| Which context rows matter? | `context_effects()` removes the first eight selected rows individually. Pass `row_positions` to inspect other selected rows. |
| Can the prediction reach my target? | `counterfactuals` defaults to `at_most`. Set `direction="at_least"` for a lower bound. Only evaluated edits can appear. These are model predictions, not causal effects. |
| What have I already checked? | `dashboard()` combines the attribution, latest curve per feature, accumulated removals and latest search without inference. |

The session reuses attribution, row removals and matching fixed-context
inputs across response curves and searches. Use a deterministic model that
scores each query independently. Start a new session to clear cached results.
The search budget counts examined edits including cache hits.

Save a snapshot with `a.dashboard().save_html("analysis.html")`. The file
includes displayed input values and evaluated edits. Its controls filter
these results locally, including changes to the target when edits were
evaluated. To try new inputs, call Python again. The page needs network
access to load Observable Plot. Use `fragment=True` for a host that renders
interactive markup.
