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

## Compare queries at fixed context

Use `partial_dependence` to evaluate a common grid across a retained run.
Use `what_if` for specific combinations of edits. Both score every original
query with its own prepared predictor, even when an edited feature helped
select the context. To see how the selection itself would change, run
`predict_with_context` on the edited queries separately.

```python
from tfm_toolkit.interpretability import partial_dependence, what_if

curve = partial_dependence(run, {"temperature": [1, 5, 9]})
print(curve.individual)  # One individual conditional expectation (ICE) curve per query
print(curve.average)     # Partial dependence (PDP), averaged over query positions

surface = partial_dependence(run, {"temperature": [1, 5, 9], "pressure": [2, 3]})
print(surface.average.unstack("pressure"))

scenarios = what_if(
    run, {"temperature only": {"temperature": 5}, "both": {"temperature": 5, "pressure": 2}}
)
print(scenarios.predictions)
print(scenarios.changes)  # Each prediction minus that query's recorded score
```

In the [offline example](../examples/interpretability/responses.py), setting
temperature to 5 gives scores of 12 and 27, so the PDP at 5 is 19.5.
Setting pressure to 2 as well gives 12 and 22. The edited inputs now match,
but the two queries retain different labeled rows. Inspect `context_positions`
on either result. These comparisons describe model responses. Edited
combinations can be unrealistic and do not establish causal effects.

- Create the run with `retain_for_explanation=True`. For classification,
  pass the same explicit `class_label` to both calls to compare probabilities
  for one class. Use a deterministic backend that scores rows independently.
- Rows preserve query order and duplicate index labels. Grid columns follow
  the supplied order, with the second feature varying fastest. Use distinct,
  non-missing values on each axis. Each named scenario starts from the
  original query and replaces only its listed features. For a categorical
  column, use an existing category. Nullable columns can retain missing
  cells in scenarios that leave them unchanged. Edits keep the column dtype
  when it represents the replacement exactly. Edits that need a wider type
  run separately so they cannot change another scenario's arithmetic.
  A backend may need to accept a wider numeric type or an object column.
- Both functions reuse the recorded score for unchanged inputs. A nonfinite
  regression baseline fails before any new prediction. The default limit
  of `max_evaluations=10_000` counts all queries times grid points or
  scenarios, including unchanged inputs. Reduce the grid or raise the
  limit if necessary.
- By default, each query runs separately. For a backend that gives the
  same score regardless of neighboring rows and batch size, try
  `what_if(run, edits, batch_queries=True)` or pass the same option to
  `partial_dependence`. This scores one grid point or scenario at a time
  across queries sharing a prepared predictor and context positions.
  Batches contain at most 256 rows. A mixed batch keeps unchanged rows
  to preserve its shape and uses their original scores in the result.
  A fully unchanged batch needs no call.
- This option can reduce calls when many queries share a context and
  there are few edits. With many grid points and few queries it can
  increase calls. Compare both modes against direct predictions on
  your backend, especially on GPU.

### Automatic replay

Use `batch_queries="auto"` when prediction depends on the size of the
batch. The unit of work is one edit for the original group of queries
sharing a predictor and the same ordered context. A group can exceed 256
rows. Ensure the backend can score it as it did in the retained run.

| Request within a group | What auto does |
| --- | --- |
| At most as many settings as queries | Stream one edited group at a time. |
| More settings than queries | Identify matching typed replacements once per compatible set, then copy each result to all its named outputs. |
| No change anywhere in a group | Keep its recorded scores without inference. |

For example, 32 queries and two changes take two predictions in a shared
context. For one query and 32 scenarios repeating four different edits,
auto needs at most four predictions. With 32 distinct changes it still
needs 32 predictions. Combining them into one table could change scores.
Check parity against direct predictions on the same fitted model. The
backend must be deterministic and each row must be independent of other
rows' values. No predictions are cached between requests.

For every class probability, request all classes in one automatic sweep.
Both functions return a dictionary in retained class order. They have the
same input validation and evaluation limit as their single-class versions.

```python
from tfm_toolkit.interpretability import partial_dependence_by_class, what_if_by_class

# classification_run is a retained classifier run with a temperature feature.
edits = {"cool": {"temperature": 1}, "warm": {"temperature": 9}}
responses = what_if_by_class(classification_run, edits)
curves = partial_dependence_by_class(classification_run, {"temperature": [1, 5, 9]})
for label, result in responses.items():
    print(label, result.changes, curves[label].average)
```

For a regression run use `what_if(run, edits, batch_queries="auto")`.
For a single class supply `class_label` with that same option.

### Reproducibility on a Causilo GPU worker

Check the same edited input twice with the fitted model. If even direct
predictions vary, start a dedicated Python worker and configure CUDA
before fitting, retaining predictions or creating any CUDA tensors.

```python
from tfm_toolkit.backends import Causilo

Causilo.enable_deterministic_cuda()
backend = Causilo("regression", device="cuda:0", model_version="1.5", use_kv_cache=True)
# Use this backend for the retained prediction and its subsequent automatic sweeps.
```

This explicit opt-in sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` and requests
deterministic PyTorch algorithms for the entire worker. Other operations
in the worker can slow down or raise. The automatic replay option itself
leaves process settings alone. Use the same settings and query shape for
direct checks. Recheck when changing hardware, software or fitted context.

### Check What-if edits before prediction

For a retained regression run with `price` and `paid`, limit prices to
0–10 and require that each payment fits the proposed price.

```python
from tfm_toolkit.interpretability import what_if


def allowed(rows):
    return rows["price"].between(0, 10) & rows["paid"].le(rows["price"])


offers = {"discount": {"price": 6, "paid": 5}}
result = what_if(run, offers, batch_queries="auto", validate_edit=allowed)
```

`what_if` and `what_if_by_class` pass a copy of each fully edited table
to the check once per scenario. Return a boolean Series in original row
order with the same index, including repeated labels. A false or missing
decision or a malformed result rejects the whole request before any new
prediction. Omitting `validate_edit` leaves domain limits unspecified.
