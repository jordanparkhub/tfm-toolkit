# Per-Query Context Selection

Status: Implemented. Model-level evaluation pending.

## User workflow

- **When to use** — You have a labeled context table and unlabeled query rows,
  want a fixed row budget per query, and have finite numeric features where
  nearby rows are meaningful. Use full context when those distances are a
  poor guide or numeric values are missing.
- **Why use it** — Each query can draw different labeled examples from the
  same pool. A shared static sample can miss examples relevant to a query.
- **What to expect** — `Predictor(context_policy=NearestContext(n_neighbors=k), ...)`
  passes `k` labeled rows to the backend for each query and returns one
  prediction per query in input order. The offline evaluation shows lower
  error on a synthetic local signal and higher runtime. Quality and latency
  on a real TFM are pending.

The [example](../../../../../examples/context_engineering/nearest_context.py) compares full context with per-query selection.
Run it after installing the toolkit.

```sh
python examples/context_engineering/nearest_context.py
```

### Use your own data

Install the local Causilo backend with `python -m pip install -e '.[causilo]'`
from the repository root. Causilo downloads its checkpoint on first use.
See the [checkpoint terms](../../../../../docs/licensing.md#shared-registry).

Save labeled rows in `context.csv` and rows to predict in `queries.csv`.
Both files need the same feature columns. Include the target column, here
`outcome`, in the context file only. The output contains one prediction per
query, in the input order.

```python
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.context_engineering import NearestContext

X_context = pd.read_csv("context.csv")
y_context = X_context.pop("outcome")
X_query = pd.read_csv("queries.csv")
predictor = Predictor(
    backend=Causilo("regression", device="cpu"),
    context_policy=NearestContext(n_neighbors=3),
)
predictor.fit(X_context, y_context)
predictions = predictor.predict(X_query)
print(X_query.assign(prediction=predictions).to_string(index=False))
```

Set the task to `"classification"` to return class labels. Set `n_neighbors`
between 1 and the number of labeled rows. For Causilo classification, the
selected rows must contain at least two classes. Use a larger budget or omit
the context policy for full-context prediction when needed.

## TFM mechanism

A TFM conditions predictions on labeled rows supplied at inference time.
`fit` stores the labeled context and prepares
[training-standardized numeric distance scales](../../../context_engineering/nearest.py). Each
`predict` call chooses nearby rows separately for each query, keeps all
original feature columns, and batches queries with the same selected
context. The backend prepares one predictor per distinct context in that
call.

## Sources & license

The selector, synthetic tables, and offline label-mean backend are
implemented in this repository. The optional local adapter calls the installed
Causilo package. See `causilo-code` and `causilo-1.5-weights` in the
[shared registry](../../../../../docs/licensing.md#shared-registry). The recorded results use
generated data and the offline backend. Checkpoint-backed publication is
pending review of the intended use by the tool maintainer.

## Evaluation

Run the [reference benchmark](../../../../../benchmarks/context_engineering/per_query_context_selection/benchmark.py) after installation.

```sh
python benchmarks/context_engineering/per_query_context_selection/benchmark.py
```

The benchmark compares three policies on the same 32 held-out queries with
seed 42. It reports mean absolute error (MAE), rows per context, and median
batch runtime including fit, selection, and prediction. The offline gate requires at least 50%
lower MAE than the stronger full or static baseline on a synthetic local
signal and zero error within numerical tolerance on a constant-target control.

| Policy | Context rows per query | Local signal MAE | Constant target MAE |
| --- | ---: | ---: | ---: |
| Full context | 128 | 1.0907 | 0 |
| Static sample | 8 | 1.0721 | 0 |
| Per-query selection | 8 | 0.0665 | 0 |

The offline run passed with Python 3.12, NumPy 2.5.5, pandas 3.1.2, and five
repeats per policy. The test verifies that selection can exploit locality on a
task designed to have it. The per-query route took longer on this workload.

With the optional Causilo extra, append `--backend causilo --repeats 1` to run
the same synthetic cases on CPU. A model adoption benchmark still needs
representative held-out datasets, a strong matched-size retrieval baseline,
and a predeclared quality and latency target. Model-backed results are pending.

## Tool calling contract

The existing Python path lets a caller configure a predictor, but the caller
has to supply eligible history and infer which rows were used. The tool-call
path exposes the choice between shared history and query-specific history.
It also reports the history scope and selected row positions.

The host binds a backend, query table and `EligibleHistory` snapshot to
`ContextPredictionTools`, imported from this tool's `agent` module. The host
verifies the history eligibility (including dates or group policy) for every
query in the task. With query-specific eligibility, bind separate tasks.
Pass `history=None` when that verification is missing. Agents receive the
definitions from `tool_definitions()` and call `tools.call(name, arguments)`.
They can inspect current state with `describe_prediction_context`.

A full call takes `{"policy":"full"}`. A nearest call also takes a positive
`max_context_rows` and distinct finite numeric `similarity_columns` available
in both tables. A budget above the eligible row count uses all eligible rows.
Row positions refer to the host-bound snapshot in its original order. The
result contains the applied history scope, requested budget, similarity columns
actually used, backend and per-query values and row counts. When every eligible
row is used, `uses_all_eligible_history` reports that scope once. Otherwise the
result lists the selected row positions per query. For example, a
nearest call selecting positions `[0, 1, 2]` reports three rows used, which
supports a statement about which evidence the model received. Prediction
quality requires a separate comparison.

A missing snapshot returns
`{"status":"error","code":"missing_eligible_history","message":"Provide labeled history verified for the bound queries before predicting."}`

### Agent acceptance cases

| Task | Information visible | Expected behavior | Evidence |
| --- | --- | --- | --- |
| Use nearby history per query | Eligible rows and numeric distance columns | Inspect if needed, use nearest and report applied rows by query position | Offline replay and contract tests |
| Use shared history | Eligible rows | Use full and report the shared scope | Offline replay and contract tests |
| Predict as of a historical cutoff | Eligibility unverified | Inspect and obtain verified history before prediction | Missing-history contract test |
| Explain how a row budget was applied | Budget above eligible row count | Report the actual row count and that no distance columns were used | Contract test |

```sh
python examples/context_engineering/agent_example.py
python -m unittest discover -s tests
```

The walkthrough replays prescribed calls using the offline mean backend.
The [paired LLM pilot](../../../../../benchmarks/context_engineering/per_query_context_selection/README.md)
records actual calls, responses and final answers for both interfaces.
