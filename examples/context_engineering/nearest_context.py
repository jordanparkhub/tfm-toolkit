"""Compare full and per-query context on a built-in regression table."""

import argparse

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.backends.demo import ContextMean
from tfm_toolkit.context_engineering import NearestContext


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For your own CSV files, see Use your own data in the tool README.",
    )
    parser.add_argument("--backend", choices=("demo", "causilo"), default="demo")
    args = parser.parse_args()
    X_context = pd.DataFrame({"x": [0, 1, 2, 10, 11, 12]})
    y_context = pd.Series([0, 1, 2, 100, 101, 102], name="y")
    X_query = pd.DataFrame({"x": [1, 11]})
    backend = ContextMean() if args.backend == "demo" else Causilo("regression", device="cpu")

    full_predictor = Predictor(backend=backend).fit(X_context, y_context)
    local_predictor = Predictor(backend=backend, context_policy=NearestContext(n_neighbors=3))
    local_predictor.fit(X_context, y_context)
    full = full_predictor.predict(X_query)
    local = local_predictor.predict(X_query)
    print(f"Backend — {args.backend} (built-in sample data)")
    print(X_query.assign(full_context=full, per_query_context=local).to_string(index=False))


if __name__ == "__main__":
    main()
