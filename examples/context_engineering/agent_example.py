"""Replay tool calls against a bound task with offline synthetic data."""

import json

import pandas as pd

from tfm_toolkit.backends.demo import ContextMean
from tfm_toolkit.tools.context_engineering.per_query_context_selection import (
    ContextPredictionTools,
    EligibleHistory,
)


def main() -> None:
    tools = ContextPredictionTools(
        backend=ContextMean(),
        queries=pd.DataFrame({"x": [1, 11]}),
        history=EligibleHistory(
            "built-in synthetic history",
            pd.DataFrame({"x": [0, 1, 2, 10, 11, 12]}),
            pd.Series([0, 1, 2, 100, 101, 102]),
        ),
    )
    for name, arguments in [
        ("describe_prediction_context", {}),
        ("predict_with_context", {"policy": "full"}),
        (
            "predict_with_context",
            {
                "policy": "nearest",
                "similarity_columns": ["x"],
                "max_context_rows": 3,
            },
        ),
    ]:
        print(json.dumps({"tool": name, "arguments": arguments, "result": tools.call(name, arguments)}))


if __name__ == "__main__":
    main()
