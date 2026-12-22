"""Run in an isolated, single-threaded process with an H100 and Causilo 1.5.

The regular path and the opt-in GPU session use the exact same fit.
The example does not send data anywhere. Cache the pinned model beforehand.
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
from replay import ReplayCausilo

from tfm_toolkit import Predictor
from tfm_toolkit.interpretability import partial_dependence_by_class, what_if_by_class


def explain(run, query):
    one = partial_dependence_by_class(run, {"age": [25.0, 35.0, 45.0, 55.0, 65.0]})
    two = partial_dependence_by_class(run, {"age": [25.0, 45.0, 65.0], "hours": [20.0, 35.0, 50.0]})
    scenarios = {"shorter": {"hours": 25.0}, "longer": {"hours": 45.0}}
    edits = what_if_by_class(query, scenarios, validate_edit=lambda table: table.hours.between(0, 80))
    return one, two, edits


def verify(reference, result):
    for expected, actual in zip(reference, result, strict=True):
        assert list(expected) == list(actual)
        for label, item in expected.items():
            observed = actual[label]
            assert item.context_positions == observed.context_positions
            if hasattr(item, "individual"):
                pd.testing.assert_frame_equal(item.individual, observed.individual, check_exact=True)
                pd.testing.assert_series_equal(item.average, observed.average, check_exact=True)
            else:
                pd.testing.assert_series_equal(item.original, observed.original, check_exact=True)
                pd.testing.assert_frame_equal(item.predictions, observed.predictions, check_exact=True)
                pd.testing.assert_frame_equal(item.changes, observed.changes, check_exact=True)


def main():
    ReplayCausilo.enable_deterministic_cuda()
    backend = ReplayCausilo(
        "classification",
        model_version="1.5",
        device="cuda:0",
        random_state=20261211,
        use_kv_cache=True,
    )
    rng = np.random.default_rng(20261211)
    df = pd.DataFrame(
        {
            "age": rng.uniform(20, 70, 160),
            "hours": rng.uniform(10, 60, 160),
            "district": rng.choice(["A", "B", "C"], 160),
        }
    )
    df.loc[::11, "district"] = None
    y = ((df.age + df.hours) > 80).astype(int)
    predictor = Predictor(backend=backend).fit(df.iloc[:128], y.iloc[:128])
    background = predictor.predict_with_context(df.iloc[:32], retain_for_explanation=True)
    queries = predictor.predict_with_context(df.iloc[128:], retain_for_explanation=True)
    reference = explain(background, queries)
    with backend.accelerate(predictor) as session:
        result = explain(background, queries)
        stats = session.status()
    verify(reference, result)
    print("Exact agreement for PDP, ICE and What-if.")
    print(stats)
    if not stats["ready"] or stats["fallbacks"]:
        print("At least one call used ordinary inference. Do not infer GPU acceleration.")


if __name__ == "__main__":
    main()
