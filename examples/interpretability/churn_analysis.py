"""Shared synthetic churn analysis for both rendering examples."""

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Causilo
from tfm_toolkit.interpretability import (
    FeatureShapley,
    context_effects,
    counterfactuals,
    feature_effects,
)

TARGET = 0.40
FEATURE = "weekly_sessions"
LABELS = {
    "weekly_sessions": "Weekly sessions",
    "support_tickets": "Support tickets",
    "months_as_customer": "Months as customer",
}


def churn_run():
    rng = np.random.default_rng(42)
    history = pd.DataFrame(
        {
            FEATURE: rng.integers(0, 15, 96),
            "support_tickets": rng.integers(0, 6, 96),
            "months_as_customer": rng.integers(1, 37, 96),
        }
    )
    risk = 2 * history.support_tickets - history[FEATURE] - 0.15 * history.months_as_customer
    labels = pd.Series(np.where(risk > -5, "churn", "stay"))
    query = pd.DataFrame([[2, 4, 18]], columns=history.columns)
    predictor = Predictor(
        backend=Causilo(
            "classification",
            device="cpu",
            model_version="1.5",
            random_state=42,
        )
    ).fit(history, labels)
    run = predictor.predict_with_context(query, retain_for_explanation=True)
    return history, query, run


def analyze():
    history, query, run = churn_run()
    grids = {FEATURE: range(15)}
    effects = feature_effects(
        run,
        class_label="churn",
        features=grids,
        explainer=FeatureShapley(masker="background", background=history.iloc[:16], estimator="exact"),
    )
    removals = context_effects(run, class_label="churn", row_positions=list(range(8)))
    edits = counterfactuals(
        run,
        class_label="churn",
        target=TARGET,
        direction="at_most",
        allowed_values={FEATURE: [5, 8, 11, 14]},
    )
    return query, effects, removals, edits
