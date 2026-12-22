"""Explore feature, context and counterfactual effects on a prediction."""

from .analysis import PredictionAnalysis, analyze, prediction_dashboard
from .context_effects import ContextContributions, ContextEffects, context_contributions, context_effects
from .counterfactuals import Counterfactual, Counterfactuals, counterfactuals
from .dashboard import PredictionDashboard
from .feature_effects import (
    FeatureContributions,
    FeatureEffects,
    feature_contributions,
    feature_effects,
    feature_response,
)
from .responses import (
    PartialDependence,
    WhatIf,
    partial_dependence,
    partial_dependence_by_class,
    what_if,
    what_if_by_class,
)
from .shapley import ClassificationShapleyResult, FeatureShapley, ShapleyResult

__all__ = [
    "PartialDependence",
    "PredictionAnalysis",
    "analyze",
    "ClassificationShapleyResult",
    "ContextContributions",
    "ContextEffects",
    "Counterfactual",
    "Counterfactuals",
    "FeatureContributions",
    "FeatureEffects",
    "FeatureShapley",
    "ShapleyResult",
    "WhatIf",
    "context_contributions",
    "context_effects",
    "counterfactuals",
    "feature_contributions",
    "feature_effects",
    "feature_response",
    "partial_dependence",
    "partial_dependence_by_class",
    "what_if",
    "what_if_by_class",
    "PredictionDashboard",
    "prediction_dashboard",
]
