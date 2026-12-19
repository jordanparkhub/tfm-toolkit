"""Render the Toolkit churn analysis as a browser page or chat fragment."""

import argparse
from pathlib import Path

from churn_analysis import FEATURE, LABELS, TARGET, churn_run

from tfm_toolkit.interpretability import FeatureShapley, analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("interactive-prediction-analysis.html"))
    parser.add_argument("--fragment", action="store_true", help="Omit the standalone HTML wrapper.")
    args = parser.parse_args()
    history, _, run = churn_run()
    analysis = analyze(
        run,
        class_label="churn",
        feature_labels=LABELS,
        explainer=FeatureShapley(masker="background", background=history.iloc[:16], estimator="exact"),
    )
    analysis.feature_effects()
    analysis.feature_response(FEATURE, range(15))
    analysis.feature_response("support_tickets", range(6))
    analysis.feature_response("months_as_customer", range(1, 37))
    analysis.context_effects()
    analysis.counterfactuals(target=TARGET, allowed_values={FEATURE: [5, 8, 11, 14]})
    dashboard = analysis.dashboard()
    print(dashboard.save_html(args.output, fragment=args.fragment))


if __name__ == "__main__":
    main()
