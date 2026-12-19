"""Save a Causilo classification analysis as a PNG."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from churn_analysis import FEATURE, LABELS, TARGET, analyze
from matplotlib.ticker import FuncFormatter, PercentFormatter

BLUE = "#276478"
GREEN = "#417854"
ORANGE = "#b45e29"
INK = "#24323b"
MUTED = "#52626c"


def style_axis(axis):
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#d6dfe5")
    axis.tick_params(axis="both", length=0, colors=MUTED)
    axis.set_axisbelow(True)


def plot_analysis(query, effects, removals, edits, output):
    attribution = effects.attribution
    current = query[FEATURE].iat[0]
    figure = plt.figure(figsize=(12, 7.2), facecolor="white")
    grid = figure.add_gridspec(2, 2, height_ratios=[1.5, 0.9], width_ratios=[0.9, 1.3])
    contributions = figure.add_subplot(grid[0, 0])
    response = figure.add_subplot(grid[0, 1])
    context = figure.add_subplot(grid[1, :])
    figure.subplots_adjust(left=0.16, right=0.96, top=0.76, bottom=0.14, wspace=0.37, hspace=0.75)
    for axis in (contributions, response, context):
        style_axis(axis)
    figure.text(
        0.055,
        0.94,
        f"Predicted churn  {attribution.prediction:.2%}",
        fontsize=26,
        weight="bold",
        color=INK,
    )
    figure.text(
        0.055,
        0.885,
        f"{current} weekly sessions  ·  4 support tickets  ·  18 months as a customer",
        fontsize=11,
        color=MUTED,
    )

    values = attribution.contributions
    values = values.loc[values.abs().sort_values().index]
    bars = contributions.barh(
        [LABELS.get(feature, str(feature)) for feature in values.index],
        values * 100,
        color=[BLUE if value >= 0 else ORANGE for value in values],
        height=0.5,
    )
    contributions.axvline(0, color="#a9b7c0", linewidth=1)
    contributions.bar_label(bars, labels=[f"{value * 100:+.2f} pp" for value in values], padding=5)
    contributions.margins(x=0.29, y=0.16)
    contributions.set_title("Feature Effects", loc="left", weight="bold", color=INK)
    contributions.set_xlabel("Contribution to churn probability (pp)", color=MUTED)
    contributions.text(
        0,
        0.02,
        f"Reference average  {attribution.baseline:.2%}",
        transform=contributions.transAxes,
        color=MUTED,
        fontsize=9,
    )

    curve = effects.response_curves[FEATURE]
    response.plot(curve.value, curve.prediction, color=BLUE, linewidth=1.8, marker="o", markersize=3)
    response.axhline(TARGET, linestyle="--", color=MUTED, linewidth=1)
    response.text(0.1, TARGET + 0.025, f"Target ≤ {TARGET:.0%}", color=MUTED, fontsize=9)
    response.scatter(current, attribution.prediction, s=57, color=BLUE, zorder=4)
    response.annotate(
        f"Current · {current}",
        (current, attribution.prediction),
        xytext=(0, -17),
        textcoords="offset points",
        ha="center",
        color=BLUE,
        fontsize=9,
    )
    if edits.candidates:
        candidate = edits.candidates[0]
        value = candidate.changes.get(FEATURE, current)
        response.scatter(value, candidate.prediction, s=75, color=GREEN, zorder=4)
        response.annotate(
            f"{value} sessions · {candidate.prediction:.2%}",
            (value, candidate.prediction),
            xytext=(8, 12),
            textcoords="offset points",
            ha="left",
            color=GREEN,
            fontsize=9,
        )
    response.set_title("What if weekly sessions changed?", loc="left", weight="bold", color=INK)
    response.set(
        xlabel="Weekly sessions", ylabel="Predicted churn", xlim=(-0.4, 14.5), ylim=(-0.04, 1.08)
    )
    response.yaxis.set_major_formatter(PercentFormatter(1))
    response.set_xticks(range(0, 15, 2))
    response.grid(axis="y", color="#edf1f3")

    rows = removals.removals.dropna(subset=["change"])
    rows = rows.loc[rows.change.abs().nlargest(5).index].sort_values("change")
    changes = rows.change * 100
    context.barh(
        [f"Row {position}" for position in rows.context_position],
        changes,
        color=[BLUE if change >= 0 else ORANGE for change in changes],
        height=0.52,
    )
    context.axvline(0, color="#a9b7c0", linewidth=1)
    context.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:+.3f}"))
    context.grid(axis="x", color="#edf1f3")
    context.set_title(
        "Context Effects · Largest changes among 8 row removals", loc="left", weight="bold", color=INK
    )
    context.set_xlabel("Change in churn probability after removing one row (pp)", color=MUTED)
    figure.text(
        0.055,
        0.035,
        "Synthetic data · Causilo 1.5 · 96 context rows · Counterfactual checked among 5, 8, 11 and 14 sessions",
        fontsize=9,
        color=MUTED,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("prediction-analysis.png"))
    args = parser.parse_args()
    plot_analysis(*analyze(), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
