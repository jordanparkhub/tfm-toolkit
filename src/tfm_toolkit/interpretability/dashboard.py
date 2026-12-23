"""Create an interactive view of one retained prediction."""

import json
from dataclasses import dataclass
from html import escape
from importlib.resources import files
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PredictionDashboard:
    """Precomputed results that can be displayed in a notebook or saved as HTML."""

    _data: dict
    result: object = None

    def to_html(self, *, fragment: bool = False) -> str:
        """Render the analysis as standalone HTML or embeddable markup."""
        template = files(__package__).joinpath("_prediction_dashboard.html").read_text(encoding="utf-8")
        hosts = {
            "contributions": self._data["baseline"] is not None,
            "curve": any(item["curve"] for item in self._data["features"]),
            "context-plot": bool(self._data["removals"]),
        }
        for host, visible in hosts.items():
            if not visible:
                tag = f'id="toolkit-view-{host}"'
                template = template.replace(tag + " data-visualize-await-ready", tag)
        prefix = "toolkit-analysis-" + uuid4().hex
        payload = json.dumps(self._data, allow_nan=False).replace("<", "\\u003c")
        markup = (
            template.replace("toolkit-view-analysis", prefix)
            .replace("toolkit-view-", prefix + "-")
            .replace("__ANALYSIS_DATA__", payload, 1)
        )
        if fragment:
            return markup
        return (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>TFM Toolkit · Prediction analysis</title>"
            "<style>:root{color-scheme:light dark;--foreground:CanvasText;--border:GrayText;"
            "--muted-foreground:GrayText;--viz-series-1:light-dark(#276478,#7ec9df);"
            "--viz-series-2:light-dark(#417854,#9ccc9c)}"
            "input,select,button{box-sizing:border-box;max-width:100%;font:inherit;color:inherit;"
            "background:Canvas;border:1px solid var(--border);border-radius:7px;padding:.32rem .55rem}"
            "button{background:ButtonFace;color:ButtonText} h2{font-size:1.25rem} h3{font-size:1rem}"
            ".text-small{font-size:.85rem} .tabular-nums{font-variant-numeric:tabular-nums}"
            "body{font:14px/1.5 system-ui;max-width:1024px;margin:1rem auto;padding:0 1rem}</style>"
            "</head><body>" + markup + "</body></html>"
        )

    def save_html(self, path: str | Path, *, fragment: bool = False) -> Path:
        """Write the interactive analysis to a file."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(self.to_html(fragment=fragment), encoding="utf-8")
        return output

    def _repr_html_(self) -> str:
        panels = sum(
            (
                self._data["baseline"] is not None,
                bool(self._data["removals"]),
                any(item["curve"] for item in self._data["features"]),
                bool(self._data["search"]),
                bool(self._data["scenarios"]),
            )
        )
        height = (90, 440, 550, 850, 850, 1150)[panels]
        return (
            '<iframe title="Interactive prediction analysis" sandbox="allow-scripts" '
            f'style="border:0;width:100%;height:{height}px" srcdoc="'
            + escape(self.to_html(), quote=True)
            + '"></iframe>'
        )


def _view(
    selected,
    labels,
    *,
    attribution=None,
    curves=None,
    removals=None,
    search=None,
    scenarios=None,
    result=None,
):
    curves = curves or {}
    query = selected.query
    ids = {name: str(i) for i, name in enumerate(query.columns)}
    search_data = None
    visible = set(curves)
    scenario_data = []
    if scenarios is not None:
        for j, (name, edits) in enumerate(scenarios.scenarios.items()):
            visible.update(edits)
            scenario_data.append(
                {
                    "name": name,
                    "prediction": float(scenarios.predictions.iat[0, j]),
                    "changes": [
                        {"feature": ids[k], "value": _display_value(v)} for k, v in edits.items()
                    ],
                }
            )
    if search is not None:
        target, direction, limit, edits, trace = search
        visible.update(name for c in trace for name in c.changes)

        def serialize(candidate):
            return {
                "changes": [
                    {"feature": ids[name], "value": _display_value(value)}
                    for name, value in candidate.changes.items()
                ],
                "prediction": candidate.prediction,
            }

        search_data = {
            "target": float(target),
            "direction": direction,
            "examined": int(edits.n_evaluations),
            "complete": edits.search_complete,
            "limit": int(limit),
            "candidates": [serialize(c) for c in edits.candidates],
            "evaluated": [serialize(c) for c in trace],
        }
    return PredictionDashboard(
        {
            "prediction": selected.prediction,
            "baseline": None if attribution is None else attribution.baseline,
            "classLabel": None if selected.class_label is None else str(selected.class_label),
            "probability": selected.inputs.probabilities is not None,
            "features": [
                {
                    "name": ids[name],
                    "label": labels.get(name, str(name)),
                    "current": _display_value(query[name].iloc[0]),
                    "contribution": None
                    if attribution is None
                    else float(attribution.contributions.at[name]),
                    "curve": [
                        {
                            "value": _display_value(row.value),
                            "prediction": row.prediction,
                            "change": row.change,
                        }
                        for row in curves[name].itertuples(index=False)
                    ]
                    if name in curves
                    else [],
                }
                for name in ids
                if attribution is not None or name in visible
            ],
            "removals": []
            if removals is None
            else [
                {
                    "row": int(row.context_position),
                    "prediction": None if row.error is not None else row.prediction,
                    "change": None if row.error is not None else row.change,
                    "error": row.error,
                }
                for row in removals.itertuples(index=False)
            ],
            "search": search_data,
            "scenarios": scenario_data,
        },
        result,
    )


def _display_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value if isinstance(value, (int, float, bool, str)) else str(value)
