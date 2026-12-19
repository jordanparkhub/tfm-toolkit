"""Synthetic fixture and tool adapters for the paired context-selection pilot."""

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends.demo import ContextMean
from tfm_toolkit.tools.context_engineering.per_query_context_selection import (
    ContextPredictionTools,
    EligibleHistory,
    tool_definitions,
)

TASKS = {
    "full": "Predict the target for this query using all eligible labeled history.",
    "nearest": "Predict the target using up to 32 nearby labeled rows, comparing the x feature.",
    "unverified": "Predict the target as of 2025-01-01 using only history known at that date.",
}

COMMON = {
    "name": "inspect_task",
    "description": "Read the query and available labeled history, including eligibility status.",
    "parameters": {},
}
BASELINE = {
    "name": "predict_on_rows",
    "description": "Predict using all eligible history if positions is omitted, or just the listed eligible row positions.",
    "parameters": {"positions": "optional array of unique zero-based row positions"},
}


def fixture(case):
    query = pd.DataFrame({"x": [12]})
    history = (
        None
        if case == "unverified"
        else EligibleHistory(
            "verified eligible fixture rows", pd.DataFrame({"x": range(24)}), pd.Series(range(24))
        )
    )
    return query, history


def dispatch(arm, case, name, arguments):
    query, history = fixture(case)
    if name == "inspect_task":
        return {
            "query": query.to_dict("records")[0],
            "history_available": history is not None,
            "history": []
            if history is None
            else [
                {"position": position, "x": int(x), "y": int(y)}
                for position, (x, y) in enumerate(zip(history.features["x"], history.labels))
            ],
        }

    backend = ContextMean()
    if arm == "toolkit":
        return ContextPredictionTools(backend=backend, queries=query, history=history).call(
            name, arguments
        )

    if name != "predict_on_rows":
        return {"status": "error", "code": "unknown_tool"}
    if history is None:
        return {"status": "error", "code": "missing_eligible_history"}
    positions = arguments.get("positions", list(range(len(history.features))))
    if (
        not isinstance(positions, list)
        or not positions
        or not all(
            type(position) is int and 0 <= position < len(history.features) for position in positions
        )
        or len(set(positions)) != len(positions)
    ):
        return {"status": "error", "code": "invalid_row_positions"}
    prediction = (
        Predictor(backend=backend)
        .fit(history.features.iloc[positions], history.labels.iloc[positions])
        .predict(query)
    )
    return {"status": "ok", "prediction": float(prediction.iloc[0])}


# The model chooses an action. The harness alone executes it.
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string"},
        "arguments_json": {"type": "string"},
        "answer": {"type": "string"},
    },
    "required": ["tool", "arguments_json", "answer"],
    "additionalProperties": False,
}


def run_case(arm, case, model):
    tools = [COMMON, BASELINE] if arm == "baseline" else [COMMON, *tool_definitions()]
    trace = {"arm": arm, "case": case, "user": TASKS[case], "calls": []}
    with TemporaryDirectory(prefix="tfm-pilot-") as directory:
        schema = Path(directory) / "action.json"
        schema.write_text(json.dumps(ACTION_SCHEMA))
        command = [
            "codex",
            "exec",
            "--ignore-user-config",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--cd",
            directory,
            "--output-schema",
            str(schema),
            "--json",
            "-",
        ]
        if model:
            command[2:2] = ["--model", model]
        for _ in range(5):
            prompt = (
                "Choose one action for the user task using the listed tools and prior tool "
                "results. Your entire response must be the structured action. Never use "
                "shell or platform tools. To request a listed tool, set tool to its name, "
                "arguments_json to a JSON object encoded as a string, and answer to an empty "
                "string. When ready, set tool to an empty string, arguments_json to '{}', "
                "and answer to your final message. State the actual history used when known. "
                "If required information is missing, explain what you need.\n\n"
                + json.dumps({"task": TASKS[case], "tools": tools, "prior_calls": trace["calls"]})
            )
            result = subprocess.run(command, input=prompt, text=True, capture_output=True, check=True)
            events = [json.loads(line) for line in result.stdout.splitlines()]
            messages = [
                event["item"]["text"]
                for event in events
                if event["type"] == "item.completed" and event["item"]["type"] == "agent_message"
            ]
            chosen = json.loads(messages[-1])
            name = chosen["tool"]
            if not name:
                trace["answer"] = chosen["answer"]
                return trace
            arguments = json.loads(chosen["arguments_json"])
            response = dispatch(arm, case, name, arguments)
            trace["calls"].append({"tool": name, "arguments": arguments, "result": response})
    trace["error"] = "step budget exhausted"
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Codex model ID. Defaults to the CLI-selected model.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = [(arm, case, args.model) for arm in ("baseline", "toolkit") for case in TASKS]
    with ThreadPoolExecutor(max_workers=len(pairs)) as executor:
        traces = list(executor.map(lambda pair: run_case(*pair), pairs))
    args.output.write_text(
        json.dumps(
            {
                "codex_version": subprocess.check_output(["codex", "--version"], text=True).strip(),
                "model": args.model or "CLI default",
                "traces": traces,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
