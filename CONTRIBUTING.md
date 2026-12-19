# Contributing to TFM Toolkit

This guide is for repository changes. For using an existing tool, start with
the [Tools list](README.md#tools) and its README.

See the [roadmap](docs/roadmap.md) and [development workflow](docs/development.md)
for the engineering checklist and setup.

For agent tools, start with the four mandatory checks in [Designing tools for LLMs](docs/tool-design.md).
Review the decision and its acceptance cases before choosing the callable
shape. Add a tool to the index when its public path and acceptance cases run.
Follow [Per-Query Context Selection](src/tfm_toolkit/tools/context_engineering/per_query_context_selection/README.md)
for an end-to-end example.

## Tool proposal template

Use this outline in the tool README.

1. **Decision and existing path.** Name the user task, the closest existing
   workflow, and the TFM decision that needs a new interface.
2. **Call judgment.** Draft the description the LLM will actually see. List the
   facts it gets at runtime, where it gets them, and when to use the default or
   ask for missing information.
3. **Execution and meaning.** Sketch the arguments and one successful and
   recoverable result. State what claim the result supports and what a later
   tool needs to reproduce or explain it.
4. **Acceptance cases.** Record input information, expected next action and
   expected interpretation for each case. Add the observed results at
   implementation and identify the existing-interface baseline for LLM claims.
5. **Sources & license.** Record implementation references and relevant terms,
   using the [licensing guide](docs/licensing.md).

Use [Tool evaluation](docs/benchmarking.md) for model benchmarks. Keep
provider-specific invocation in backend adapters.

## Tool folder layout

Follow the [architecture guide](docs/architecture.md) for package boundaries.

Give each tool one folder under `src/tfm_toolkit/tools/<group>/`. Start with
`README.md` and add files as the tool actually needs them.

| File | Purpose |
| --- | --- |
| `README.md` | Status, public entry point, usage, sources, and evaluation |
| `__init__.py` | Package marker required to install the tool. Re-export its public callable here when the implementation lives in another module. |
| `examples/<group>/<example>.py` | Minimal runnable Python usage |
| `agent.py` | Callable descriptions and agent entry point when exposed |
| `examples/<group>/agent_example.py` | Runnable tool-call walkthrough when exposed |
| `benchmarks/<group>/<tool>/benchmark.py` | Runnable evaluation and result output |

A proposal can start with its README. When implementing it, add
`__init__.py` in both the group and the tool directories so the wheel
includes the tool. Document the import users should call. Existing workflows
can use a shared entry point such as `tfm_toolkit.Predictor`. Link a small
example that exercises that same entry point and shows the expected output.
Keep its status current in the project README.

Keep prediction in `core/`, model adapters in `backends/` and algorithms
in their feature package. Put tool contract tests in `tests/tools/` and
algorithm tests under the corresponding group in `tests/`. Include
`__init__.py` in test subdirectories for unittest discovery.

## Design the Python API

Choose the callable shape based on its inputs and state. The reference tool
uses a context policy with `Predictor` and exposes a tool-call interface for
inspection and execution.

Use `X_context`, `y_context`, and `X_query` for labeled context and query
inputs where applicable. Document the public import, input and output shapes,
and required backend capabilities in the tool README. Keep provider-specific
inference in the backend adapter. Expose capabilities as tools need them.

## Verify a change

Install from the repository root and run the offline contract tests.

```sh
uv sync --locked
uv run --locked python -m pytest -q
```

Run the affected tool's documented example when changing its public behavior.
From the repository root, use `python examples/<group>/<example>.py`. For a new callable, verify its
documented import from an installed wheel so the packaging path is covered.

Use the [Tool checklist](.github/pull_request_template.md#tool-checklist) to
link the results and any relevant benchmark or source updates in the PR.
