# TFM Toolkit agent guide

## Working on the roadmap

- Start with [the roadmap](docs/roadmap.md), [architecture](docs/architecture.md)
  and [development workflow](docs/development.md). Link evidence when checking
  an item. Record missed targets and the next experiment.
- Keep Causilo calls in adapters and reusable algorithms in task packages.
  Type public APIs, preserve existing imports and keep rendering optional.
- Explore in `experiments/`, freeze protocols in `benchmarks/` and publish
  reviewed results in `evaluations/`. Keep raw runs and secrets out of Git.
- Use locked uv dependencies. Run Ruff lint and format checks, mypy, pytest
  and the wheel build using the commands in the development guide.
- For NUMS research jobs follow [the run guide](docs/benchmarking.md#nums-studio).
  Preview committed settings, wait for run approval, submit once and retain
  the Request ID and durable results.

## Using a tool

- Start at the [Tools list](README.md#tools). Inspect the implemented tool's
  callable description and runtime state before choosing a route.
- Resolve missing eligibility, reference or backend facts before relying on
  a result. Follow the documented recovery response.
- Report what the run actually used and what the output supports. Use the
  returned scope, configuration and evidence when explaining a prediction.

## Changing a tool

- Start with [Designing tools for LLMs](docs/tool-design.md) and the
  [PR checklist](.github/pull_request_template.md). Show the existing library
  path and write acceptance cases before implementing the new interface.
- Walk through what the LLM can see at each decision. Put stable guidance
  in the callable description, changing facts in inspection or validation,
  choices in arguments and execution facts in results.
- Keep provider calls in backend adapters. Exercise the public tool call and
  existing Python path when both are exposed. Report contract, LLM and model
  evidence separately.
- Follow [Tool evaluation](docs/benchmarking.md) for model claims and the
  [licensing guide](docs/licensing.md) for upstream material.
