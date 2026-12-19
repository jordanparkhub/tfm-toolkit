# Development workflow

Pick a [roadmap item](roadmap.md). Use a branch and PR for each reviewable
change. Write user-facing docs in English. Keep the existing Python 3.10
minimum and run the same checks as [CI](../.github/workflows/contract.yml).

## Local checks

From the repository root with uv installed, run the following commands.
Use Python 3.10 or 3.13. Add `--extra causilo` to sync and run commands
for checkpoint-backed development.

```sh
uv sync --locked --python 3.13
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked mypy
uv run --locked python -m pytest -q
uv build --wheel
```

Use `uv run ruff format` to apply formatting. Update `uv.lock` with
`uv lock` when dependencies change. Keep provider dependencies in extras
and developer tools in the dev group. CI installs the wheel before running
tests, public examples and the offline benchmark. Mypy checks typed package
code and skips unavailable third-party stubs.

## Public API and results

- Keep provider calls in adapters. Start with Causilo and describe required
  capabilities in the public API. Use a small offline backend for contracts.
- Type public inputs and outputs. Use NumPy-style docstrings for new public
  APIs, including table shapes, class order, defaults and recoverable errors.
  Prefer explicit parameters. Use dataclasses for structured configuration
  and results. Reserve YAML for reproducible experiment or job settings.
- Preserve query order, duplicate indices, class labels and the scope of
  selected rows. Make seeds explicit. Preserve supported imports and CLI paths.
- Return inspectable Python values. Keep plotting optional and reuse computed
  results when rendering. Record the reference, budget and any partial results.
  Document how to request a fresh calculation.
- Test the ordinary case, invalid inputs and state reuse. For agent tools
  cover routing, recovery and handoff in the [tool contract](tool-design.md).

## Definition of done

- [ ] Link the roadmap ID, decision and applicable acceptance cases.
- [ ] Exercise the public import, a runnable example and regression tests.
- [ ] Run the local checks. Verify wheel contents for new entry points or assets.
- [ ] For performance claims, link the frozen protocol, baseline, independent
      results, failures and cost measurements. Record unresolved gaps.
- [ ] Update the guide, relevant license records and roadmap evidence.
