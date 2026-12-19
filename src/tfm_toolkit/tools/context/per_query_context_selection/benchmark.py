"""Compatibility entry point for benchmarks/context_engineering/per_query_context_selection/benchmark.py."""

from tfm_toolkit._benchmark.benchmark import main, make_task, run_task

__all__ = ["main", "make_task", "run_task"]


if __name__ == "__main__":
    main()
