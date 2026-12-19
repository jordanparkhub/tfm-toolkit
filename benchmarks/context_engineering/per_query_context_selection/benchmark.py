"""Compare context policies on fixed synthetic regression workloads."""

import argparse
import json
from importlib.metadata import version
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd

from tfm_toolkit import Predictor
from tfm_toolkit.backends import Backend, Causilo
from tfm_toolkit.backends.demo import ContextMean
from tfm_toolkit.context_engineering import NearestContext

SEED = 42
CONTEXT_ROWS = 128
QUERY_ROWS = 32
CONTEXT_SIZE = 8


def make_task(task: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Build separate context and query coordinates with known regression labels."""
    rng = np.random.default_rng(SEED)
    coordinates = rng.uniform(-1, 1, CONTEXT_ROWS + QUERY_ROWS)
    labels = coordinates**2 * 4 if task == "local_signal" else np.full(len(coordinates), 2.0)
    context = pd.DataFrame({"x": coordinates[:CONTEXT_ROWS], "y": labels[:CONTEXT_ROWS]})
    queries = pd.DataFrame({"x": coordinates[CONTEXT_ROWS:]})
    return context, queries, labels[CONTEXT_ROWS:]


def run_task(backend: Backend, task: str, repeats: int) -> dict[str, dict[str, float]]:
    context, queries, expected = make_task(task)
    static_rows = np.random.default_rng(SEED).choice(len(context), size=CONTEXT_SIZE, replace=False)
    policies = {
        "full": (context, None),
        "static": (context.iloc[sorted(static_rows)], None),
        "per_query": (context, CONTEXT_SIZE),
    }
    results = {}
    for name, (pool, size) in policies.items():
        latencies = []
        for _ in range(repeats):
            start = perf_counter()
            policy = NearestContext(n_neighbors=size) if size is not None else None
            predictor = Predictor(backend=backend, context_policy=policy)
            predictor.fit(pool.drop(columns="y"), pool["y"])
            result = predictor.predict(queries)
            latencies.append((perf_counter() - start) * 1000)

        values = result.to_numpy(dtype=float)
        if len(values) != len(expected) or not np.isfinite(values).all():
            raise ValueError(f"{name} returned invalid predictions for {task}.")
        results[name] = {
            "context_rows_per_query": size if size is not None else len(pool),
            "mae": float(np.mean(np.abs(values - expected))),
            "median_batch_ms": median(latencies),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("demo", "causilo"), default="demo")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.backend == "demo" and args.device != "cpu":
        parser.error("The demo backend uses CPU. Select --backend causilo for CUDA.")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    backend = (
        ContextMean()
        if args.backend == "demo"
        else Causilo("regression", device=args.device, model_version="1.5", random_state=SEED)
    )
    results = {
        task: run_task(backend, task, args.repeats) for task in ("local_signal", "constant_target")
    }
    output = {
        "workload": "synthetic/context-selection-v1",
        "backend": args.backend,
        "device": args.device,
        "context_rows": CONTEXT_ROWS,
        "seed": SEED,
        "query_rows": QUERY_ROWS,
        "repeats": args.repeats,
        "versions": {package: version(package) for package in ("numpy", "pandas", "tfm-toolkit")},
        "results": results,
    }
    if args.backend == "causilo":
        output["versions"]["causilo"] = version("causilo")
        output["versions"]["torch"] = version("torch")
        output["model_version"] = "1.5"
        if args.device == "cuda":
            import torch

            output["gpu"] = torch.cuda.get_device_name()
            output["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    print(json.dumps(output, indent=2))

    if args.backend == "demo":
        local = results["local_signal"]
        controls = results["constant_target"]
        target = min(local["full"]["mae"], local["static"]["mae"]) * 0.5
        if local["per_query"]["mae"] > target or any(
            result["mae"] > 1e-12 for result in controls.values()
        ):
            raise SystemExit("Synthetic context-selection acceptance criterion failed.")


if __name__ == "__main__":
    main()
