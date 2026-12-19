"""Run a benchmark that emits one JSON object and record the outcome."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter


def revision() -> str | None:
    """Resolve a local checkout or an explicitly supplied archive revision."""
    if os.environ.get("TOOLKIT_REVISION"):
        return os.environ["TOOLKIT_REVISION"]
    if not Path(".git").exists():
        return None
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("script", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(args.script), *args.args]
    record = {
        "schema_version": 1,
        "revision": revision(),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    if path.exists():
        parser.error(f"Choose a new output path. {path} already exists.")
    start = perf_counter()
    process = subprocess.run(command, stdout=subprocess.PIPE, text=True)
    record["elapsed_seconds"] = perf_counter() - start
    record["exit_code"] = process.returncode
    try:
        payload = json.loads(process.stdout)
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        json.dumps(payload, allow_nan=False)
    except ValueError as error:
        record["output_error"] = str(error)
        payload = None
    record["benchmark"] = payload
    success = process.returncode == 0 and payload is not None
    record["status"] = "ok" if success else "failed"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(path)
    if not success:
        raise SystemExit(process.returncode or 1)


if __name__ == "__main__":
    main()
