"""Ensure benchmark failures remain visible in machine-readable reports."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class BenchmarkRecordTests(unittest.TestCase):
    def test_report_preserves_outcome_and_rejects_overwrite(self) -> None:
        for body, status in [
            ("print('{}')", "ok"),
            ("print('{}')\nraise SystemExit(3)", "failed"),
            ("print('invalid')", "failed"),
            ("print('{\"score\": NaN}')", "failed"),
        ]:
            with self.subTest(body=body), TemporaryDirectory() as directory:
                script = Path(directory) / "fixture.py"
                script.write_text(body)
                output = Path(directory) / "run.json"
                command = [sys.executable, "benchmarks/run.py", "--output", str(output), str(script)]
                result = subprocess.run(command, capture_output=True)
                record = json.loads(output.read_text())
                self.assertEqual(record["status"], status)
                self.assertEqual(result.returncode == 0, status == "ok")
                self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
                self.assertEqual(json.loads(output.read_text()), record)
