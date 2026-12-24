"""Exercise the retry gate without a model, CLI or GPU."""
import json
from pathlib import Path
import tempfile
import unittest

import benchmark
import latency
import retry_latency


class RetryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.batch = Path(temp.name)
        self.suite = json.loads(benchmark.SUITE.read_text("utf-8"))
        self.plan = list(latency.jobs(self.suite))
        benchmark.write_json(self.batch / "batch.json", {
            "profiles": latency.profiles(self.suite), "backend": "vulkan0",
            "cli_sha256": "cli", "suite_sha256": "suite",
            "scheduled_runs": [k for _, _, k in self.plan],
        })
        for case, cfg, key in self.plan:
            folder = self.batch / key
            folder.mkdir()
            benchmark.write_json(folder / "run.json", dict(error=None))
        case, cfg, key = self.plan[0]
        self.folder = self.batch / key
        self.failed = dict(error="exit 1", exit_code=1, id=key, case=case["id"],
                           seed=case["seed"], weight=cfg["weight"], steps=cfg["steps"],
                           max_vram_gib=cfg["max_vram"], image_sha256=None)
        (self.folder / "engine.log").write_text("RAM graph capacity exceeded", encoding="utf-8")

    def retry(self):
        return retry_latency.retry_plan(self.suite, self.batch, "cli", "suite")

    def test_retry_only_capacity_failure(self):
        self.assertEqual(self.retry(), [])
        benchmark.write_json(self.folder / "run.json", self.failed)
        self.assertEqual(self.retry(), self.plan[:1])

    def test_never_relabel_a_different_setting(self):
        benchmark.write_json(self.folder / "run.json", dict(self.failed, steps=8))
        with self.assertRaisesRegex(ValueError, "parameters"):
            self.retry()

    def test_reject_unknown_failure(self):
        benchmark.write_json(self.folder / "run.json", self.failed)
        (self.folder / "engine.log").write_text("model corrupted", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "capacity"):
            self.retry()

    def test_reject_changed_executable(self):
        with self.assertRaisesRegex(ValueError, "CLI"):
            retry_latency.retry_plan(self.suite, self.batch, "other", "suite")


if __name__ == "__main__":
    unittest.main()
