"""Order, pairing, and mode invariants for the two repeated GPU experiments."""
import copy
import json
from pathlib import Path
import unittest

import benchmark
import latency
import placement
import repeat


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.suite = json.loads(benchmark.SUITE.read_text("utf-8"))

    def test_preview_only_changes_steps(self):
        original = copy.deepcopy(self.suite)
        _, standard, fast = latency.profiles(self.suite)
        self.assertEqual(fast, dict(standard, id="preview", steps=6))
        self.assertEqual(original, self.suite)

    def test_latency_complete_and_balanced(self):
        jobs = list(latency.jobs(self.suite))
        self.assertEqual(len(set(k for _, _, k in jobs)), 18)
        leaders = []
        for case in self.suite["cases"]:
            sequence = [cfg["id"] for c, cfg, _ in jobs if c == case]
            self.assertEqual(sequence[:3], sequence[3:][::-1])
            self.assertEqual(set(sequence), {"baseline", "combined", "preview"})
            leaders.append(sequence[0])
        self.assertEqual(len(set(leaders)), 3)

    def test_prefetch_preserves_workload(self):
        for case in self.suite["cases"]:
            args = ("sd-cli", Path("models"), self.suite, "image.png", "mixed", case["id"])
            plain = placement.placement_command(*args)
            enabled = placement.placement_command(*args, prefetch=True)
            plain.remove("--disable-prefetch")
            self.assertEqual(plain, enabled)
            self.assertIn(case["prompt"], enabled)
            self.assertEqual(enabled[enabled.index("--seed") + 1], str(case["seed"]))

    def test_storage_counterbalance(self):
        jobs = repeat.schedule(self.suite["cases"])
        self.assertEqual(len(set(k for k, _, _ in jobs)), 12)
        for offset in range(0, 12, 4):
            a, b, c, d = [mode for _, _, mode in jobs[offset:offset + 4]]
            self.assertEqual((a, b), (d, c))
            self.assertEqual({a, b}, {"disk", "stream"})
        self.assertNotEqual(jobs[0][2], jobs[4][2])


if __name__ == "__main__":
    unittest.main()
