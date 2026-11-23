import json
from pathlib import Path
import struct
import tempfile
import unittest

import benchmark


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.suite = json.loads(benchmark.SUITE.read_text(encoding="utf-8"))

    def test_controlled_ablation(self):
        workload = self.suite["cases"][0]
        baseline, steps, quant, combined, memory = self.suite["configs"]

        def make(config):
            return benchmark.command(
                "sd-cli", Path("models"), self.suite, workload, config, "image.png", "vulkan0",
            )

        def changed(first, second):
            return {a[index - 1] for a, b in [(make(first), make(second))]
                    for index, (left, right) in enumerate(zip(a, b, strict=True)) if left != right}

        self.assertEqual(changed(baseline, steps), {"--steps"})
        self.assertEqual(changed(baseline, quant), {"--diffusion-model"})
        self.assertEqual(changed(steps, combined), {"--diffusion-model"})
        self.assertEqual(changed(combined, memory), {"--max-vram"})

    def test_schedule_covers_every_pair_and_rotates_order(self):
        records = list(benchmark.schedule(self.suite, None, None, 2))
        self.assertEqual(len(records), 30)
        self.assertEqual(len({item[2] for item in records}), 30)
        self.assertEqual(records[0][1]["id"], "baseline")
        self.assertEqual(records[5][1]["id"], "steps")
        self.assertEqual(records[15][1]["id"], "steps")

    def test_extract_phases(self):
        log = (
            "[I] computing condition graph completed, taking 3068 ms --- conditioner.hpp:3420\n"
            "[I] computing condition graph completed, taking 1827 ms --- conditioner.hpp:3420\n"
            "[I] sampling completed, taking 87.17s --- sampling.cpp:99\n"
            "[I] computing vae decode graph completed, taking 1.64s --- vae.hpp:372\n"
        )
        self.assertEqual(benchmark.phase_times(log),
                         {"conditioning_s": 4.895, "denoise_s": 87.17, "decode_s": 1.64})
        self.assertEqual(benchmark.phase_times("No completed phases"),
                         {"conditioning_s": None, "denoise_s": None, "decode_s": None})

    def test_png_dimensions_and_invalid_header(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" + struct.pack(">II", 384, 512))
            self.assertEqual(benchmark.image_dimensions(image), (384, 512))
            image.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                benchmark.image_dimensions(image)

    def test_failed_runs_are_counted_but_excluded_from_metrics(self):
        good = {"config": "baseline", "image_sha256": "abc", "error": None,
                "wall_s": 30, "board_peak_mib": 6500}
        fail = {**good, "image_sha256": None, "error": "OOM", "wall_s": 4}
        result = benchmark.summarize([good, fail])["baseline"]
        self.assertEqual((result["success"], result["scheduled"]), (1, 2))
        self.assertEqual(result["wall_median_s"], 30)
        self.assertEqual(result["images_per_min_sequential"], 2)


if __name__ == "__main__":
    unittest.main()
