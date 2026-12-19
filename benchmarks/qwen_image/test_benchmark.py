import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import benchmark
from verify_assets import verify_file
from deploy import capacity_failure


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

    def test_dgl_operator_seconds_and_milliseconds(self):
        log = (
            "[I] computing condition graph completed, taking 2500 ms\n"
            "[I] encode_prompt completed in 3.58 s --- executor.cpp:22\n"
            "[I] encode_prompt completed in 2.99 s --- executor.cpp:22\n"
            "[I] sample completed in 135.18 s --- executor.cpp:22\n"
            "[I] vae_decode completed in 991.12 ms --- executor.cpp:22\n"
            "[I] DGL execution completed in 143.40 s --- executor.cpp:22\n"
        )
        phases = benchmark.phase_times(log)
        self.assertAlmostEqual(phases["conditioning_s"], 6.57)
        self.assertAlmostEqual(phases["decode_s"], 0.99112)
        self.assertEqual(phases["denoise_s"], 135.18)

    def test_dgl_ambiguous_timings_stay_empty(self):
        log = "sample completed in 1 s\nvae_decode completed in 200 ms\n" * 2
        phases = benchmark.phase_times(log)
        self.assertIsNone(phases["denoise_s"])
        self.assertIsNone(phases["decode_s"])

    def test_png_dimensions_and_truncation(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            Image.new("RGB", (384, 512)).save(image)
            self.assertEqual(benchmark.image_dimensions(image), (384, 512))
            payload = image.read_bytes()
            for incomplete in (b"corrupt", payload[:24], payload[:-1]):
                image.write_bytes(incomplete)
                with self.assertRaises((ValueError, OSError)):
                    benchmark.image_dimensions(image)

    def test_png_rejects_bad_data_crc(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Path(temp) / "image.png"
            Image.new("RGB", (32, 32)).save(image)
            data = bytearray(image.read_bytes())
            data[data.index(b"IDAT") + 4] ^= 1
            image.write_bytes(data)
            with self.assertRaises(SyntaxError):
                benchmark.image_dimensions(image)

    def test_gpu_sample_before_start_is_not_a_workload_measurement(self):
        with tempfile.TemporaryDirectory() as temp, patch("benchmark.GpuMonitor") as monitor, \
                patch("benchmark.subprocess.run") as run:
            args = SimpleNamespace(output=Path(temp), cli="sd-cli", models=Path("models"),
                                   backend="vulkan0", gpu_index=0, timeout=5)
            monitor.return_value.start = 0
            monitor.return_value.samples = [(0, 700, 0, 40)]

            def produce_png(argv, **kwargs):
                Image.new("RGB", (384, 384)).save(argv[argv.index("--output") + 1])
                return SimpleNamespace(returncode=0)

            run.side_effect = produce_png
            result = benchmark.run_one(args, self.suite, self.suite["cases"][0],
                                       self.suite["configs"][0], "missing-samples")
            self.assertIsNotNone(result["image_sha256"])
            self.assertEqual(result["gpu_samples_during_run"], 0)
            self.assertIn("No GPU samples", result["error"])
            self.assertEqual(benchmark.summarize([result])["baseline"]["success"], 0)

    def test_failed_runs_are_counted_but_excluded_from_metrics(self):
        good = {"config": "baseline", "image_sha256": "abc", "error": None,
                "wall_s": 30, "board_peak_mib": 6500}
        fail = {**good, "image_sha256": None, "error": "OOM", "wall_s": 4}
        result = benchmark.summarize([good, fail])["baseline"]
        self.assertEqual((result["success"], result["scheduled"]), (1, 2))
        self.assertEqual(result["wall_median_s"], 30)
        self.assertEqual(result["images_per_min_sequential"], 2)

    def test_asset_verification_rejects_corruption_and_missing_files(self):
        payload = b"model input"
        entry = {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
        with tempfile.TemporaryDirectory() as temp:
            asset = Path(temp) / "asset.gguf"
            self.assertFalse(verify_file(asset, entry)["ok"])
            asset.write_bytes(payload)
            self.assertTrue(verify_file(asset, entry)["ok"])
            asset.write_bytes(b"other input")
            self.assertFalse(verify_file(asset, entry)["ok"])

    def test_fallback_only_after_capacity_failure(self):
        self.assertTrue(capacity_failure({"exit_code": 1}, "RAM weight capacity exceeded"))
        self.assertFalse(capacity_failure({"exit_code": 0}, "RAM weight capacity exceeded"))
        self.assertFalse(capacity_failure({"exit_code": 1}, "invalid model file"))

    def test_timeout_is_not_a_capacity_exit(self):
        self.assertFalse(capacity_failure({"exit_code": None}, "RAM graph capacity exceeded"))


if __name__ == "__main__":
    unittest.main()
