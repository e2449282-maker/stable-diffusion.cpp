"""Offline checks for the placement experiment and deployment policies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import benchmark
import deploy
from placement import placement_command


class PlacementTests(unittest.TestCase):
    def test_controlled_options(self):
        suite = json.loads(benchmark.SUITE.read_text(encoding="utf-8"))
        profiles = {
            "cpu": ["--offload-to-cpu"],
            "disk": ["--params-backend", "disk"],
            "mixed": ["--params-backend", "diffusion=cpu,te=disk,vae=disk"],
        }
        commands = []
        for mode, flags in profiles.items():
            cmd = placement_command("sd-cli", Path("models"), suite, "test.png", mode)
            index = cmd.index(flags[0])
            self.assertEqual(cmd[index:index + len(flags)], flags)
            self.assertEqual(cmd[cmd.index("--backend") + 1], "vulkan0")
            del cmd[index:index + len(flags)]
            commands.append(cmd)
        self.assertEqual(commands[0], commands[1])
        self.assertEqual(commands[0], commands[2])

    def exercise(self, mode, policy, message):
        calls = []

        def fake(args, suite, case, config, name, placement="disk"):
            calls.append((config["id"], placement))
            folder = args.output / name
            folder.mkdir()
            (folder / "engine.log").write_text(message, encoding="utf-8")
            return dict(id=name, exit_code=1, image_sha256=None, error="failure", wall_s=1)

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            cli = base / "sd-cli"
            cli.touch()
            for name in benchmark.WEIGHTS.values():
                (base / name).touch()
            args = ["deploy.py", "--cli", str(cli), "--models", temp, "--output",
                    str(base / "output"), "--prompt", "cup", "--seed", "1",
                    "--policy", policy, "--placement", mode]
            with patch("sys.argv", args), patch("deploy.run_one", side_effect=fake):
                self.assertEqual(deploy.main(), 1)
            record = json.loads((base / "output/deployment.json").read_text(encoding="utf-8"))
            self.assertEqual(len(record["attempts"]), len(calls))
            self.assertEqual(record["total_inference_wall_s"], len(calls))
            self.assertFalse(record["success"])
        return calls

    def test_capacity_retry_uses_disk_once(self):
        self.assertEqual(self.exercise("mixed", "latency", "RAM weight capacity exceeded"),
                         [("combined", "mixed"), ("memory", "disk")])

    def test_preview_capacity_retry_uses_conservative_budget(self):
        self.assertEqual(self.exercise("disk", "preview", "VRAM weight capacity exceeded"),
                         [("preview", "disk"), ("memory", "disk")])

    def test_avoid_duplicate_attempt(self):
        self.assertEqual(self.exercise("disk", "memory", "RAM graph capacity exceeded"),
                         [("memory", "disk")])

    def test_switch_storage_without_changing_low_budget(self):
        self.assertEqual(self.exercise("cpu", "memory", "RAM graph capacity exceeded"),
                         [("memory", "cpu"), ("memory", "disk")])

    def test_no_retry_for_bad_input(self):
        self.assertEqual(self.exercise("mixed", "latency", "invalid gguf"),
                         [("combined", "mixed")])


if __name__ == "__main__":
    unittest.main()
