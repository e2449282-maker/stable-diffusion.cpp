"""Paired latency benchmark of 20, 8 and 6 steps with reversed second round."""
import argparse
import hashlib
import json
from pathlib import Path

import benchmark


def profiles(suite):
    options = {c["id"]: c.copy() for c in suite["configs"]}
    fast = dict(options["combined"], id="preview", steps=6)
    return [options["baseline"], options["combined"], fast]


def jobs(suite):
    configs = profiles(suite)
    for i, case in enumerate(suite["cases"]):
        rotated = configs[i:] + configs[:i]
        for index, order in enumerate((rotated, rotated[::-1]), 1):
            for cfg in order:
                yield case, cfg, f"r{index:02d}-{case['id']}-{cfg['id']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=1500)
    args = parser.parse_args()
    args.backend, args.gpu_index = "vulkan0", 0
    if not args.cli.is_file() or not all((args.models / w).is_file()
                                          for w in benchmark.WEIGHTS.values()):
        parser.error("Missing CLI or Qwen-Image component")
    if args.timeout < 1:
        parser.error("Timeout must be positive")
    args.cli = args.cli.resolve()
    suite = json.loads(benchmark.SUITE.read_text("utf-8"))
    plan = list(jobs(suite))
    args.output.mkdir(parents=True, exist_ok=False)
    benchmark.write_json(args.output / "batch.json", {
        "suite_sha256": hashlib.sha256(benchmark.SUITE.read_bytes()).hexdigest(),
        "cli_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
        "backend": args.backend, "monitor_interval_ms": 200,
        "profiles": profiles(suite), "warmup": "warmup",
        "scheduled_runs": [key for _, _, key in plan],
    })
    warmup = benchmark.run_one(args, suite, suite["cases"][0], profiles(suite)[1], "warmup")
    if warmup["error"]:
        raise SystemExit("Warmup failed. See warmup/run.json before restarting in a new directory.")
    records = []
    for case, cfg, key in plan:
        records.append(benchmark.run_one(args, suite, case, cfg, key))
        benchmark.write_json(args.output / "summary.json", benchmark.summarize(records))
    return int(any(r["error"] or not r["image_sha256"] for r in records))


if __name__ == "__main__":
    raise SystemExit(main())
