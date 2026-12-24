"""Retry only failed latency runs, in a separate directory with the original settings."""
import argparse
import hashlib
import json
from pathlib import Path

import benchmark
import latency


def retry_plan(suite, batch, cli_hash, suite_hash):
    plan = json.loads((batch / "batch.json").read_text("utf-8"))
    schedule = list(latency.jobs(suite))
    if (plan["scheduled_runs"] != [key for _, _, key in schedule] or
            plan["profiles"] != latency.profiles(suite) or plan["backend"] != "vulkan0" or
            plan["cli_sha256"] != cli_hash or plan["suite_sha256"] != suite_hash):
        raise ValueError("Original schedule, backend, CLI or workloads changed")
    todo = []
    for case, cfg, key in schedule:
        source = batch / key
        row = json.loads((source / "run.json").read_text("utf-8"))
        if not row["error"]:
            continue
        log = (source / "engine.log").read_text("utf-8", errors="replace").lower()
        if (row["exit_code"] in (0, None) or row["image_sha256"] or
                not any(s in log for s in ("ram graph capacity exceeded", "ram weight capacity exceeded"))):
            raise ValueError(f"{key}: only capacity errors can be retried")
        if (row["id"], row["case"], row["seed"], row["weight"], row["steps"],
                row["max_vram_gib"]) != (key, case["id"], case["seed"], cfg["weight"],
                                         cfg["steps"], cfg["max_vram"]):
            raise ValueError(f"{key}: recorded parameters differ")
        todo.append((case, cfg, key))
    return todo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("cli", "models", "batch", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.backend, args.gpu_index, args.timeout = "vulkan0", 0, 1500
    args.cli = args.cli.resolve()
    suite = json.loads(benchmark.SUITE.read_text("utf-8"))
    cli_hash = hashlib.sha256(args.cli.read_bytes()).hexdigest()
    suite_hash = hashlib.sha256(benchmark.SUITE.read_bytes()).hexdigest()
    todo = retry_plan(suite, args.batch, cli_hash, suite_hash)
    if not todo:
        print("No capacity failures")
        return 0
    if not all((args.models / name).is_file() for name in benchmark.WEIGHTS.values()):
        parser.error("Missing weights")
    for case, cfg, key in todo:
        original = json.loads((args.batch / key / "run.json").read_text("utf-8"))
        expected = benchmark.command(args.cli, args.models, suite, case, cfg,
                                     args.batch / key / "image.png", args.backend)
        if expected != original["command"]:
            parser.error(f"{key}: use the original executable and model paths")
    args.output.mkdir(parents=True, exist_ok=False)
    benchmark.write_json(args.output / "batch.json", {
        "cli_sha256": cli_hash, "suite_sha256": suite_hash, "backend": args.backend,
        "monitor_interval_ms": 200, "scheduled_runs": [key for _, _, key in todo],
    })
    records = [benchmark.run_one(args, suite, *job) for job in todo]
    return int(any(row["error"] for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
