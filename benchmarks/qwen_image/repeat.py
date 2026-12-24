"""Repeat Qwen-Image inference in counterbalanced pairs, one process per image."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import benchmark
import placement


def schedule(cases, reference="disk"):
    """Two pairs per scene. Reverse the leading mode on alternate scenes."""
    jobs = []
    for i, case in enumerate(cases):
        modes = ["stream", reference] if i % 2 == 0 else [reference, "stream"]
        for j, mode in enumerate(modes + modes[::-1], 1):
            jobs.append((f"{case['id']}-{j}-{mode}", case["id"], mode))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--reference", choices=("disk", "mixed"), default="disk")
    parser.add_argument("--case", choices=("still-life", "sign", "landscape"))
    args = parser.parse_args()
    if sys.platform != "win32" or args.timeout <= 0:
        parser.error("Windows and a positive timeout are required")
    if not args.cli.is_file() or not all((args.models / benchmark.WEIGHTS[k]).is_file()
                                        for k in ("q2", "encoder", "vae")):
        parser.error("Missing executable or required model file")
    import psutil

    args.cli = args.cli.resolve()
    suite = json.loads(benchmark.SUITE.read_text("utf-8"))
    cases = [c for c in suite["cases"] if not args.case or c["id"] == args.case]
    jobs = schedule(cases, args.reference)
    args.output.mkdir(parents=True, exist_ok=False)
    benchmark.write_json(args.output / "plan.json", {
        "jobs": jobs, "reference": args.reference, "target_interval_ms": 200,
        "psutil": psutil.__version__, "python": sys.version,
        "suite_sha256": hashlib.sha256(benchmark.SUITE.read_bytes()).hexdigest(),
        "cli_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
    })
    statuses = []
    for name, case_id, mode in jobs:
        stream = mode == "stream"
        statuses.append(placement.run(args, suite, name, "mixed" if stream else mode,
                                      case_id, stream))
    return 0 if all(statuses) else 1


if __name__ == "__main__":
    raise SystemExit(main())
