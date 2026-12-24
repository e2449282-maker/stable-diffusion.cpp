"""Paired Windows host-memory study for Qwen Image on the Vulkan backend."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image

import benchmark


def placement_command(cli, models, suite, output, placement, case_id="still-life", prefetch=False):
    case = next(c for c in suite["cases"] if c["id"] == case_id)
    config = next(c for c in suite["configs"] if c["id"] == "combined")
    cmd = benchmark.command(cli, models, suite, case, config, output, "vulkan0", placement)
    if prefetch:
        cmd.remove("--disable-prefetch")
    return cmd


def run(args, suite, name, placement, case_id="still-life", prefetch=False):
    import psutil

    folder = args.output / name
    folder.mkdir()
    image = folder / "image.png"
    command = placement_command(args.cli, args.models, suite, image, placement, case_id, prefetch)
    print(name, flush=True)
    monitor = benchmark.GpuMonitor(0)
    rows = []
    issue = None
    try:
        deadline = time.perf_counter() + 5
        while not monitor.samples and time.perf_counter() < deadline:
            time.sleep(.025)
        if not monitor.samples:
            raise RuntimeError("No GPU monitor samples")
        with (folder / "engine.log").open("wb") as log:
            stamp = datetime.now(timezone.utc).isoformat()
            start = time.perf_counter()
            offset = start - monitor.start
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as proc:
                try:
                    child = psutil.Process(proc.pid)
                    while proc.poll() is None:
                        elapsed = time.perf_counter() - start
                        if elapsed >= args.timeout:
                            issue = "timeout"
                            proc.kill()
                            break
                        try:
                            mem = child.memory_info()
                        except psutil.NoSuchProcess:
                            break
                        rows.append((round(elapsed, 5), mem.rss, mem.private,
                                     psutil.virtual_memory().available))
                        try:
                            proc.wait(timeout=.2)
                        except subprocess.TimeoutExpired:
                            pass
                except BaseException:
                    if proc.poll() is None:
                        proc.kill()
                    raise
                code = proc.wait()
            wall = time.perf_counter() - start
    finally:
        monitor.close()
    samples = [(round(t - offset, 5), used, util, temp) for t, used, util, temp in monitor.samples
               if offset <= t <= offset + wall]
    for file, header, points in [
        ("host.csv", ["elapsed_s", "working_set_bytes", "private_bytes", "available_bytes"], rows),
        ("gpu.csv", ["elapsed_s", "board_mib", "util_percent", "temperature_c"], samples),
    ]:
        with (folder / file).open("w", newline="", encoding="ascii") as out:
            writer = csv.writer(out)
            writer.writerow(header)
            writer.writerows(points)
    digest = None
    if code:
        issue = issue or f"sd-cli exit {code}"
    elif not rows or not samples:
        issue = "missing telemetry"
    else:
        try:
            if benchmark.image_dimensions(image) != (suite["width"], suite["height"]):
                raise ValueError("unexpected image size")
            with Image.open(image) as im:
                digest = hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            issue = str(error)
    log_text = (folder / "engine.log").read_text("utf-8", errors="replace")
    record = dict(placement=placement, case_id=case_id, prefetch=prefetch,
                  command=command, started_utc=stamp, pid=proc.pid,
                  wall_s=round(wall, 5), exit_code=code, error=issue,
                  rgb_sha256=digest, host_samples=len(rows), gpu_samples=len(samples),
                  peak_working_set_bytes=max((row[1] for row in rows), default=None),
                  peak_private_bytes=max((row[2] for row in rows), default=None),
                  peak_board_mib=max((row[1] for row in samples), default=None),
                  **benchmark.phase_times(log_text))
    benchmark.write_json(folder / "run.json", record)
    print(f"{wall:.2f}s, {len(rows)} host samples, {issue or 'OK'}", flush=True)
    return issue is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--compare", choices=("cpu", "mixed"), default="cpu")
    parser.add_argument("--reference", choices=("disk", "cpu"), default="disk")
    args = parser.parse_args()
    if args.reference == args.compare:
        parser.error("Choose two different placement modes")
    if sys.platform != "win32" or args.timeout < 1:
        parser.error("Windows and a positive timeout are required")
    import psutil

    if not args.cli.is_file() or not all((args.models / benchmark.WEIGHTS[n]).is_file()
                                         for n in ("q2", "encoder", "vae")):
        parser.error("Missing runtime or Qwen Image components")
    args.cli = args.cli.resolve()
    suite = json.loads(benchmark.SUITE.read_text("utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    order = [args.compare, args.reference, args.reference, args.compare]
    benchmark.write_json(args.output / "plan.json", {
        "order": order, "target_interval_ms": 200, "psutil": psutil.__version__,
        "suite_sha256": hashlib.sha256(benchmark.SUITE.read_bytes()).hexdigest(),
        "cli_sha256": hashlib.sha256(args.cli.read_bytes()).hexdigest(),
    })
    ok = [run(args, suite, f"{i:02d}-{mode}", mode) for i, mode in enumerate(order, 1)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
