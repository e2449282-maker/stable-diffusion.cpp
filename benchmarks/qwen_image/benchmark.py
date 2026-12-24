"""Run the Qwen-Image CLI benchmark on one NVIDIA GPU."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import threading
import time
from datetime import datetime, timezone

from PIL import Image


SUITE = Path(__file__).with_name("workloads.json")
WEIGHTS = {
    "q2": "Qwen_Image-Q2_K.gguf",
    "q3": "Qwen_Image-Q3_K_S.gguf",
    "encoder": "Qwen2.5-VL-7B-Instruct.Q3_K_S.gguf",
    "vae": "Qwen_Image-VAE.safetensors",
}
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


PLACEMENTS = {
    "disk": ("--params-backend", "disk"),
    "cpu": ("--offload-to-cpu",),
    "mixed": ("--params-backend", "diffusion=cpu,te=disk,vae=disk"),
}


def command(cli, model_dir, suite, case, config, output, backend, placement="disk"):
    return [
        str(cli), "--diffusion-model", str(model_dir / WEIGHTS[config["weight"]]),
        "--llm", str(model_dir / WEIGHTS["encoder"]), "--vae", str(model_dir / WEIGHTS["vae"]),
        "--backend", backend, *PLACEMENTS[placement], "--max-vram", str(config["max_vram"]),
        "--disable-prefetch",
        "--sampling-method", suite["sampler"], "--cfg-scale", str(suite["cfg"]),
        "--flow-shift", str(suite["flow_shift"]), "--rng", "cpu", "--threads", "8",
        "--width", str(suite["width"]), "--height", str(suite["height"]),
        "--seed", str(case["seed"]), "--steps", str(config["steps"]),
        "--prompt", case["prompt"], "--output", str(output), "--verbose",
    ]


def image_dimensions(path):
    """Check chunk integrity and force decoding before accepting an output."""
    with path.open("rb") as stream:
        stream.seek(-12, os.SEEK_END)
        if stream.read() != b"\x00\x00\x00\x00IEND\xaeB`\x82":
            raise ValueError(f"Missing PNG end marker: {path}")
    with Image.open(path, formats=["PNG"]) as image:
        image.verify()
    with Image.open(path, formats=["PNG"]) as image:
        image.load()
        return image.size


def phase_times(log):
    """Leave absent or ambiguous timing fields empty."""
    phases = {}
    patterns = {
        "denoise_s": r"(?:sampling completed|sampling time|sampling took|sampling finished)[^\r\n]*?([\d.]+)\s*s\b",
        "decode_s": r"computing vae decode graph completed, taking ([\d.]+)s",
    }
    condition_ms = re.findall(r"computing condition graph completed, taking (\d+) ms", log)
    phases["conditioning_s"] = sum(map(int, condition_ms)) / 1000 if condition_ms else None
    for field, pattern in patterns.items():
        matches = re.findall(pattern, log, re.I)
        phases[field] = float(matches[0]) if len(matches) == 1 else None
    # Newer DGL executors report operator timings in seconds or milliseconds.
    # Prefer these outer timings over nested graph logs, without double counting.
    for operator, field in (("encode_prompt", "conditioning_s"), ("sample", "denoise_s"),
                            ("vae_decode", "decode_s")):
        times = re.findall(rf"\b{operator} completed in (\d+(?:\.\d+)?) (ms|s)\b", log)
        if times:
            seconds = [float(value) / (1000 if unit == "ms" else 1) for value, unit in times]
            phases[field] = (sum(seconds) if operator == "encode_prompt"
                             else seconds[0] if len(seconds) == 1 else None)
    return phases


class GpuMonitor:
    def __init__(self, index):
        self.samples = []
        self.start = time.perf_counter()
        self.process = subprocess.Popen(
            ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
             "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, creationflags=CREATE_NO_WINDOW,
        )
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for row in csv.reader(self.process.stdout, skipinitialspace=True):
            if len(row) == 3 and all(item.strip().isdigit() for item in row):
                self.samples.append((round(time.perf_counter() - self.start, 4), *map(int, row)))

    def close(self):
        self.process.terminate()
        self.process.wait()
        self.thread.join()
        self.process.stdout.close()


def write_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staging.replace(path)


def run_one(args, suite, case, config, run_id, placement="disk"):
    folder = args.output / run_id
    folder.mkdir(parents=True)
    image = folder / "image.png"
    log = folder / "engine.log"
    argv = command(args.cli, args.models, suite, case, config, image, args.backend, placement)
    monitor = GpuMonitor(args.gpu_index)
    started = datetime.now(timezone.utc).isoformat()
    return_code, issue, image_hash = None, None, None
    print(f"{run_id}: {config['weight']}, {config['steps']} steps, {config['max_vram']} GiB", flush=True)
    try:
        deadline = time.perf_counter() + 5
        while not monitor.samples and time.perf_counter() < deadline:
            time.sleep(0.025)
        start = time.perf_counter()
        start_offset = start - monitor.start
        try:
            with log.open("wb") as stream:
                proc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout)
            return_code = proc.returncode
        except (OSError, subprocess.TimeoutExpired) as error:
            issue = str(error)
        wall = time.perf_counter() - start
    finally:
        monitor.close()
    if return_code == 0:
        try:
            if image_dimensions(image) != (suite["width"], suite["height"]):
                raise ValueError("Output image dimensions differ from the workload")
            image_hash = hashlib.sha256(image.read_bytes()).hexdigest()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            issue = str(error)
    elif issue is None:
        issue = f"sd-cli exited with status {return_code}"
    samples = monitor.samples
    with (folder / "gpu.csv").open("w", encoding="ascii", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["monitor_seconds", "board_memory_mib", "gpu_util_percent", "temperature_c"])
        writer.writerows(samples)
    workload_samples = [row for row in samples if start_offset <= row[0] <= start_offset + wall]
    prior_samples = [row for row in samples if row[0] <= start_offset]
    if issue is None and not workload_samples:
        issue = "No GPU samples during inference"
    result = {
        "id": run_id, "case": case["id"], "config": config["id"],
        "seed": case["seed"], "width": suite["width"], "height": suite["height"],
        "steps": config["steps"], "max_vram_gib": config["max_vram"], "weight": config["weight"],
        "started_utc": started, "wall_s": round(wall, 4), "monitor_start_offset_s": round(start_offset, 4),
        "exit_code": return_code, "error": issue, "image_sha256": image_hash,
        "board_idle_mib": prior_samples[-1][1] if prior_samples else None,
        "board_peak_mib": max((row[1] for row in workload_samples), default=None),
        "gpu_samples_during_run": len(workload_samples), "command": argv,
    }
    result.update(phase_times(log.read_text(encoding="utf-8", errors="replace")) if log.exists() else {})
    write_json(folder / "run.json", result)
    print(f"  {wall:.2f} s | board peak {result['board_peak_mib']} MiB | {issue or 'OK'}", flush=True)
    return result


def schedule(suite, cases, configs, repeats):
    selected_cases = [case for case in suite["cases"] if not cases or case["id"] in cases]
    selected_configs = [config for config in suite["configs"] if not configs or config["id"] in configs]
    for repeat in range(1, repeats + 1):
        for case_index, case in enumerate(selected_cases):
            offset = (case_index + repeat - 1) % len(selected_configs)
            order = selected_configs[offset:] + selected_configs[:offset]
            for config in order:
                yield case, config, f"r{repeat:02d}-{case['id']}-{config['id']}"


def summarize(results):
    groups = {}
    for row in results:
        groups.setdefault(row["config"], []).append(row)
    summary = {}
    for group, records in groups.items():
        valid = [row for row in records if row["image_sha256"] and not row["error"]]
        times = [row["wall_s"] for row in valid]
        peaks = [row["board_peak_mib"] for row in valid if row["board_peak_mib"] is not None]
        summary[group] = {
            "success": len(valid), "scheduled": len(records),
            "wall_median_s": statistics.median(times) if times else None,
            "wall_min_s": min(times, default=None), "wall_max_s": max(times, default=None),
            "images_per_min_sequential": 60 * len(times) / sum(times) if times else None,
            "board_peak_median_mib": statistics.median(peaks) if peaks else None,
        }
    return summary


def main():
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", default="vulkan0")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--case", action="append", choices=[item["id"] for item in suite["cases"]])
    parser.add_argument("--config", action="append", choices=[item["id"] for item in suite["configs"]])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=2100)
    args = parser.parse_args()
    if args.repeats < 1 or args.timeout < 1:
        parser.error("--repeats and --timeout must be positive")
    jobs = list(schedule(suite, args.case, args.config, args.repeats))
    for name in {"encoder", "vae", *(config["weight"] for _, config, _ in jobs)}:
        if not (args.models / WEIGHTS[name]).is_file():
            parser.error(f"Missing model file {args.models / WEIGHTS[name]}")
    if not args.cli.is_file():
        parser.error(f"Missing sd-cli at {args.cli}")
    args.cli = args.cli.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.gpu_index), "--query-gpu=name,driver_version,memory.total",
         "--format=csv,noheader"], text=True, creationflags=CREATE_NO_WINDOW,
    ).strip()
    write_json(args.output / "batch.json", {
        "os": platform.platform(), "cpu": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "gpu": gpu, "backend": args.backend,
        "monitor_interval_ms": 200, "suite_sha256": hashlib.sha256(SUITE.read_bytes()).hexdigest(),
        "scheduled_runs": [run_id for _, _, run_id in jobs],
    })
    records = []
    for case, config, run_id in jobs:
        records.append(run_one(args, suite, case, config, run_id))
        write_json(args.output / "summary.json", summarize(records))
    return 0 if all(record["image_sha256"] and not record["error"] for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
