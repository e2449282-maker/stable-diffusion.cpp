"""Generate an image using a measured Qwen-Image configuration and retain attempts."""

import argparse
import json
from pathlib import Path

from benchmark import PLACEMENTS, SUITE, WEIGHTS, run_one, write_json
from latency import profiles


def capacity_failure(record, log):
    if record["exit_code"] in (None, 0):
        return False
    return any(message in log.lower() for message in (
        "ram weight capacity exceeded", "ram graph capacity exceeded",
        "vram weight capacity exceeded", "vram graph capacity exceeded",
    ))


def main():
    suite = json.loads(SUITE.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--policy", choices=("latency", "memory", "preview"), default="latency",
                        help="8 steps at 5 GiB, 8 steps at 3.5 GiB or a 6-step preview at 5 GiB")
    parser.add_argument("--placement", choices=tuple(PLACEMENTS), default="disk",
                        help="Initial parameter storage. Capacity retry always uses disk.")
    parser.add_argument("--backend", default="vulkan0")
    parser.add_argument("--gpu-index", default=0, type=int)
    parser.add_argument("--timeout", default=2100, type=int)
    args = parser.parse_args()
    if not args.cli.is_file() or any(not (args.models / WEIGHTS[key]).is_file()
                                     for key in ("q2", "encoder", "vae")):
        parser.error("Missing executable or required model file")
    if args.timeout < 1 or not args.prompt.strip():
        parser.error("A prompt and positive timeout are required")
    args.cli = args.cli.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    case = {"id": "custom", "prompt": args.prompt, "seed": args.seed}
    configs = {item["id"]: item for item in suite["configs"]}
    configs.update({item["id"]: item for item in profiles(suite)})
    first = "combined" if args.policy == "latency" else args.policy
    attempts = [run_one(args, suite, case, configs[first], f"attempt-01-{first}", args.placement)]
    log_path = args.output / attempts[0]["id"] / "engine.log"
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if (first != "memory" or args.placement != "disk") and capacity_failure(attempts[0], log):
        attempts.append(run_one(args, suite, case, configs["memory"], "attempt-02-memory"))
    final = attempts[-1]
    success = bool(final["image_sha256"] and not final["error"])
    write_json(args.output / "deployment.json", {
        "policy": args.policy, "initial_placement": args.placement,
        "attempts": [item["id"] for item in attempts],
        "total_inference_wall_s": round(sum(item["wall_s"] for item in attempts), 4),
        "success": success, "image": f'{final["id"]}/image.png' if success else None,
    })
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
