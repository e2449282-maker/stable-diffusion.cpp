"""Verify pinned Qwen-Image inputs before running a benchmark."""

import argparse
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).with_name("assets.json")


def verify_file(path, entry):
    result = {"file": path.name, "expected_sha256": entry["sha256"]}
    try:
        digest = hashlib.sha256()
        length = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                length += len(block)
                digest.update(block)
        result.update(bytes=length, sha256=digest.hexdigest())
        result["ok"] = (
            result["sha256"] == entry["sha256"]
            and ("bytes" not in entry or length == entry["bytes"])
        )
    except OSError as error:
        result.update(ok=False, error=str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--release", type=Path, help="Original Vulkan release ZIP")
    parser.add_argument("--output", type=Path, help="Save the verification record")
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    results = [verify_file(args.models / entry["file"], entry) for entry in manifest["models"]]
    if args.release is not None:
        results.append(verify_file(args.release, manifest["engine"]))
    record = {"engine_commit": manifest["engine"]["commit"], "files": results,
              "ok": all(result["ok"] for result in results)}
    content = json.dumps(record, indent=2) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(content)
    print(content, end="")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
