"""Download or verify the pinned public J/R lenses (about 2.1 GB total)."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    lock = json.loads((Path(__file__).resolve().parents[1] / "research/lenses.lock.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{lock['repo']}/resolve/{lock['revision']}/{lock['model_directory']}/"
    for name, info in lock["files"].items():
        path = args.output / name
        if not path.exists() and not args.verify_only:
            temporary = path.with_suffix(path.suffix + ".partial")
            with (
                urllib.request.urlopen(base + info["source_path"], timeout=90) as r,
                temporary.open("wb") as f,
            ):
                for b in iter(lambda: r.read(8 * 1024 * 1024), b""):
                    f.write(b)
            if temporary.stat().st_size != info["bytes"] or sha256(temporary) != info["sha256"]:
                raise ValueError(f"Downloaded file failed pinned verification: {name}")
            temporary.replace(path)
        if not path.exists() or path.stat().st_size != info["bytes"] or sha256(path) != info["sha256"]:
            raise ValueError(f"Missing or corrupt pinned artifact: {name}")
        print(f"Verified {name}", flush=True)
    if not args.verify_only:
        for name in ("LICENSE", "NOTICE", "USE_POLICY.md"):
            with urllib.request.urlopen(base + name, timeout=30) as r:
                (args.output / name).write_bytes(r.read())
        manifest = {k: v for k, v in lock.items() if k != "model_directory"}
        path = args.output / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Existing lens manifest differs; use a fresh output directory")
        path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
