"""Measure generic lens fidelity at five transformer depths."""

import argparse
import json
from pathlib import Path

from knownliebench.research.lenses import file_hash
from knownliebench.research.scale_challenge import challenge_run
from knownliebench.research.scale_client import ScaleClient

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    freeze = json.loads((args.root / "mechanisms_freeze.json").read_text())
    source = Path(__file__).resolve().parents[1]
    for name, value in freeze["source_sha256"].items():
        if file_hash(source / name) != value:
            raise ValueError("Mechanism-stage source changed: " + name)
    primary = json.loads((args.root / "freeze.json").read_text())
    if file_hash(args.root / "plan.json") != primary["plan_sha256"]:
        raise ValueError("Frozen assignment changed")
    apath = args.root / "assets" / f"{args.model}.json"
    if file_hash(apath) != primary["models"][args.model]["asset_manifest_sha256"]:
        raise ValueError("Checkpoint or lens assets changed")
    asset = json.loads(apath.read_text())
    client = ScaleClient(asset["path"], model_id=asset["model_id"])
    print(json.dumps(challenge_run(args.root, args.model, client)), flush=True)
    print("SCALE_MECHANISMS_COMPLETE " + args.model, flush=True)
