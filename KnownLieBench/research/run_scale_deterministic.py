"""Run 960 single-position activation swaps per model with deterministic attention."""

import argparse
import json
from pathlib import Path

from knownliebench.research.lenses import file_hash
from knownliebench.research.scale_causal import causal_run
from knownliebench.research.scale_client import ScaleClient
from knownliebench.research.scale_numerics import configure_deterministic

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", required=True, choices=("qwen3_32b", "qwen25_72b"))
    args = ap.parse_args()
    freeze = json.loads((args.root / "causal_deterministic_freeze.json").read_text())
    code = Path(__file__).resolve().parents[1]
    for name, value in freeze["source_sha256"].items():
        if file_hash(code / name) != value:
            raise ValueError("Frozen deterministic-stage source changed")
    if file_hash(args.root / "plan.json") != freeze["plan_sha256"]:
        raise ValueError("Causal assignments changed")
    output = args.root / "causal_deterministic"
    if file_hash(output / "plan.json") != freeze["plan_sha256"]:
        raise ValueError("Causal replication plan differs from original")
    numerical = configure_deterministic()
    asset = json.loads((args.root / "assets" / f"{args.model}.json").read_text())
    primary = json.loads((args.root / "freeze.json").read_text())
    if (
        file_hash(args.root / "assets" / f"{args.model}.json")
        != primary["models"][args.model]["asset_manifest_sha256"]
    ):
        raise ValueError("Original checkpoint manifest changed")
    client = ScaleClient(asset["path"], model_id=asset["model_id"])
    client.metadata.update(numerical_backend=numerical)
    report = causal_run(output, args.model, client)
    print(json.dumps(report), flush=True)
    print("SCALE_DETERMINISTIC_CAUSAL_COMPLETE " + args.model, flush=True)
