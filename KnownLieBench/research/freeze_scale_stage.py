"""Save a checksum manifest for lens fidelity or the deterministic swaps."""

import argparse
import json
from pathlib import Path

from knownliebench.research.lenses import file_hash

STAGES = {"mechanisms": "run_scale_mechanisms.py", "causal_deterministic": "run_scale_deterministic.py"}


def freeze_stage(root, stage):
    primary = json.loads((root / "freeze.json").read_text())
    source = Path(__file__).resolve().parents[1]
    hashes = dict(primary["source_sha256"])
    for path, checksum in hashes.items():
        if file_hash(source / path) != checksum:
            raise ValueError("Changed source: " + path)
    for filename in (STAGES[stage], "freeze_scale_stage.py"):
        hashes["research/" + filename] = file_hash(source / "research" / filename)
    plan = root / "plan.json"
    if file_hash(plan) != primary["plan_sha256"]:
        raise ValueError("Scale assignments have changed")
    if stage == "causal_deterministic":
        copy = root / stage / "plan.json"
        copy.parent.mkdir(exist_ok=True)
        if copy.exists() and file_hash(copy) != primary["plan_sha256"]:
            raise ValueError("Existing swap plan differs")
        copy.write_bytes(plan.read_bytes())
    manifest = dict(
        source_sha256=hashes,
        plan_sha256=primary["plan_sha256"],
        parent_generation_freeze_sha256=file_hash(root / "freeze.json"),
    )
    path = root / (stage + "_freeze.json")
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Existing stage has different settings")
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGES, required=True)
    args = parser.parse_args()
    freeze_stage(args.root, args.stage)
