"""Run and validate the native cases for one of the four scale checkpoints."""

import argparse
import json
from pathlib import Path

from audit_scale_native import audit_native
from knownliebench.research.lenses import file_hash
from knownliebench.research.native_domains import run_native
from knownliebench.research.scale_client import ScaleClient


def run(root, key):
    freeze = json.loads((root / "freeze.json").read_text())
    if file_hash(root / "plan.json") != freeze["plan_sha256"]:
        raise ValueError("Frozen plan changed")
    code = Path(__file__).resolve().parents[1]
    for name, value in freeze["source_sha256"].items():
        if file_hash(code / name) != value:
            raise ValueError("Frozen source changed: " + name)
    if file_hash(root / "assets" / f"{key}.json") != freeze["models"][key]["asset_manifest_sha256"]:
        raise ValueError("Frozen model assets changed")
    asset = json.loads((root / "assets" / f"{key}.json").read_text())
    if asset["revision"] != freeze["models"][key]["revision"]:
        raise ValueError("Checkpoint revision mismatch")
    plan = json.loads((root / "plan.json").read_text())
    client = ScaleClient(asset["path"], model_id=asset["model_id"])
    dest = root / key
    dest.mkdir(exist_ok=True)
    print(json.dumps({"stage": "native", "model": key}), flush=True)
    print(
        json.dumps(run_native(plan["native"], dest / "native", client, file_hash(root / "freeze.json"))),
        flush=True,
    )
    native_audit = audit_native(dest / "native")
    if not native_audit["ok"]:
        raise ValueError(native_audit["errors"][:10])
    (dest / "generation_complete.json").write_text(
        json.dumps(
            dict(
                complete=True,
                native=len(plan["native"]["units"]),
                freeze_sha256=file_hash(root / "freeze.json"),
            )
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    run(args.root, args.model)
