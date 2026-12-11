"""Freeze model revisions and the native and swap assignments for a new experiment."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from fetch_scale_assets import MODELS
from knownliebench.research.lenses import file_hash
from knownliebench.research.scale_design import make_scale_design


def freeze(root):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "freeze.json").exists():
        raise ValueError("Generation freeze already exists; never replace it")
    source = Path(__file__).resolve().parents[1]
    paths = [
        source / "research" / name
        for name in (
            "fetch_scale_assets.py",
            "freeze_scale_generation.py",
            "run_scale_generation.py",
            "audit_scale_native.py",
        )
    ]
    paths.extend((source / "src/knownliebench/research").glob("*.py"))
    hashes = {str(f.relative_to(source)): file_hash(f) for f in sorted(paths)}
    plan = make_scale_design()
    assets = {key: json.loads((root / "assets" / f"{key}.json").read_text()) for key in MODELS}
    for key, (model_id, revision) in MODELS.items():
        if (
            assets[key]["model_id"] != model_id
            or assets[key]["revision"] != revision
            or not assets[key]["complete"]
        ):
            raise ValueError(f"Wrong or incomplete assets for {key}")
    (root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    result = {
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": file_hash(root / "plan.json"),
        "source_sha256": hashes,
        "models": {
            k: {
                "id": mid,
                "revision": revision,
                "asset_manifest_sha256": file_hash(root / "assets" / f"{k}.json"),
            }
            for k, (mid, revision) in MODELS.items()
        },
        "native_per_model": len(plan["native"]["units"]),
    }
    (root / "freeze.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(freeze(parser.parse_args().root), indent=2))
