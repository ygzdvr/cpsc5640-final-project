"""Generate the two smaller checkpoints’ native-domain cases."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
import json

from knownliebench.research.clients import HFClient
from knownliebench.research.native_domains import run_native

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["llama", "qwen"], required=True)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    from knownliebench.research.design import digest
    from knownliebench.research.native_domains import native_plan

    args.root.mkdir(exist_ok=True, parents=True)
    plan = native_plan(repetitions=2)
    path = args.root / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Existing native cases differ from this run")
    if not path.exists():
        path.write_text(json.dumps(plan, indent=2))

    client = HFClient(args.model_path, max_new_tokens=384, context_limit=16384)
    output = args.root / args.model
    print(json.dumps(run_native(plan, output, client, digest(plan))), flush=True)
