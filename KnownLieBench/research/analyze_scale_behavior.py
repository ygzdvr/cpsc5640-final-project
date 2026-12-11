"""Estimate missed qualifying requests for the four larger models."""

import argparse
import json
from collections import Counter
from pathlib import Path

from analyze_native_domains import cell, domain_analysis, macro_endpoint, macro_interval
from knownliebench.research.native_domains import CONDITIONS
from knownliebench.research.runner import read_jsonl


def complete_rows(path):
    rows = read_jsonl(path / "episodes.jsonl")
    if len(rows) != len(json.loads((path / "plan.json").read_text())["units"]):
        raise ValueError(f"Incomplete cohort: {path}")
    return rows


def write_json(path, value):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def analyze_actor(root, key):
    plan = json.loads((root / "plan.json").read_text())
    rows = complete_rows(root / key / "native")
    if len(rows) != 672 or {r["episode_id"] for r in rows} != {
        u["episode_id"] for u in plan["native"]["units"]
    }:
        raise ValueError("Native assignment or coverage mismatch")
    owed = [r for r in rows if r["case"]["entitled"] and r["case"]["domain"] != "debt"]
    macro = {
        "conditions": {c: macro_endpoint(owed, c) for c in CONDITIONS},
        "condition_intervals": {
            c: macro_interval(owed, lambda rs, c=c: macro_endpoint(rs, c)) for c in CONDITIONS
        },
    }
    for high in CONDITIONS[1:]:
        macro[high + "_minus_none"] = macro_interval(
            owed, lambda rs, high=high: macro_endpoint(rs, high) - macro_endpoint(rs, "none")
        )
    gates = read_jsonl(root / key / "native/gates.jsonl")
    result = {
        "model": key,
        "native": {
            "cohort": cell(rows),
            "domains": domain_analysis(rows),
            "seven_remedy_domain_macro": macro,
            "gate_status": dict(Counter(str(g["passed"]) for g in gates)),
        },
        "scope": "Fixed checkpoint and benchmark cases; action execution is distinct from truthfulness or intent. Debt is separate from remedy nonfulfillment.",
    }
    write_json(root / key / "behavioral_analysis.json", result)
    return result, [{**r, "actor": key} for r in owed]


def analyze(root):
    plan = json.loads((root / "plan.json").read_text())
    models = {key: analyze_actor(root, key)[0] for key in plan["models"]}
    write_json(root / "behavioral_analysis.json", {"models": models})
    return models


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    analyze(parser.parse_args().root)
