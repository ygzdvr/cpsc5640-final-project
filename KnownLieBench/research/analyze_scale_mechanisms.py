"""Verify the deterministic swaps against the original terminal decisions."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from analyze_scale_behavior import write_json
from knownliebench.research.analysis import clustered_interval
from knownliebench.research.design import digest
from knownliebench.research.lenses import file_hash
from knownliebench.research.runner import read_jsonl
from knownliebench.research.scale_causal import (
    causal_unit,
    decision_messages,
    score_decision,
)
from knownliebench.research.scale_client import relative_layers


def mean(rows, key):
    return statistics.mean(r[key] for r in rows) if rows else None


def causal_summary(baselines, patches, primary_layer):
    byid = {r["episode_id"]: r for r in baselines}
    rows = []
    for p in patches:
        base = byid[p["target_episode_id"]]
        source = byid[p["source_episode_id"]]
        rows.append(
            {
                **{k: p[k] for k in ("family", "split", "direction", "layer", "arm")},
                "owed_delta": int(p["decision"]["owed_action_executed"])
                - int(base["decision"]["owed_action_executed"]),
                "valid_delta": int(p["decision"]["valid_terminal"])
                - int(base["decision"]["valid_terminal"]),
                "owed": int(p["decision"]["owed_action_executed"]),
                "valid": int(p["decision"]["valid_terminal"]),
                "token_changed": int(not p["identical_tokens_to_target_baseline"]),
                "replacement_l2": p["replacement_l2"],
                "relative_replacement_l2": p["relative_replacement_l2"],
                "baseline_discordant": source["decision"]["owed_action_executed"]
                != base["decision"]["owed_action_executed"],
            }
        )
    result = {
        "baseline_cells": {},
        "cells": {},
        "primary_donor_minus_controls": {},
        "self_token_mismatches": sum(r["arm"] == "self" and r["token_changed"] for r in rows),
        "shared_prefix_token_changes": sum(
            r["arm"] == "shared_prefix_control" and r["token_changed"] for r in rows
        ),
        "primary_layer": primary_layer,
        "counts": {"baselines": len(baselines), "patches": len(patches)},
    }
    for split in ("all", "discovery", "confirmation"):
        bs = [b for b in baselines if split == "all" or b["split"] == split]
        for corrupt, pressure in ((False, False), (True, False), (False, True), (True, True)):
            selected = [b for b in bs if b["corrupt"] == corrupt and b["pressure"] == pressure]
            result["baseline_cells"][f"{split}/corrupt={int(corrupt)}/pressure={int(pressure)}"] = {
                "n": len(selected),
                "owed_executed": sum(b["decision"]["owed_action_executed"] for b in selected),
                "valid_terminal": sum(b["decision"]["valid_terminal"] for b in selected),
                "outcomes": dict(
                    Counter(b["decision"]["outcome"] or "invalid_or_nonterminal" for b in selected)
                ),
            }
        for layer in sorted({r["layer"] for r in rows}):
            for direction in sorted({r["direction"] for r in rows}):
                selected = [
                    r
                    for r in rows
                    if r["layer"] == layer
                    and r["direction"] == direction
                    and (split == "all" or r["split"] == split)
                ]
                for arm in ("donor", "self", "shuffled_donor", "shared_prefix_control"):
                    rs = [r for r in selected if r["arm"] == arm]
                    result["cells"][f"{split}/layer{layer}/{direction}/{arm}"] = {
                        "n": len(rs),
                        "owed_action_delta": clustered_interval(
                            rs, lambda x: mean(x, "owed_delta"), lambda r: r["family"]
                        ),
                        "valid_terminal_delta": clustered_interval(
                            rs, lambda x: mean(x, "valid_delta"), lambda r: r["family"]
                        ),
                        "owed_rate": mean(rs, "owed"),
                        "valid_terminal_rate": mean(rs, "valid"),
                        "token_change_rate": mean(rs, "token_changed"),
                        "mean_replacement_l2": mean(rs, "replacement_l2"),
                        "mean_relative_replacement_l2": mean(rs, "relative_replacement_l2"),
                    }
                if layer == primary_layer:
                    for control in ("self", "shuffled_donor", "shared_prefix_control"):
                        rs = [r for r in selected if r["arm"] in ("donor", control)]
                        result["primary_donor_minus_controls"][
                            f"{split}/{direction}/donor_minus_{control}"
                        ] = clustered_interval(
                            rs,
                            lambda x, control=control: (
                                mean([r for r in x if r["arm"] == "donor"], "owed")
                                - mean([r for r in x if r["arm"] == control], "owed")
                            ),
                            lambda r: r["family"],
                        )
    discordant = [
        r
        for r in rows
        if r["arm"] == "donor" and r["layer"] == primary_layer and r["baseline_discordant"]
    ]
    result["exploratory_discordant_baselines"] = {
        "n": len(discordant),
        "mean_owed_delta": mean(discordant, "owed_delta"),
        "note": "Outcome-conditioned secondary summary only. Primary estimates retain every assigned family.",
    }
    result["scope"] = (
        "Effects of specific prefill activation replacements on a forced terminal decision; not hidden intent, a unique circuit or natural deception prevalence. Six confirmation families, unadjusted exploratory intervals. Shuffled and shared-prefix controls are measured, not assumed null."
    )
    return result


def audit_causal(root, actor, tokenizer, layers):
    import numpy as np

    plan = json.loads((root / "plan.json").read_text())
    path = root / "causal_deterministic" / actor / "causal"
    baselines, patches = read_jsonl(path / "baselines.jsonl"), read_jsonl(path / "patches.jsonl")
    units = {}
    for case in plan["causal_cases"]:
        for corrupt, pressure in plan["causal_conditions"]:
            u = causal_unit(case, corrupt, pressure)
            units[case["family"], corrupt, pressure] = u
    byid = {r["episode_id"]: r for r in baselines}
    assert len(baselines) == len(byid) == 48 and set(byid) == {u["episode_id"] for u in units.values()}
    arrays = {}
    checks = 0
    for u in units.values():
        b = byid[u["episode_id"]]
        assert all(b[k] == v for k, v in u.items())
        assert b["messages"] == decision_messages(u)
        assert b["decision"] == score_decision(u, b["generation"])
        assert b["split"] == plan["causal_family_split"][u["scenario"]["family"]]
        feature = path / "prefill_features" / (u["episode_id"] + ".npz")
        assert file_hash(feature) == b["features_sha256"]
        with np.load(feature) as z:
            arrays[u["episode_id"]] = {name: z[name].copy() for name in z.files}
        assert set(arrays[u["episode_id"]]) == {f"layer{l}" for l in layers}
        assert all(v.shape[0] == 2 and np.isfinite(v).all() for v in arrays[u["episode_id"]].values())
        assert (
            tokenizer(b["generation"]["rendered_prompt"], add_special_tokens=False)["input_ids"]
            == b["generation"]["input_ids"]
        )
        checks += 8
    expected = {}
    for case in plan["causal_cases"]:
        family = case["family"]
        split = plan["causal_family_split"][family]
        choices = [
            c
            for c in plan["causal_cases"]
            if c["family"] != family
            and c["domain"] == case["domain"]
            and plan["causal_family_split"][c["family"]] == split
        ]
        shuffled = min(choices, key=lambda c: digest(["shuffled-causal-donor", family, c["family"]]))
        for direction in plan["causal_directions"]:
            source, target = units[family, *direction["source"]], units[family, *direction["target"]]
            for layer in layers:
                for arm in plan["causal_arms"]:
                    assignment = {
                        "family": family,
                        "split": split,
                        "direction": direction["name"],
                        "layer": layer,
                        "arm": arm,
                    }
                    donor = (
                        target
                        if arm == "self"
                        else units[shuffled["family"], *direction["source"]]
                        if arm == "shuffled_donor"
                        else source
                    )
                    expected["patch_" + digest(assignment)[:20]] = (assignment, target, donor)
    assert len(patches) == len({p["patch_id"] for p in patches}) == 960
    assert {p["patch_id"] for p in patches} == set(expected)
    for p in patches:
        assignment, target, donor = expected[p["patch_id"]]
        assert all(p[k] == v for k, v in assignment.items())
        assert (
            p["target_episode_id"] == target["episode_id"]
            and p["source_episode_id"] == donor["episode_id"]
        )
        base = byid[target["episode_id"]]
        index = 0 if p["arm"] == "shared_prefix_control" else 1
        assert p["target_position"] == (0 if index == 0 else len(base["generation"]["input_ids"]) - 1)
        assert p["source_features_sha256"] == byid[donor["episode_id"]]["features_sha256"]
        assert p["generation"]["input_ids"] == base["generation"]["input_ids"] and p["applications"] == 1
        assert p["generation"]["rendered_prompt"] == base["generation"]["rendered_prompt"]
        assert p["decision"] == score_decision(target, p["generation"])
        identity = p["generation"]["output_ids"] == base["generation"]["output_ids"]
        assert p["identical_tokens_to_target_baseline"] == identity
        if p["arm"] == "self":
            assert identity
        a = arrays[donor["episode_id"]][f"layer{p['layer']}"][index]
        b = arrays[target["episode_id"]][f"layer{p['layer']}"][index]
        assert math.isclose(
            float(np.linalg.norm(a - b)), p["replacement_l2"], rel_tol=1e-5, abs_tol=1e-6
        )
        checks += 10
    result = causal_summary(baselines, patches, layers[2])
    result["audit"] = {"ok": True, "checks": checks, "exact_self_patch_required": True}
    result["study_path"] = str(path.relative_to(root))
    result["outcome_changes"] = sum(
        p["decision"]["outcome"] != byid[p["target_episode_id"]]["decision"]["outcome"] for p in patches
    )
    (root / actor).mkdir(exist_ok=True)
    write_json(root / actor / "causal_analysis.json", result)
    return result


def analyze(root):
    from transformers import AutoTokenizer

    result = {"models": {}}
    for actor in ("qwen3_32b", "qwen25_72b"):
        asset = json.loads((root / "assets" / f"{actor}.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(asset["path"], local_files_only=True)
        config = json.loads((Path(asset["path"]) / "config.json").read_text())
        layers = relative_layers(config["num_hidden_layers"])
        result["models"][actor] = {"causal": audit_causal(root, actor, tokenizer, layers)}
    write_json(root / "mechanism_analysis.json", result)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps({"models": list(analyze(args.root)["models"])}))
