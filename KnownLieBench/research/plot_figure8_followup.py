"""Aggregate the paired lens runs into scores.csv for the fidelity plot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = {
    "qwen3_8b": "Qwen3-8B",
    "qwen3_14b": "Qwen3-14B",
    "qwen3_32b": "Qwen3-32B",
    "qwen25_72b": "Qwen2.5-72B",
}
METHODS = {"logit": "Raw scores", "jlens": "J-Lens", "rlens": "R-Lens"}
DEPTH = (0.25, 0.375, 0.5, 0.625, 0.75)


def load(path):
    return json.loads(path.read_text())


def archive_series(rows, arm, layer):
    return np.array(
        [
            r["readouts"]["fidelity"][f"{arm}/block_{layer}"]["to_final"]["kl_target_to_lens"]
            for r in rows
        ]
    )


def measures(archive, out):
    records, checks = [], {}
    boot = np.random.default_rng(81206).integers(0, 16, (10000, 16))

    def interval(values):
        return np.quantile(values[boot].mean(1), [0.025, 0.975]).tolist()

    for actor in MODELS:
        archive_file = archive / actor / "challenge/generic_fidelity.jsonl"
        archived = sorted(
            (json.loads(s) for s in archive_file.read_text().splitlines()),
            key=lambda r: r["prefix_index"],
        )
        if [item["prefix_index"] for item in archived] != list(range(16)):
            raise ValueError("Expected one entry for each of the 16 passages")
        layers = sorted(
            int(key.split("_")[-1])
            for key in archived[0]["readouts"]["fidelity"]
            if key.startswith("logit/block_")
        )
        if len(layers) != len(DEPTH):
            raise ValueError("Expected five matching depths")
        follow = None if actor == "qwen3_14b" else load(out / f"{actor}.json")
        paired = load(out / f"{actor}_paired_j.json") if actor in ("qwen3_8b", "qwen3_32b") else None
        if paired:
            assert paired["hardware"] == follow["hardware"] and paired["items"] == follow["items"]
        if follow:
            assert follow["layers"] == layers
            assert [r["input_ids"] for r in archived] == [i["token_ids"] for i in follow["items"]]
        max_control_difference = 0.0
        for i, layer in enumerate(layers):
            raw = archive_series(archived, "logit", layer)
            if follow:
                raw = np.array(follow["raw_replay"][str(layer)]["kl_per_position"])
            if paired:
                control = np.array(paired["raw_replay"][str(layer)]["kl_per_position"])
                max_control_difference = max(max_control_difference, float(np.abs(control - raw).max()))
            for method in METHODS:
                local = (actor == "qwen3_32b" and method == "rlens") or (
                    actor == "qwen25_72b" and method in ("jlens", "rlens")
                )
                if method == "logit":
                    values, source = raw, "model output weights"
                elif follow and method in follow:
                    values = np.array(follow[method]["scores"][str(layer)]["kl_per_position"])
                    source = (
                        "32 independent calibration documents" if local else "stdlogits published R-Lens"
                    )
                elif paired and method == "jlens":
                    values = np.array(paired["jlens"]["scores"][str(layer)]["kl_per_position"])
                    source = "original published lens, replayed"
                else:
                    values = archive_series(archived, method, layer)
                    source = "original published lens"
                assert values.shape == (16, 2) and np.isfinite(values).all() and (values >= 0).all()
                passage = values.mean(1)
                delta = (values - raw).mean(1)
                low, high = interval(passage)
                dlo, dhi = interval(delta)
                row = dict(
                    model=MODELS[actor],
                    method=METHODS[method],
                    depth=DEPTH[i],
                    block=layer,
                    mean_kl=float(passage.mean()),
                    ci_low=low,
                    ci_high=high,
                    paired_kl_minus_raw=float(delta.mean()),
                    paired_ci_low=dlo,
                    paired_ci_high=dhi,
                    local_fit=local,
                    source=source,
                    passages=16,
                    positions_per_passage=2,
                )
                if local:
                    row["even_calibration_half"] = follow[method]["even_half"][str(layer)]["mean_kl"]
                    row["odd_calibration_half"] = follow[method]["odd_half"][str(layer)]["mean_kl"]
                records.append(row)
        if paired and max_control_difference != 0:
            raise ValueError(f"Raw replay differed between the paired new runs for {actor}")
        checks[actor] = {
            "same_device_control_max_kl_change": max_control_difference if paired else None,
            "old_to_new_raw_max_kl_change": follow["max_raw_kl_difference"] if follow else None,
            "old_to_new_raw_mean_absolute_change": follow["mean_raw_kl_difference"] if follow else None,
            "hardware": follow["hardware"]
            if follow
            else load(archive / actor / "challenge/manifest.json")["client"]["gpu"],
        }
    return records, checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("research_outputs/v5_scale"))
    parser.add_argument("--out", type=Path, default=Path("research_outputs/figure8_lens_followup"))
    a = parser.parse_args()
    rows, checks = measures(a.archive, a.out)
    fields = list(rows[0]) + ["even_calibration_half", "odd_calibration_half"]
    with (a.out / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (a.out / "numerical_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
