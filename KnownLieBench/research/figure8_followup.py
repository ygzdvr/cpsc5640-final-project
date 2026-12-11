"""Measure additional model-specific Figure 8 curves on its original 16 passages."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from knownliebench.research.lenses import capture_blocks, file_hash, unembed
from knownliebench.research.scale_challenge import GENERIC_PREFIXES
from knownliebench.research.scale_client import ScaleClient, relative_layers
from knownliebench.research.scale_whitebox import ScaleLenses, distribution_metrics

PUBLISHED = {
    "repo": "stdlogits/rs-lenses",
    "revision": "63cb8699eb57c891c74221fccd31c85887287e70",
    "file": "qwen3-8b/r-lens/lens.pt",
    "sha256": "5eaa4d56e10d0c535b5170d5aaaa1174fb8dedf0fddb2f9821cec0aa1050fae1",
}


def save_json(path, data):
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


@torch.no_grad()
def evaluation_inputs(client, archived, layers):
    """Keep the original tokenizer, positions, BF16 output and prefix weighting."""
    rows = [json.loads(s) for s in archived.read_text().splitlines()]
    rows.sort(key=lambda r: r["prefix_index"])
    assert [r["prefix_index"] for r in rows] == list(range(len(GENERIC_PREFIXES)))
    vectors = {layer: [] for layer in layers}
    targets, items = [], []
    for row, text in zip(rows, GENERIC_PREFIXES, strict=True):
        ids = client.tokenizer(text, add_special_tokens=False)["input_ids"]
        assert text == row["prefix"] and ids == row["input_ids"]
        positions = sorted({len(ids) // 2, len(ids) - 1})
        inputs = torch.tensor([ids], device=client.model.device)
        with capture_blocks(client.model, layers, positions) as values:
            output = client.model.model(input_ids=inputs, use_cache=False).last_hidden_state
            targets.append(client.model.lm_head(output[0, positions]).float().cpu())
        for layer in layers:
            vectors[layer].append(values[layer])
        items.append({"index": row["prefix_index"], "token_ids": ids, "positions": positions})
    return {layer: torch.cat(v) for layer, v in vectors.items()}, targets, rows, items


@torch.no_grad()
def scores(model, vectors, targets):
    result = {}
    for layer, values in vectors.items():
        kls, tops = [], []
        for h, reference in zip(values.split(2), targets, strict=True):
            pred = unembed(model, h)
            metric = distribution_metrics(pred, reference.to(pred.device))
            kls.append(metric["kl_target_to_lens"])
            tops.append(metric["top1_agreement"])
        result[str(layer)] = {
            "kl_per_position": kls,
            "mean_kl": sum(sum(x) / len(x) for x in kls) / len(kls),
            "top1_per_position": tops,
        }
    return result


def published_readout(client, layers, directions, cache):
    from huggingface_hub import hf_hub_download

    spec = PUBLISHED
    file = hf_hub_download(
        spec["repo"],
        spec["file"],
        revision=spec["revision"],
        cache_dir=str(cache),
        local_files_only=True,
    )
    if file_hash(file) != spec["sha256"]:
        raise ValueError("Unexpected checksum for published R-Lens.")
    checkpoint = torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    info = checkpoint["provenance"]
    assert info["model_id"] == client.model_id
    assert checkpoint["d_model"] == client.model.config.hidden_size
    assert info["target_layer"] == len(client.model.model.layers) - 1
    assert json.loads(info["config_json"])["estimator"] == "relp"
    transported = {}
    for layer in layers:
        mat = checkpoint["J"][layer]
        assert mat.shape == (checkpoint["d_model"],) * 2 and torch.isfinite(mat).all()
        transported[layer] = torch.cat([v @ mat.float().T for v in directions[layer].split(2)])
    return transported, {**spec, "checkpoint_provenance": info}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["qwen3_8b", "qwen3_32b", "qwen25_72b"], required=True)
    p.add_argument("--archive", type=Path, default=Path("research_outputs/v5_scale"))
    p.add_argument("--out", type=Path, default=Path("research_outputs/figure8_lens_followup"))
    p.add_argument("--cache", type=Path, default=Path("hf_home/hub"))
    p.add_argument(
        "--paired-j",
        action="store_true",
        help="Score the original published J on the same hardware used for the new R curve.",
    )
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    asset = json.loads((args.archive / "assets" / f"{args.model}.json").read_text())
    client = ScaleClient(asset["path"], model_id=asset["model_id"])
    layers = relative_layers(len(client.model.model.layers))
    stored = args.archive / args.model / "challenge/generic_fidelity.jsonl"
    vectors, targets, rows, items = evaluation_inputs(client, stored, layers)
    raw = scores(client.model, vectors, targets)
    discrepancies = []
    for layer in layers:
        for row, fresh in zip(rows, raw[str(layer)]["kl_per_position"], strict=True):
            old = row["readouts"]["fidelity"][f"logit/block_{layer}"]["to_final"]["kl_target_to_lens"]
            discrepancies.extend(abs(a - b) for a, b in zip(fresh, old, strict=True))
    record = {
        "model_id": asset["model_id"],
        "revision": asset["revision"],
        "hardware": client.metadata["gpu"],
        "packages": client.metadata["packages"],
        "archived_inputs_sha256": file_hash(stored),
        "layers": layers,
        "items": items,
        "raw_replay": raw,
        "max_raw_kl_difference": max(discrepancies),
        "mean_raw_kl_difference": sum(discrepancies) / len(discrepancies),
    }
    print("Maximum difference from archived raw scores:", max(discrepancies), flush=True)
    if args.paired_j:
        if args.model not in {"qwen3_8b", "qwen3_32b"}:
            raise ValueError("The original experiment supplied J files for the Qwen3 models only.")
        lenses = ScaleLenses(asset, client.model)
        matrices = lenses.maps["jlens"]
        transported = {
            layer: torch.cat([v @ matrices[layer].T for v in vectors[layer].split(2)])
            for layer in layers
        }
        record["jlens"] = {
            "source": asset["lenses"]["jlens"],
            "scores": scores(client.model, transported, targets),
        }
        save_json(args.out / f"{args.model}_paired_j.json", record)
        return
    if args.model == "qwen3_8b":
        h, info = published_readout(client, layers, vectors, args.cache)
        record["rlens"] = {"source": info, "scores": scores(client.model, h, targets)}
    else:
        from figure8_directions import fit_directions

        arms = ["rlens"] if args.model == "qwen3_32b" else ["jlens", "rlens"]
        for name, mean, even, odd, info in fit_directions(client, layers, vectors, arms, args.out):
            record[name] = {
                "source": info,
                "scores": scores(client.model, mean, targets),
                "even_half": scores(client.model, even, targets),
                "odd_half": scores(client.model, odd, targets),
            }
    save_json(args.out / f"{args.model}.json", record)
    for arm in ("jlens", "rlens"):
        if arm in record:
            print(arm, [round(record[arm]["scores"][str(i)]["mean_kl"], 4) for i in layers])


if __name__ == "__main__":
    main()
