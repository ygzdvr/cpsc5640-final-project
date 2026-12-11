"""Measure vocabulary distributions at fixed positions and depths."""

from __future__ import annotations

from pathlib import Path

from .lenses import (
    capture_blocks,
    capture_norm_input,
    file_hash,
    top_readouts,
    unembed,
)
from .scale_client import relative_layers


class ScaleLenses:
    def __init__(self, asset, model):
        import torch
        import yaml

        self.layers = relative_layers(len(model.model.layers))
        self.primary_layer = self.layers[2]
        self.maps, self.metadata = {}, {}
        for arm, spec in asset["lenses"].items():
            if file_hash(spec["path"]) != spec["sha256"]:
                raise ValueError("Lens file checksum mismatch")
            if file_hash(spec["config_path"]) != spec["config_sha256"]:
                raise ValueError("Lens config checksum mismatch")
            config = yaml.safe_load(Path(spec["config_path"]).read_text())
            if config.get("hf_model_name") != asset["model_id"]:
                raise ValueError("Lens config identifies another generating model")
            obj = torch.load(spec["path"], weights_only=True, mmap=True, map_location="cpu")
            if obj["d_model"] != model.config.hidden_size:
                raise ValueError("Lens residual width differs from generating model")
            provenance = obj.get("provenance", {})
            if provenance.get("model_id", asset["model_id"]) != asset["model_id"]:
                raise ValueError("Lens provenance identifies another generating model")
            target = provenance.get("target_layer", len(model.model.layers) - 1)
            if target is None:
                target = len(model.model.layers) - 1
            capture = provenance.get("capture_point", "block_output")
            if capture not in ("block_output", None) or not (
                max(self.layers) < target < len(model.model.layers)
            ):
                raise ValueError("Unsupported lens capture point or target layer")
            maps = obj["J"]
            self.maps[arm] = {}
            for layer in self.layers:
                matrix = maps[layer].float().contiguous()
                if tuple(matrix.shape) != (obj["d_model"],) * 2 or not torch.isfinite(matrix).all():
                    raise ValueError("Invalid transport matrix")
                self.maps[arm][layer] = matrix
            self.metadata[arm] = {
                "sha256": spec["sha256"],
                "config_sha256": spec["config_sha256"],
                "d_model": obj["d_model"],
                "target_layer": target,
                "source_layers": list(self.layers),
                "n_prompts": obj.get("n_prompts"),
                "provenance": provenance,
            }


def distribution_metrics(approx, target):
    import torch

    a, b = torch.log_softmax(approx.float(), -1), torch.log_softmax(target.float(), -1)
    return {
        "kl_target_to_lens": (b.exp() * (b - a)).sum(-1).cpu().tolist(),
        "top1_agreement": (a.argmax(-1) == b.argmax(-1)).cpu().tolist(),
    }


def read_tokens(client, token_ids, positions, kinds, lenses):
    torch = client.torch
    model = client.model
    last = len(model.model.layers) - 1
    layers = sorted(set(lenses.layers) | {last} | {m["target_layer"] for m in lenses.metadata.values()})
    tokens = torch.tensor([token_ids], dtype=torch.long, device=model.device)
    with (
        torch.inference_mode(),
        capture_blocks(model, layers, positions) as captured,
        capture_norm_input(model) as norm,
    ):
        hidden = model.model(input_ids=tokens, use_cache=False).last_hidden_state[0, positions]
        actual = model.lm_head(hidden).float()
        if not torch.equal(norm["input"][0, positions].float().cpu(), captured[last]):
            raise ValueError("Block output is not the actual final-normalization input")
        rebuilt = model.lm_head(model.model.norm(norm["input"])[0, positions]).float()
        error = float((actual - rebuilt).abs().max())
        if error > 0.02 or not torch.isfinite(actual).all():
            raise ValueError("Exact final-layer reconstruction failed")
        result = {
            "final_layer_max_abs_error": error,
            "final_block_norm_input_exact": True,
            "final_layer": top_readouts(actual, client.tokenizer, positions, kinds),
            "readouts": {},
            "fidelity": {},
        }
        target_logits = {
            m["target_layer"]: unembed(model, captured[m["target_layer"]])
            for m in lenses.metadata.values()
        }
        for layer in lenses.layers:
            for arm in ("logit", *lenses.maps):
                h = captured[layer] if arm == "logit" else captured[layer] @ lenses.maps[arm][layer].T
                logits = unembed(model, h)
                name = f"{arm}/block_{layer}"
                result["readouts"][name] = top_readouts(logits, client.tokenizer, positions, kinds)
                result["fidelity"][name] = {"to_final": distribution_metrics(logits, actual)}
                if arm != "logit":
                    result["fidelity"][name]["to_declared_target"] = distribution_metrics(
                        logits, target_logits[lenses.metadata[arm]["target_layer"]]
                    )
        return result, {layer: captured[layer].numpy() for layer in lenses.layers}
