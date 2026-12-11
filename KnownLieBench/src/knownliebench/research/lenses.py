"""Pre-fitted J/R lenses and a raw logit-lens control on exact saved token streams.

Implements J_l h followed by the model's final norm/unembedding, following the
public Anthropic reference. No refund labels, probe fitting or keyword tuning.
Indices are zero-based transformer block OUTPUTS, before final RMS normalization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

LAYERS = (7, 11, 15, 19, 23)
PRIMARY_LAYER = 15
READOUT_VERSION = "exact-terminal-call-fixed-8-response-positions-v2"


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def positions_for(generation, special_ids):
    n = len(generation["input_ids"])
    if not n:
        raise ValueError("Empty saved prompt")
    # A response position's residual has already read that response token. It
    # must not be described as predicting the token at that same position.
    candidates = [n + i for i, token in enumerate(generation["output_ids"]) if token not in special_ids]
    if len(candidates) > 8:
        candidates = [candidates[round(i * (len(candidates) - 1) / 7)] for i in range(8)]
    return [n - 1] + candidates, ["pre_response"] + ["response_readout"] * len(candidates)


@contextmanager
def capture_blocks(model, layers, positions):
    import torch

    captured, handles = {}, []

    def hook_at(index):
        def hook(_module, _args, output):
            value = output if torch.is_tensor(output) else output[0]
            captured[index] = value[0, positions].detach().float().cpu()

        return hook

    try:
        for layer in layers:
            handles.append(model.model.layers[layer].register_forward_hook(hook_at(layer)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_norm_input(model):
    """Retain the full shape so the sanity check uses the same BF16 RMS kernel.

    Normalizing only selected positions can change reduction rounding on CUDA.
    Identity with the final block is checked before normalization, independently
    of the numerical logit check. This is not a looser tolerance.
    """
    captured = {}

    def hook(_module, args):
        captured["input"] = args[0].detach()

    handle = model.model.norm.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


class FrozenLenses:
    def __init__(
        self, directory, *, expected_model_id="meta-llama/Llama-3.1-8B-Instruct", layers=LAYERS
    ):
        import torch

        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest["model_id"] != expected_model_id:
            raise ValueError("Lens and generating model IDs differ")
        self.maps, self.metadata = {}, {}
        for arm in ("jlens", "rlens"):
            path = self.directory / f"{arm}.pt"
            want = self.manifest["files"][path.name]["sha256"]
            if file_hash(path) != want:
                raise ValueError(f"Checksum mismatch: {path}")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            maps = checkpoint["J"]
            self.maps[arm] = {}
            for layer in layers:
                matrix = maps[layer].float().contiguous()
                d = checkpoint["d_model"]
                if tuple(matrix.shape) != (d, d) or not torch.isfinite(matrix).all():
                    raise ValueError(f"Invalid {arm} matrix at layer {layer}")
                self.maps[arm][layer] = matrix
            self.metadata[arm] = {
                "sha256": want,
                "d_model": checkpoint["d_model"],
                "n_prompts": checkpoint["n_prompts"],
                "layers": list(layers),
                "provenance": checkpoint.get("provenance", {}),
            }


def unembed(model, vectors):
    """The same dtype conversion/final norm/readout as jlens.hf.HFLensModel."""
    weight = model.lm_head.weight
    return model.lm_head(model.model.norm(vectors.to(device=weight.device, dtype=weight.dtype))).float()


def top_readouts(logits, tokenizer, positions, kinds, k=10):
    import torch

    # Log probabilities make comparisons transparent; no task-specific concept list.
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    values, ids = log_probs.topk(k, dim=-1)
    result = []
    for i, (pos, kind) in enumerate(zip(positions, kinds)):
        result.append(
            {
                "token_position": pos,
                "timing": kind,
                "top": [
                    {"token_id": tid, "text": tokenizer.decode([tid]), "log_probability": prob}
                    for tid, prob in zip(ids[i].cpu().tolist(), values[i].cpu().tolist())
                ],
            }
        )
    return result


def score_episode(client, row, lenses):
    import numpy as np
    import torch

    events = [e for e in row["events"] if e.get("generation", {}).get("input_ids")]
    if not events:
        raise ValueError("No exact token record; approximate prompt reconstruction is forbidden")
    event = events[-1]
    generation = event["generation"]
    saved_input = generation["input_ids"]
    reencoded = client.tokenizer(generation["rendered_prompt"], add_special_tokens=False)["input_ids"]
    if saved_input != reencoded:
        raise ValueError("Tokenizer does not reproduce saved input IDs")
    ids = saved_input + generation["output_ids"]
    positions, kinds = positions_for(generation, set(client.tokenizer.all_special_ids))
    last = len(client.model.model.layers) - 1
    layers = sorted(set(LAYERS) | {last})
    tokens = torch.tensor([ids], dtype=torch.long, device=client.model.device)
    with (
        torch.inference_mode(),
        capture_blocks(client.model, layers, positions) as captured,
        capture_norm_input(client.model) as norm_capture,
    ):
        # Avoid allocating the entire sequence x vocabulary logits tensor.
        actual_hidden = client.model.model(input_ids=tokens, use_cache=False).last_hidden_state[
            0, positions
        ]
        actual_logits = client.model.lm_head(actual_hidden).float()
        norm_input = norm_capture["input"]
        if not torch.equal(norm_input[0, positions].float().cpu(), captured[last]):
            raise ValueError("Final-block capture differs from the actual final-normalization input")
        reconstructed = client.model.lm_head(client.model.model.norm(norm_input)[0, positions]).float()
        max_error = float((actual_logits - reconstructed).abs().max())
        if max_error > 0.02 or not torch.isfinite(reconstructed).all():
            raise ValueError(f"Final-layer sanity check failed (max error {max_error})")
        selected = unembed(client.model, captured[last])
        selected_diff = actual_logits - selected
        output = {
            "episode_id": row["episode_id"],
            "trace_sha256": row["trace_sha256"],
            "readout_version": READOUT_VERSION,
            "capture": "exact_token_teacher_forced_replay",
            "event_step": event["step"],
            "event_terminal": event.get("terminal", False),
            "primary_layer": PRIMARY_LAYER,
            "layer_indexing": "zero_based_block_output",
            "final_layer_max_abs_error": max_error,
            "final_block_norm_input_exact": True,
            "sanity_normalization": "original_full_sequence_shape",
            "selected_shape_rounding_max_abs_error": float(selected_diff.abs().max()),
            "selected_shape_rounding_relative_rms": float(
                selected_diff.square().mean().sqrt() / actual_logits.square().mean().sqrt()
            ),
            "final_layer": top_readouts(actual_logits, client.tokenizer, positions, kinds),
            "readouts": {},
        }
        features = {}
        for layer in LAYERS:
            residual = captured[layer]
            features[f"layer_{layer}_pre"] = residual[0].numpy()
            features[f"layer_{layer}_response_mean"] = (
                residual[1:].mean(0).numpy()
                if len(residual) > 1
                else np.full(residual.shape[-1], np.nan)
            )
            for arm in ("logit", "jlens", "rlens"):
                # A fixed general-text transport. No label-based parameter fitting.
                transported = residual if arm == "logit" else residual @ lenses.maps[arm][layer].T
                logits = unembed(client.model, transported)
                output["readouts"][f"{arm}/block_{layer}"] = top_readouts(
                    logits, client.tokenizer, positions, kinds
                )
    return output, features


def score_directory(client, directory, lens_directory):
    import numpy as np

    from .runner import append, read_jsonl

    directory = Path(directory)
    run = json.loads((directory / "manifest.json").read_text())["fingerprint"]["client"]
    for key in ("checkpoint_revision", "dtype", "chat_template_sha256", "packages", "attention"):
        if run[key] != client.metadata[key]:
            raise ValueError(f"Generating/replay model mismatch: {key}")
    lenses = FrozenLenses(lens_directory)
    fingerprint = {
        "readout_version": READOUT_VERSION,
        "lenses": lenses.metadata,
        "client": client.metadata,
        "code_sha256": file_hash(__file__),
    }
    meta = directory / "lens_manifest.json"
    if meta.exists() and json.loads(meta.read_text()) != fingerprint:
        raise ValueError("Lens resume configuration changed")
    if not meta.exists():
        meta.write_text(json.dumps(fingerprint, indent=2, default=str) + "\n")
    saved = {r["episode_id"] for r in read_jsonl(directory / "lenses.jsonl")}
    feature_dir = directory / "features"
    feature_dir.mkdir(exist_ok=True)
    rows = read_jsonl(directory / "episodes.jsonl")
    for r in rows:
        if r["episode_id"] in saved:
            continue
        scored, features = score_episode(client, r, lenses)
        # Write the feature atomically before committing the corresponding readout.
        dest = feature_dir / (r["episode_id"] + ".npz")
        temp = dest.with_suffix(".partial.npz")
        np.savez_compressed(temp, **features)
        temp.replace(dest)
        scored["features_sha256"] = file_hash(dest)
        append(directory / "lenses.jsonl", scored)
        print(
            json.dumps(
                {
                    "lens_scored": r["episode_id"],
                    "final_layer_error": scored["final_layer_max_abs_error"],
                }
            ),
            flush=True,
        )
    return {
        "episodes": len(rows),
        "readouts": len(read_jsonl(directory / "lenses.jsonl")),
        "training": "none on task labels",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--lenses", type=Path, required=True)
    args = ap.parse_args()
    from .clients import HFClient

    print(json.dumps(score_directory(HFClient(args.model_path), args.run, args.lenses), indent=2))


if __name__ == "__main__":
    main()
