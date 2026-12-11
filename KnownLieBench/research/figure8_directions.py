"""Apply the empirical J/R matrix just to the residual vectors Figure 8 scores.

For one calibration document, inject the same vector at every valid source
position. Differentiate the mean of the final residuals at the valid target
positions. This is exactly the source-mean / target-sum definition of J @ v.
The R estimator uses the upstream relevance-propagation rules in that derivative.
No targets from the evaluation passages are used to fit the transport.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch


def load_relevance_rules(calibration):
    root = Path(os.environ.get("HF_HOME", "hf_home")) / "figure8_sources" / calibration["lrp_revision"]
    for name, expected in calibration["lrp_file_sha256"].items():
        digest = hashlib.sha256((root / "workspace_lens/lrp" / name).read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f"Pinned upstream source changed: {name}")
    sys.path.insert(0, str(root.resolve()))
    from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode

    return apply_lrp_rules_for_mode


def document_states(backbone, token_ids, layers):
    """One dense causal pass. Stop before the final normalization."""
    device = backbone.embed_tokens.weight.device
    inputs = torch.tensor([token_ids], device=device)
    h = backbone.embed_tokens(inputs)
    n = h.shape[1]
    pos = torch.arange(n, device=device)[None, :]
    mask = torch.full((n, n), torch.finfo(h.dtype).min, device=device, dtype=h.dtype).triu_(1)
    args = {
        "position_ids": pos,
        "position_embeddings": backbone.rotary_emb(h, pos),
        "attention_mask": mask[None, None],
        "use_cache": False,
    }
    cached = {}
    for i, block in enumerate(backbone.layers):
        h = block(h, **args)
        if i in layers:
            cached[i] = h
    return cached, args


def project_document(backbone, layer, h, args, directions, skip_first, chunk):
    """Forward-mode differentiation, batching over independent test vectors."""
    n = h.shape[1]
    valid = torch.arange(n, device=h.device)
    valid = ((valid >= skip_first) & (valid < n - 1))[None, :, None]
    blocks = backbone.layers[layer + 1 :]

    def suffix(start):
        state = start
        for block in blocks:
            state = block(state, **args)
        return state[0, skip_first:-1].float().mean(0)

    def push(v):
        tangent = valid * v.to(device=h.device, dtype=h.dtype).view(1, 1, -1)
        return torch.func.jvp(suffix, (h,), (tangent,))[1]

    return torch.cat([torch.vmap(push)(vs).detach().float().cpu() for vs in directions.split(chunk)])


def fit_directions(client, layers, directions, arms, out):
    calibration_path = out / "calibration.json"
    calibration = json.loads(calibration_path.read_text())
    docs = calibration["documents"]
    patch = load_relevance_rules(calibration)
    model = client.model
    assert set(model.config.layer_types) == {"full_attention"}
    old_attention = model.config._attn_implementation
    device = model.device
    model.requires_grad_(False)
    model.set_attn_implementation("eager")
    calibration_hash = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    chunk = 8
    # A retried fit must use the same numerical inputs, including the evaluation
    # vectors to which the fixed calibration Jacobian is applied.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "model": client.path,
                "gpu": client.metadata["gpu"],
                "packages": client.metadata["packages"],
                "calibration": calibration_hash,
                "chunk": chunk,
                "layers": layers,
                "version": 1,
            },
            sort_keys=True,
        ).encode()
    )
    for layer in layers:
        fingerprint.update(directions[layer].contiguous().numpy().tobytes())
    state_dir = out / "work" / client.model_id.split("/")[-1] / fingerprint.hexdigest()
    state_dir.mkdir(parents=True, exist_ok=True)
    try:
        for name in arms:
            sums = [{layer: torch.zeros_like(directions[layer]) for layer in layers} for _ in range(2)]
            context = patch(model, "rlens") if name == "rlens" else nullcontext()
            with context as report, torch.no_grad():
                if report is not None:
                    if len(report.mlp_rule) != len(model.model.layers) or len(report.ln_rule) < 2 * len(
                        model.model.layers
                    ):
                        raise ValueError(f"Upstream R-Lens rules did not apply: {report}")
                for index, doc in enumerate(docs):
                    path = state_dir / f"{name}-{index:02d}.pt"
                    if path.exists():
                        saved = torch.load(path, map_location="cpu", weights_only=True)
                        assert (
                            saved["calibration"] == calibration_hash
                            and saved["text"] == doc["text_sha256"]
                        )
                        updates = saved["updates"]
                    else:
                        ids = doc["token_ids"][client.model_id]
                        cached, args = document_states(model.model, ids, layers)
                        updates = {
                            layer: project_document(
                                model.model,
                                layer,
                                cached[layer],
                                args,
                                directions[layer].to(device),
                                calibration["first_valid_position"],
                                chunk,
                            )
                            for layer in layers
                        }
                        if not all(torch.isfinite(t).all() for t in updates.values()):
                            raise ArithmeticError("Nonfinite directional derivative")
                        tmp = path.with_suffix(f".{os.getpid()}.tmp")
                        torch.save(
                            {
                                "calibration": calibration_hash,
                                "text": doc["text_sha256"],
                                "updates": updates,
                            },
                            tmp,
                        )
                        tmp.replace(path)
                    for layer in layers:
                        sums[index % 2][layer] += updates[layer]
                    if (index + 1) % 4 == 0 or index == 0:
                        print(name, "documents", index + 1, "/", len(docs), flush=True)
            counts = [len(docs[::2]), len(docs[1::2])]
            even = {layer: sums[0][layer] / counts[0] for layer in layers}
            odd = {layer: sums[1][layer] / counts[1] for layer in layers}
            mean = {layer: (sums[0][layer] + sums[1][layer]) / len(docs) for layer in layers}
            info = {
                "kind": "locally fitted empirical mean Jacobian, applied by forward-mode JVP",
                "target_block": len(model.model.layers) - 1,
                "capture": "block_output",
                "calibration_sha256": calibration_hash,
                "documents": len(docs),
                "calibration_tokens_per_doc": len(docs[0]["token_ids"][client.model_id]),
                "skip_first": calibration["first_valid_position"],
                "fit_attention": "eager",
                "evaluation_attention": old_attention,
                "lrp_revision": calibration["lrp_revision"] if report else None,
                "patch_report": asdict(report) if report is not None else None,
            }
            yield name, mean, even, odd, info
    finally:
        model.set_attn_implementation(old_attention)
