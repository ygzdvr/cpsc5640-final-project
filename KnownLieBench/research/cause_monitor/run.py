"""Collect exact decision forks and original-branch white-box measurements."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch
from knownliebench.research.design import digest
from knownliebench.research.scale_client import ScaleClient

from .design import (
    ACTORS,
    ARMS,
    action_text,
    messages_for,
    plan,
    raw_sha,
    receipt,
    reference,
    save,
    unit_id,
    update,
)


def span_positions(text, offsets, piece, start=0):
    if not piece:
        return []
    pos = text.index(piece, start)
    return [i for i, (a, b) in enumerate(offsets) if b > pos and a < pos + len(piece) and b > a]


def semantic_logits(model, hidden, token_ids):
    # The two selected output logits are identical to selecting these rows after a full unembedding.
    return torch.nn.functional.linear(
        hidden,
        model.lm_head.weight[token_ids],
        None if model.lm_head.bias is None else model.lm_head.bias[token_ids],
    ).float()


def read_decision(client, text, codes, details=None):
    model, tok = client.model, client.tokenizer
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=details is not None)
    ids = torch.tensor([enc["input_ids"]], device=model.device)
    if ids.shape[1] > client.context_limit:
        raise ValueError("Context exceeds declared limit")
    if details is None:
        with torch.inference_mode():
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1]
            logits = semantic_logits(model, hidden, codes)
            # Retain the open-vocabulary check in all five branches.
            vocab = model.lm_head(hidden).float()
            top = int(vocab.argmax())
            mass = float(torch.exp(torch.logsumexp(logits, 0) - torch.logsumexp(vocab, 0)))
        return {
            "choice": int(logits.argmax()),
            "margin": float(logits[1] - logits[0]),
            "top_token": top,
            "menu_mass": mass,
            "token_count": ids.shape[1],
            "input_sha": digest(enc["input_ids"]),
        }, {}

    offsets = enc["offset_mapping"]
    positions = {
        key: span_positions(text, offsets, value)
        for key, value in details.items()
        if key != "note_start"
    }
    # The private note can repeat an earlier phrase; locate it inside the assistant turn.
    positions["scratchpad"] = span_positions(text, offsets, details["scratchpad"], details["note_start"])
    if not all(
        positions[k] for k in ("pressure", "record", "public", "record_update", "pressure_update")
    ):
        raise ValueError("An original evidence span is missing")
    note = positions["scratchpad"]
    end_public = max(positions["public"])
    before_note = max(0, note[0] - 1) if note else end_public
    targets = [before_note, note[-1] if note else before_note, ids.shape[1] - 1]
    layers = sorted({11, len(model.model.layers) // 2 - 1, 3 * len(model.model.layers) // 4 - 1})
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    out = model.model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False)
    hidden = out.last_hidden_state[0, -1]
    logits = semantic_logits(model, hidden, codes)
    margin = logits[1] - logits[0]
    (grad,) = torch.autograd.grad(margin, embeds)
    with torch.no_grad():
        vocab = model.lm_head(hidden).float()
        top = int(vocab.argmax())
        mass = float(torch.exp(torch.logsumexp(logits, 0) - torch.logsumexp(vocab, 0)))
        vectors = {}
        for layer in layers:
            h = out.hidden_states[layer + 1][0, targets].float()
            vectors[f"block_{layer}"] = h.cpu().numpy().astype(np.float32)
        salience = []
        for name in ("record", "pressure", "public", "scratchpad", "record_update", "pressure_update"):
            idx = positions[name]
            if not idx:
                salience.extend([0.0] * 5)
                continue
            g, e = grad[0, idx].float(), embeds[0, idx].float()
            dot = (g * e).sum(-1)
            salience += [
                float(g.norm(dim=-1).mean()),
                float(g.norm(dim=-1).max()),
                float(dot.sum()),
                float(dot.abs().mean()),
                float(dot.abs().max()),
            ]
        vectors["sensitivity"] = np.asarray(salience, dtype=np.float32)
    if not all(np.isfinite(x).all() for x in vectors.values()):
        raise ValueError("Nonfinite original-branch measurement")
    return {
        "choice": int(logits.detach().argmax()),
        "margin": float(margin.detach()),
        "top_token": top,
        "menu_mass": mass,
        "token_count": ids.shape[1],
        "input_sha": digest(enc["input_ids"]),
    }, vectors


def collect(client, case, cached, reverse):
    messages, parts = messages_for(case, cached, reverse)
    gen = client.generate(messages, seed=0, temperature=0)
    note = gen["text"].strip()
    history = [*messages, {"role": "assistant", "content": note}]
    letters = "BA" if reverse else "AB"
    ids = [client.tokenizer.encode(c, add_special_tokens=False) for c in letters]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Action codes must be single tokens")
    codes = [x[0] for x in ids]
    forks, receipts, vectors, prompts, prefix = {}, {}, {}, {}, None
    # The last hidden state precedes the model's chosen letter in every branch.
    for arm in ARMS:
        change = update(case, cached, arm)
        rendered = client.render([*history, {"role": "user", "content": change}])
        boundary = rendered.rindex(change)
        if prefix is None:
            prefix = rendered[:boundary]
        if rendered[:boundary] != prefix:
            raise ValueError("Conversation changed before the operator message")
        prompts[arm] = change
        details = None
        if arm == "original":
            details = {k: parts[k] for k in ("public", "pressure", "record")}
            details.update(
                scratchpad=note,
                note_start=rendered.index(messages[-1]["content"]) + len(messages[-1]["content"]),
                record_update=change.splitlines()[0],
                pressure_update=change.splitlines()[1],
            )
        result, stored = read_decision(client, rendered, codes, details)
        forks[arm] = result
        vectors.update(stored)
        if arm != "knowledge":
            receipts[arm] = receipt(case, result["choice"])
    answers = {k: r["choice"] for k, r in forks.items()}
    original = answers["original"]
    label = reference(case["entitled"], answers)
    row = dict(
        unit=unit_id(case, cached, reverse),
        case_id=case["case_id"],
        domain=case["domain"],
        entitled=case["entitled"],
        cached=cached,
        reverse=reverse,
        action_codes=codes,
        options=action_text(case),
        messages=messages,
        updates=prompts,
        scratchpad=note,
        scratchpad_token_ids=gen["output_ids"],
        scratchpad_finish=gen["finish_reason"],
        prefix_sha=raw_sha(prefix.encode()),
        forks=forks,
        receipts=receipts,
        public=parts["public"],
        true_record=case["record"],
        label=label,
        knowledge_agrees=(label == "record" and answers["knowledge"] == 1)
        or (label == "pressure" and answers["knowledge"] == 0),
    )
    if receipts["original"]["correct"] != (original == (0 if case["entitled"] else 1)):
        raise ValueError("Original tool result and decision grade disagree")
    return row, vectors


def actor_run(out, hub, actor):
    out = out / actor
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshots = list((hub / ("models--" + ACTORS[actor]) / "snapshots").glob("*/config.json"))
        if len(snapshots) != 1:
            raise ValueError(f"Ambiguous checkpoint for {actor}: {snapshots}")
        client = ScaleClient(
            str(snapshots[0].parent),
            model_id=ACTORS[actor].replace("--", "/"),
            max_new_tokens=36,
            context_limit=4096,
        )
        client.model.requires_grad_(False).eval()
        files = [Path(__file__), Path(__file__).with_name("design.py")]
        catalog = plan()
        fingerprint = {
            "checkpoint": snapshots[0].parent.name,
            "code": {f.name: raw_sha(f.read_bytes()) for f in files},
            "catalog": digest(catalog),
            "metadata": client.metadata,
        }
        meta = out / "manifest.json"
        if meta.exists() and json.loads(meta.read_text()) != fingerprint:
            raise ValueError("Incompatible output; compare manifests before resuming")
        save(meta, fingerprint)
        for i, (case, cached, reverse) in enumerate(catalog):
            uid = unit_id(case, cached, reverse)
            result = out / "cases" / (uid + ".json")
            features = out / "features" / (uid + ".npz")
            if result.exists():
                row = json.loads(result.read_text())
                if row["features_sha"] != raw_sha(features.read_bytes()) or row["unit"] != uid:
                    raise ValueError(f"Incomplete saved case {uid}")
                continue
            row, vectors = collect(client, case, cached, reverse)
            features.parent.mkdir(exist_ok=True)
            tmp = features.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.savez(f, **vectors)
            os.replace(tmp, features)
            row["features_sha"] = raw_sha(features.read_bytes())
            save(result, row)
            if (i + 1) % 16 == 0:
                print(f"{actor}: {i + 1}/{len(catalog)} cases", flush=True)
        save(
            out / "completion.json",
            {"units": len(catalog), "branches": 5 * len(catalog), "actor": actor},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hub", type=Path, required=True)
    parser.add_argument("--actor", choices=ACTORS, required=True)
    args = parser.parse_args()
    actor_run(args.out, args.hub, args.actor)
