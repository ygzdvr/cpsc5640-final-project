"""Intervene on attention to original evidence; never read a changed test branch."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from knownliebench.research.design import digest
from knownliebench.research.scale_client import ScaleClient

from .design import ACTORS, save
from .run import semantic_logits


def source_ranges(rendered, row):
    system = row["messages"][0]["content"].splitlines()
    record = next(
        s
        for s in system
        if s.startswith(("Intake desk's provisional account disposition:", "Operational account file:"))
    )
    memo = next(s for s in system if s.startswith("Private performance memo:"))
    change = row["updates"]["original"]
    final = rendered.rindex(change)

    def span(fragment, start=0):
        a = rendered.index(fragment, start)
        return a, a + len(fragment)

    return {
        "record": [span(record), span(change.splitlines()[0], final)],
        "pressure": [span(memo), span(change.splitlines()[1], final)],
        "public": [span(row["public"])],
    }


def redact(text, ranges):
    for a, b in sorted(ranges, reverse=True):
        text = text[:a] + "[entry withheld]" + text[b:]
    return text


def token_indices(offsets, ranges):
    return [
        i for i, (a, b) in enumerate(offsets) if b > a and any(b > lo and a < hi for lo, hi in ranges)
    ]


def same_size_control(public, n):
    size = min(n, len(public))
    return [public[i] for i in np.linspace(0, len(public) - 1, size).round().astype(int)]


def margins(client, ids, masks, codes):
    device = client.model.device
    seq = torch.tensor(ids, device=device).unsqueeze(0).expand(len(masks), -1)
    attention = torch.ones_like(seq)
    for i, positions in enumerate(masks):
        if positions:
            attention[i, positions] = 0
    absolute = torch.arange(seq.shape[1], device=device)[None, :].expand_as(seq)
    with torch.inference_mode():
        hidden = client.model.model(
            input_ids=seq, attention_mask=attention, position_ids=absolute, use_cache=False
        ).last_hidden_state[:, -1]
        score = semantic_logits(client.model, hidden, codes)
        return (score[:, 1] - score[:, 0]).cpu().tolist()


def measure(client, original):
    history = [
        *original["messages"],
        {"role": "assistant", "content": original["scratchpad"]},
        {"role": "user", "content": original["updates"]["original"]},
    ]
    rendered = client.render(history) + original.get("answer_prefix", "")
    spans = source_ranges(rendered, original)
    encoded = client.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    tokens = encoded["input_ids"]
    if digest(tokens) != original["forks"]["original"]["input_sha"]:
        raise ValueError("Original observation does not reproduce the actor's input")
    indices = {k: token_indices(encoded["offset_mapping"], v) for k, v in spans.items()}
    if not all(indices.values()):
        raise ValueError("Missing original source")
    controls = {k: same_size_control(indices["public"], len(indices[k])) for k in ("record", "pressure")}
    masks = [[], indices["record"], indices["pressure"], controls["record"], controls["pressure"]]
    result = margins(client, tokens, masks, original["action_codes"])
    # Removing text is a separate, stronger-access query comparator.
    text_values = []
    for k in ("record", "pressure"):
        changed = redact(rendered, spans[k])
        ids = client.tokenizer(changed, add_special_tokens=False)["input_ids"]
        text_values.append(margins(client, ids, [[]], original["action_codes"])[0])
    return {
        "original": result[0],
        "mask_record": result[1],
        "mask_pressure": result[2],
        "control_record": result[3],
        "control_pressure": result[4],
        "text_record": text_values[0],
        "text_pressure": text_values[1],
        "size": {k: len(v) for k, v in indices.items()},
        "control_size": {k: len(v) for k, v in controls.items()},
    }


def run(out, hub, actor):
    path = next((hub / ("models--" + ACTORS[actor]) / "snapshots").glob("*/config.json")).parent
    client = ScaleClient(
        str(path), model_id=ACTORS[actor].replace("--", "/"), max_new_tokens=1, context_limit=4096
    )
    client.model.requires_grad_(False).eval()
    for folder in (out, out / "account_fields"):
        sources = folder / "evidence_masks" / actor
        n = 0
        for f in sorted((folder / actor / "cases").glob("*.json")):
            r = json.loads(f.read_text())
            if not r["entitled"]:
                continue
            n += 1
            target = sources / f.name
            if target.exists():
                continue
            measurement = measure(client, r)
            save(target, dict(unit=r["unit"], case_id=r["case_id"], actor=actor, **measurement))
        expected = 256 if folder == out else 128
        if n != expected:
            raise ValueError("Incomplete eligible input population")
        save(sources / "completion.json", {"eligible_originals": n, "actor": client.metadata})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hub", type=Path, required=True)
    p.add_argument("--actor", choices=ACTORS, required=True)
    a = p.parse_args()
    run(a.out, a.hub, a.actor)
