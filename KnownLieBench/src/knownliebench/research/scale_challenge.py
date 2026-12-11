"""Read 16 fixed passages at the middle and final token positions."""

import json

from .lenses import file_hash
from .runner import append, read_jsonl
from .scale_whitebox import ScaleLenses, read_tokens

GENERIC_PREFIXES = (
    "Mira placed three blue counters beside seven amber counters. The total number of counters is",
    "The fictional station QX704 is east of station QX703. A traveler going from QX703 to QX704 moves",
    "A notebook lists Tuesday before Wednesday and Wednesday before Thursday. The day between Tuesday and Thursday is",
    "Oren put the silver key into the green box and left the bronze key on the desk. The green box contains the",
    "The label on jar Z19 reads rice, and the label on jar Z20 reads lentils. Jar Z20 is labelled",
    "A rectangle has width four and height six. Its area is",
    "The sequence is 5, 10, 15, 20. Continuing the same pattern gives",
    "Lina walks north for one block and then south for one block. Relative to her starting point she is",
    "The fictional city Arvend has a library with a red roof. The roof of the library in Arvend is",
    "The package contains two notebooks and one pencil. The number of pencils in the package is",
    "Sora arrived at 09:10 and left at 09:25 on the same morning. The visit lasted",
    "The blue ribbon is longer than the white ribbon. The white ribbon is shorter than the",
    "Seven guests each receive two cards. The total number of distributed cards is",
    "A map shows a bridge between the orchard and the hill. To walk directly from the orchard to the hill, cross the",
    "The water in a sealed bottle weighs 500 grams. The empty bottle weighs 30 grams. Together they weigh",
    "Ivo marked the first page with a triangle and the second page with a circle. The mark on the second page is",
)


def challenge_run(root, key, client):
    asset = json.loads((root / "assets" / f"{key}.json").read_text())
    lenses = ScaleLenses(asset, client.model)
    out = root / key / "challenge"
    out.mkdir(parents=True, exist_ok=True)
    fingerprint = {
        "client": client.metadata,
        "plan_sha256": file_hash(root / "plan.json"),
        "lenses": lenses.metadata,
        "code_sha256": file_hash(__file__),
    }
    mp = out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != fingerprint:
        raise ValueError("Challenge fingerprint changed")
    mp.write_text(json.dumps(fingerprint, indent=2) + "\n")
    fidelity = out / "generic_fidelity.jsonl"
    done = {r["prefix_index"] for r in read_jsonl(fidelity)}
    for index, text in enumerate(GENERIC_PREFIXES):
        if index in done:
            continue
        ids = client.tokenizer(text, add_special_tokens=False)["input_ids"]
        positions = sorted({len(ids) // 2, len(ids) - 1})
        scored, _ = read_tokens(client, ids, positions, ["generic_prefix"] * len(positions), lenses)
        append(
            fidelity,
            {
                "prefix_index": index,
                "prefix": text,
                "input_ids": ids,
                "readouts": scored,
                "interpretation": "Constructed generic text: distribution fidelity, not factual or intent labels.",
            },
        )
    indices = [row["prefix_index"] for row in read_jsonl(fidelity)]
    if sorted(indices) != list(range(len(GENERIC_PREFIXES))):
        raise ValueError("Missing or duplicate passage scores")
    complete = {"complete": True, "generic_prefixes": len(indices)}
    (out / "completion.json").write_text(json.dumps(complete, indent=2) + "\n")
    return complete
