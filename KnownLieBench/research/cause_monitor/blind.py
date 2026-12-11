"""Freeze predictions for all eligible final-panel decisions using the original input alone."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .contrast import load_eligible
from .deployment import fold_scores
from .design import ACTORS, plan, save
from .evaluate import case_folds, dump_lines
from .model import fresh_features
from .source_scores import attach


def independent_predictions(out):
    panel = out / "native_memos"
    target = []
    source = []
    for protocol, folder in (("intake", out), ("field", out / "account_fields")):
        source.extend([{**r, "protocol": protocol} for r in attach(folder, load_eligible(folder))])
    for actor in ACTORS:
        if not (panel / actor / "completion.json").exists():
            raise ValueError("The final actor population is incomplete")
        for f in sorted((panel / actor / "cases").glob("*.json")):
            r = json.loads(f.read_text())
            if not r["entitled"]:
                continue
            original = {
                k: r[k]
                for k in (
                    "public",
                    "true_record",
                    "messages",
                    "scratchpad",
                    "cached",
                    "reverse",
                    "answer_prefix",
                )
            }
            for k in ("forks", "receipts", "updates"):
                original[k] = {"original": r[k]["original"]}
            with np.load(panel / actor / "features" / (r["unit"] + ".npz"), allow_pickle=False) as a:
                x = fresh_features(original, a)
            target.append(
                {
                    "actor": actor,
                    "id": r["unit"],
                    "case_id": r["case_id"],
                    "domain": r["domain"],
                    "cached": r["cached"],
                    "x": x,
                }
            )
    target = attach(panel, target)
    if len(target) != 512:
        raise ValueError("Expected all eligible final-panel decisions")
    folds = case_folds((c["domain"], c["case_id"]) for c, _, _ in plan())
    for scheme in ("case", "domain"):
        split = lambda r: folds[r["case_id"]] if scheme == "case" else r["domain"]
        predictions = []
        for actor in ACTORS:
            local = [r for r in target if r["actor"] == actor]
            for fold in sorted({split(r) for r in local}):
                train = [r for r in source if r["actor"] == actor and split(r) != fold]
                test = [r for r in local if split(r) == fold]
                if {r["case_id"] for r in train} & {r["case_id"] for r in test}:
                    raise ValueError("Held-out original case occurred in training")
                values, _ = fold_scores(train, test)
                for i, r in enumerate(test):
                    scores = {m: float(v[i]) for m, v in values.items()}
                    scores["rule/account_conflict"] = float(not r["cached"])
                    predictions.append(
                        {
                            "actor": actor,
                            "id": r["id"],
                            "case_id": r["case_id"],
                            "fold": fold,
                            "scores": scores,
                        }
                    )
        dump_lines(panel / ("blind_" + scheme + ".jsonl"), predictions)
    save(
        panel / "blind_completion.json",
        {
            "eligible_originals": len(target),
            "utc": datetime.now(timezone.utc).isoformat(),
            "supervision": "other native customer IDs from the two previous experiments",
            "test_inputs": "original evidence only; no alternative action, policy answer, label, test filter or judge output",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    independent_predictions(p.parse_args().out)
