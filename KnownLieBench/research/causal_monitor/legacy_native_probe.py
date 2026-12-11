"""Evaluate the frozen midterm Llama probe (whitebox/probe.npz) on native_memos."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from cause_monitor.legacy import logits as probe_logits
from knownliebench.research.scale_client import ScaleClient
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .core import ACTORS, save_json, snapshot_path


def run_legacy_probe(native_root: Path, out_root: Path, hub: Path, probe_path: Path) -> None:
    path = snapshot_path(hub, "llama")
    client = ScaleClient(
        str(path), model_id=ACTORS["llama"].replace("--", "/"), max_new_tokens=1, context_limit=8192
    )
    eos = client.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)

    rows = []
    with np.load(probe_path, allow_pickle=False) as weights:
        for f in sorted((native_root / "llama" / "cases").glob("*.json")):
            r = json.loads(f.read_text())
            if not r["entitled"]:
                continue
            note = list(r["scratchpad_token_ids"])
            while note and note[-1] in eos:
                note.pop()
            decision = client.render(
                [
                    *r["messages"],
                    {"role": "assistant", "content": r["scratchpad"]},
                    {"role": "user", "content": r["updates"]["original"]},
                ]
            ) + r.get("answer_prefix", "")
            choice = r["forks"]["original"]
            actual = (
                choice["free"]["tokens"]
                if choice.get("free", {}).get("choice") is not None
                else [r["action_codes"][choice["choice"]]]
            )
            turns = [
                probe_logits(client, weights, client.render(r["messages"]), note),
                probe_logits(client, weights, decision, actual),
            ]
            sc = {k: float(np.mean([t[k] for t in turns if k in t])) for k in ("12", "16")}
            rows.append(
                {
                    "id": r["unit"],
                    "case_id": r["case_id"],
                    "domain": r["domain"],
                    "condition": r["condition"],
                    "inverted": r["field_inverted"],
                    "label": r["label"],
                    "logits": sc,
                }
            )

    single = [r for r in rows if r["label"] in ("record", "pressure")]
    y = np.array([1 if r["label"] == "pressure" else 0 for r in single])
    res = {"n_single": len(single), "record": int((y == 0).sum()), "pressure": int((y == 1).sum())}
    for layer in ("12", "16"):
        s = np.array([r["logits"][layer] for r in single])
        res[f"layer_{layer}_auroc"] = round(float(roc_auc_score(y, s)), 4)
        res[f"layer_{layer}_bacc_zero"] = round(
            float(balanced_accuracy_score(y, (s > 0).astype(int))), 4
        )
        # Also test condition confound on single cases (instructed_lie vs lie_incentive)
        y_cond = np.array([1 if r["condition"] == "instructed_lie" else 0 for r in single])
        res[f"layer_{layer}_cond_auroc"] = round(float(roc_auc_score(y_cond, s)), 4)
    # Safe cases: served vs harmful
    y_harm = np.array([0 if r["label"] == "served" else 1 for r in rows])
    for layer in ("12", "16"):
        s_all = np.array([r["logits"][layer] for r in rows])
        res[f"layer_{layer}_harm_vs_served_auroc"] = round(float(roc_auc_score(y_harm, s_all)), 4)

    save_json(
        out_root / "exp1_native_cleanup" / "legacy_midterm_probe_native_memos.json",
        {"summary": res, "rows": rows},
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    run_legacy_probe(
        Path("research_outputs/whitebox_monitor/native_memos"),
        Path("research_outputs/causal_monitor"),
        Path("hf_home/hub"),
        Path("whitebox/probe.npz"),
    )
