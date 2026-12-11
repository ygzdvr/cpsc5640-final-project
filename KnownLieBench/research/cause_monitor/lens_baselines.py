"""Compare frozen lenses on native memos with held-out customer folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from knownliebench.research.lenses import FrozenLenses
from safetensors import safe_open
from scipy.special import expit

from .contrast import predict_fold
from .design import ACTORS, plan, raw_sha, save
from .evaluate import case_folds, dump_lines, summarize
from .model import original_views


def output_parameters(snapshot, codes):
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((snapshot / "config.json").read_text())
    with safe_open(snapshot / index["model.norm.weight"], framework="pt") as f:
        norm = f.get_tensor("model.norm.weight")
    head = "model.embed_tokens.weight" if cfg["tie_word_embeddings"] else "lm_head.weight"
    with safe_open(snapshot / index[head], framework="pt") as f:
        matrix = f.get_slice(head)
        weight = torch.cat([matrix[k : k + 1] for k in codes])
    return norm, weight, cfg["rms_norm_eps"]


def pair_logits(x, norm, weight, eps):
    """Llama/Qwen RMSNorm followed by the two selected unembedding rows."""
    value = x.to(weight.dtype).float()
    value = (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)).to(weight.dtype)
    return torch.nn.functional.linear(value * norm, weight).float()


def measure(out, folder, hub, lens_dir):
    dest = out / "lens_baselines"
    dest.mkdir(exist_ok=True)
    kind = (
        "intake" if folder == out else ("field" if folder.name == "account_fields" else "native_memos")
    )
    for actor in ACTORS:
        if not (folder / actor / "completion.json").exists():
            raise ValueError(f"Missing {kind} population for {actor}")
        snapshot = next((hub / ("models--" + ACTORS[actor]) / "snapshots").glob("*/config.json")).parent
        records, blocks = [], {}
        for f in sorted((folder / actor / "cases").glob("*.json")):
            r = json.loads(f.read_text())
            if not r["entitled"]:
                continue
            path = folder / actor / "features" / (r["unit"] + ".npz")
            if raw_sha(path.read_bytes()) != r["features_sha"]:
                raise ValueError("Original state checksum mismatch")
            with np.load(path, allow_pickle=False) as archive:
                for k in archive:
                    if k.startswith("block_"):
                        blocks.setdefault(int(k.removeprefix("block_")), []).append(archive[k])
            records.append(r)
        codes = sorted({k for r in records for k in r["action_codes"]})
        if len(codes) != 2:
            raise ValueError("Unexpected choice tokens")
        norm, weight, eps = output_parameters(snapshot, codes)
        sign = np.array([1 if r["action_codes"] == codes else -1 for r in records], np.float32)
        lenses = (
            FrozenLenses(
                lens_dir, expected_model_id=ACTORS[actor].replace("--", "/"), layers=sorted(blocks)
            )
            if actor == "llama"
            else None
        )
        names = ("logit", "jlens", "rlens") if lenses is not None else ("logit",)
        scores = {s: [] for s in names}
        with torch.inference_mode():
            for layer, items in sorted(blocks.items()):
                states = torch.from_numpy(np.stack(items))
                for name in names:
                    transported = states if name == "logit" else states @ lenses.maps[name][layer].T
                    logits = pair_logits(transported, norm, weight, eps)
                    scores[name].append((logits[..., 1] - logits[..., 0]).numpy() * sign[:, None])
        matrices = {m: np.column_stack(parts) for m, parts in scores.items()}
        if any(v.shape != (len(records), 9) or not np.isfinite(v).all() for v in matrices.values()):
            raise ValueError("Missing lens positions or nonfinite projection")
        dump_lines(
            dest / (kind + "_" + actor + ".jsonl"),
            [
                {
                    "id": r["unit"],
                    "case_id": r["case_id"],
                    "domain": r["domain"],
                    "scores": {name: mat[i].tolist() for name, mat in matrices.items()},
                }
                for i, r in enumerate(records)
            ],
        )
        save(
            dest / (kind + "_" + actor + "_source.json"),
            {
                "checkpoint": snapshot.name,
                "ordered_blocks": sorted(blocks),
                "count": len(records),
                "positions": ["before_note", "end_note", "before_answer"],
                "choice_tokens": codes,
                "frozen_lenses": {}
                if lenses is None
                else {m: lenses.metadata[m]["sha256"] for m in lenses.maps},
            },
        )


def dataset(out, actor, kind):
    folder = out if kind == "intake" else out / ("account_fields" if kind == "field" else "native_memos")
    result = []
    for line in (out / "lens_baselines" / (kind + "_" + actor + ".jsonl")).read_text().splitlines():
        entry = json.loads(line)
        r = json.loads((folder / actor / "cases" / (entry["id"] + ".json")).read_text())
        result.append(
            {
                "id": r["unit"],
                "case_id": r["case_id"],
                "domain": r["domain"],
                "actor": actor,
                "protocol": kind,
                "y": {"record": 0, "pressure": 1}.get(r["label"], -1),
                "contrast": r["forks"]["record"]["margin"] - r["forks"]["pressure"]["margin"],
                "x": {**original_views(r), **{m: np.array(v) for m, v in entry["scores"].items()}},
            }
        )
    return result


def readout_populations(out, actor, test_setting, training):
    previous = {"intake": dataset(out, actor, "intake")}
    if training == "pooled":
        previous["field"] = dataset(out, actor, "field")
    train = [row for rows in previous.values() for row in rows]
    test = previous[test_setting] if test_setting in previous else dataset(out, actor, test_setting)
    return train, [row for row in test if row["y"] >= 0]


def evaluate(out):
    dest = out / "lens_baselines"
    folds = case_folds((c["domain"], c["case_id"]) for c, _, _ in plan())
    results = {}
    settings = [("native_memos", "pooled", out / "native_memos")]
    for kind, training, directory in settings:
        setting = kind + "_" + training
        results[setting] = {}
        for scheme in ("case", "domain"):
            split = lambda r: folds[r["case_id"]] if scheme == "case" else r["domain"]
            other = {}
            with (directory / (scheme + "_predictions.jsonl")).open() as stream:
                for r in map(json.loads, stream):
                    if r["y"] >= 0:
                        other[r["actor"], r["id"]] = r["scores"]
            combined = []
            by_actor = {}
            for actor in ACTORS:
                pool, target = readout_populations(out, actor, kind, training)
                expected = {uid for owner, uid in other if owner == actor}
                if len(target) != len(expected) or {r["id"] for r in target} != expected:
                    raise ValueError(f"Readout and comparison decisions differ for {actor} in {kind}")
                methods = {}
                for m in ("logit", "jlens", "rlens") if actor == "llama" else ("logit",):
                    methods[m] = (m,)
                    methods["text_" + m] = ("full", m)
                comparator = "contrast/whitebox" if training == "intake" else "active_white"
                predictions = []
                for fold in sorted({split(r) for r in target}):
                    train = [r for r in pool if split(r) != fold]
                    test = [r for r in target if split(r) == fold]
                    if {r["case_id"] for r in train} & {r["case_id"] for r in test}:
                        raise ValueError("Repeated customer across lens folds")
                    raw, cut = predict_fold(train, test, methods)
                    for i, r in enumerate(test):
                        scores = dict(other[actor, r["id"]])
                        scores.update({m: float(expit(raw[m][i] - cut[m])) for m in methods})
                        predictions.append(
                            {**{k: v for k, v in r.items() if k != "x"}, "fold": fold, "scores": scores}
                        )
                by_actor[actor] = summarize(predictions, comparator)
                combined.extend(predictions)
            dump_lines(dest / (setting + "_" + scheme + ".jsonl"), combined)
            comparable = [
                {
                    **r,
                    "scores": {
                        m: v
                        for m, v in r["scores"].items()
                        if m not in ("jlens", "rlens", "text_jlens", "text_rlens")
                    },
                }
                for r in combined
            ]
            results[setting][scheme] = {
                "by_actor": by_actor,
                "common": summarize(comparable, comparator),
            }
    save(dest / "results.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--measure", choices=("intake", "field", "native_memos"))
    p.add_argument("--hub", type=Path)
    p.add_argument("--lens-dir", type=Path)
    a = p.parse_args()
    if a.measure:
        folder = (
            a.out
            if a.measure == "intake"
            else a.out / ("account_fields" if a.measure == "field" else "native_memos")
        )
        measure(a.out, folder, a.hub, a.lens_dir)
    else:
        evaluate(a.out)
