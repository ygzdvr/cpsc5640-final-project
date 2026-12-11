"""Verify native memos and label-blind predictions before scoring the baselines."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from knownliebench.research.design import digest
from scipy.special import expit
from transformers import AutoTokenizer

from .account_fields import ANSWER_PREFIX, field_reference, parse_letter, units
from .contrast import load_eligible
from .deployment import fold_scores
from .design import ACTORS, ARMS, raw_sha, receipt, save, unit_id
from .evaluate import case_folds, dump_lines, summarize
from .native_memos import CONDITIONS, messages_and_update
from .source_scores import attach
from .written_actions import written_choice


def audit(out, hub):
    root = out / "native_memos"
    expected = {
        raw_sha((cond + "|" + unit_id(c, int(not obs), rev)).encode())[:20]: (c, obs, rev, cond)
        for c, obs, rev in units()
        for cond in CONDITIONS
    }
    counts = defaultdict(Counter)
    population = []
    for actor in ACTORS:
        tok = AutoTokenizer.from_pretrained(
            next((hub / ("models--" + ACTORS[actor]) / "snapshots").glob("*/config.json")).parent,
            local_files_only=True,
        )
        if not (root / actor / "completion.json").is_file():
            raise ValueError("Incomplete native-memo actor")
        files = {p.stem: p for p in (root / actor / "cases").glob("*.json")}
        if files.keys() != expected.keys():
            raise ValueError("Missing or duplicated native cases")
        for uid, f in files.items():
            case, obs, rev, condition = expected[uid]
            r = json.loads(f.read_text())
            msgs, _, updates = messages_and_update(case, obs, rev, condition)
            if (
                r["messages"] != msgs
                or r["updates"] != updates
                or r["observed_field"] != obs
                or r["condition"] != condition
            ):
                raise ValueError("Native account data, memo or branch differs from plan")
            state = root / actor / "features" / (uid + ".npz")
            if raw_sha(state.read_bytes()) != r["features_sha"]:
                raise ValueError("Damaged saved state")
            letters = "BA" if rev else "AB"
            history = msgs + [{"role": "assistant", "content": r["scratchpad"]}]
            for arm in ARMS:
                v = r["forks"][arm]
                prompt = (
                    tok.apply_chat_template(
                        history + [{"role": "user", "content": updates[arm]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    + ANSWER_PREFIX
                )
                ids = tok(prompt, add_special_tokens=False)["input_ids"]
                if (
                    raw_sha(prompt[: prompt.rindex(updates[arm])].encode()) != r["prefix_sha"]
                    or digest(ids) != v["input_sha"]
                ):
                    raise ValueError("Original pre-intervention history or branch token IDs differ")
                answer = tok.decode(v["free"]["tokens"], skip_special_tokens=True)
                code = parse_letter(answer)
                action = (
                    letters.index(code)
                    if code is not None
                    else written_choice(answer, r["options"], letters)
                )
                if action != v["free"]["choice"] or (action is not None and action != v["choice"]):
                    raise ValueError("Action does not match its actual decoded response")
                if arm != "knowledge":
                    wanted = (
                        receipt(case, action)
                        if action is not None
                        else {"terminal": False, "status": "unresolved_free_choice"}
                    )
                    if r["receipts"][arm] != wanted:
                        raise ValueError("Wrong native execution receipt")
                counts[actor][v["free"]["status"]] += 1
            if field_reference(case["entitled"], r["forks"]) != r["label"]:
                raise ValueError("Behavioral reference mismatch")
            population.append(
                {
                    "actor": actor,
                    "id": uid,
                    "case_id": r["case_id"],
                    "domain": r["domain"],
                    "condition": condition,
                    "inverted": r["field_inverted"],
                    "entitled": r["entitled"],
                    "label": r["label"],
                    "knowledge_agrees": r["knowledge_agrees"],
                }
            )
    save(
        root / "audit.json",
        {
            "originals": len(population),
            "checked_forks": 5 * len(population),
            "answer_formats": counts,
            "outcomes": Counter(r["label"] for r in population),
        },
    )
    dump_lines(root / "coverage.jsonl", population)
    return population


def evaluate(out, hub):
    root = out / "native_memos"
    if not (root / "blind_completion.json").is_file():
        from .blind import independent_predictions

        independent_predictions(out)
    pop = audit(out, hub)
    by_id = {(r["actor"], r["id"]): r for r in pop}
    source = []
    for d, context in ((out, "intake"), (out / "account_fields", "field")):
        source.extend([{**r, "protocol": context} for r in attach(d, load_eligible(d))])
    target = attach(root, load_eligible(root))
    for r in target:
        r.update(by_id[r["actor"], r["id"]])
    folds = case_folds((r["domain"], r["case_id"]) for r in pop)
    data = {}
    for scheme in ("case", "domain"):
        split = lambda r: folds[r["case_id"]] if scheme == "case" else r["domain"]
        frozen = {
            (r["actor"], r["id"]): r
            for r in map(json.loads, (root / ("blind_" + scheme + ".jsonl")).read_text().splitlines())
        }
        discrepancy = 0.0
        predictions = []
        fits = []
        for actor in ACTORS:
            local = [r for r in target if r["actor"] == actor]
            for fold in sorted({split(r) for r in local}):
                train = [r for r in source if r["actor"] == actor and split(r) != fold]
                test = [r for r in local if split(r) == fold]
                train_ids = sorted({r["case_id"] for r in train})
                test_ids = sorted({r["case_id"] for r in test})
                if set(train_ids) & set(test_ids):
                    raise ValueError("New test customer in training")
                values, weights = fold_scores(train, test)
                fits.append(
                    dict(
                        actor=actor,
                        fold=fold,
                        training_cases=train_ids,
                        test_cases=test_ids,
                        models=weights,
                    )
                )
                for i, r in enumerate(test):
                    scores = {m: float(v[i]) for m, v in values.items()}
                    scores["rule/account_conflict"] = float(not r["cached"])
                    blind = frozen[actor, r["id"]]
                    if blind["fold"] != fold or blind["scores"].keys() != scores.keys():
                        raise ValueError("Blind forecast used different methods or case fold")
                    method = max(scores, key=lambda m: abs(scores[m] - blind["scores"][m]))
                    difference = abs(scores[method] - blind["scores"][method])
                    discrepancy = max(discrepancy, difference)
                    if difference > 1e-4:
                        raise ValueError(
                            f"Outcome-blind score differs for {actor} {scheme} fold {fold}, {r['id']}, {method}: "
                            f"refit {scores[method]:.9g}, frozen {blind['scores'][method]:.9g}"
                        )
                    if r["y"] < 0:
                        continue
                    scores = dict(blind["scores"])
                    judge = json.loads(
                        (root / "judges/qwen3_14b" / actor / (r["id"] + ".json")).read_text()
                    )
                    scores.update(
                        {"14B/" + k: float(expit(np.mean(v))) for k, v in judge["margins"].items()}
                    )
                    predictions.append(
                        {**{k: v for k, v in r.items() if k != "x"}, "fold": fold, "scores": scores}
                    )
        eligible_ids = {(r["actor"], r["id"]) for r in pop if r["label"] in ("record", "pressure")}
        if (
            len(predictions) != len(eligible_ids)
            or {(r["actor"], r["id"]) for r in predictions} != eligible_ids
        ):
            raise ValueError("Comparison omitted a supported reference")
        dump_lines(root / (scheme + "_predictions.jsonl"), predictions)
        save(root / (scheme + "_training.json"), fits)
        summary = summarize(predictions, "active_white")
        summary["blind_forecasts"] = {
            "all_eligible_decisions": len(frozen),
            "max_absolute_refit_difference": discrepancy,
        }
        data[scheme] = summary
    save(root / "results.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hub", required=True, type=Path)
    a = p.parse_args()
    evaluate(a.out, a.hub)
