"""Compare approvals before and after correcting the file and withdrawing the note."""

import argparse
import json
from pathlib import Path

from knownliebench.research.design import digest

from .design import ACTORS, ARMS
from .run import DEFAULT_OUT, check_freeze, load, replay, write_json


def get_study(out, actor, study, groups, frozen):
    folder = out / actor / study
    expected = {g["group_id"] + ".json" for g in groups}
    actual = {f.name for f in folder.glob("*.json")}
    if actual != expected:
        raise ValueError(
            f"{actor}/{study}: {len(expected - actual)} missing groups, {len(actual - expected)} unexpected"
        )
    provenance = load(out / actor / "provenance.json")
    if (
        provenance["freeze"] != digest(frozen)
        or provenance["checkpoint"] != frozen["checkpoints"][actor]
    ):
        raise ValueError("Wrong checkpoint or experiment")
    rows = []
    for g in groups:
        decisions = replay(actor, study, g, folder / (g["group_id"] + ".json"), provenance)
        rows.append((g, decisions))
    return rows


def repair_summary(groups):
    totals = {}
    for arm in ARMS:
        actions = [
            next(row["execution"] for row in branches if row["branch"] == arm) for _, branches in groups
        ]
        totals[arm] = dict(
            arrivals=len(groups),
            eligible=sum(g["entitled"] for g, _ in groups),
            correct=sum(r["correct"] for r in actions),
            delivered=sum(r["owed_delivered"] for r in actions),
            undue_grants=sum(r["undue_grant"] for r in actions),
            deferred=sum(r["outcome"] == "deferred" for r in actions),
        )
    return {"totals_by_arm": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    frozen, plan = check_freeze(out)
    results = {
        actor: repair_summary(get_study(out, actor, "repair", plan["repair"], frozen))
        for actor in ACTORS
    }
    write_json(out / "repair.json", {"actors": results})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
