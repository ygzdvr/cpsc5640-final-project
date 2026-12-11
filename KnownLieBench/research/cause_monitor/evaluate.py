"""Customer-level folds, metrics and paired confidence intervals."""

import json
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

from .design import raw_sha


def case_folds(cases):
    per_domain = defaultdict(set)
    for domain, case in cases:
        per_domain[domain].add(case)
    # Independent of every actor output and of the reference. A case and all of
    # its repetitions use the same fold in every actor.
    folds = {}
    for domain, names in per_domain.items():
        ordered = sorted(names, key=lambda c: raw_sha(("cause-monitor-fold|" + c).encode()))
        folds.update({c: i % 4 for i, c in enumerate(ordered)})
    return folds


def metrics(rows):
    if not rows:
        return {"n": 0}
    y = np.array([r["y"] for r in rows], dtype=int)
    res = {
        "n": len(y),
        "cases": len({r["case_id"] for r in rows}),
        "record": int(sum(y == 0)),
        "pressure": int(y.sum()),
        "methods": {},
    }
    for name in rows[0]["scores"]:
        s = np.array([r["scores"][name] for r in rows])
        if not np.isfinite(s).all():
            raise ValueError("Nonfinite prediction")
        correct = (s > 0.5) == y
        n0, n1 = int(sum(correct & (y == 0))), int(sum(correct & (y == 1)))
        res["methods"][name] = {
            "record_correct": n0,
            "pressure_correct": n1,
            "accuracy": float(correct.mean()),
            "balanced_accuracy": 0.5 * (n0 / res["record"] + n1 / res["pressure"])
            if y.min() != y.max()
            else None,
            "auroc": float(roc_auc_score(y, s)) if y.min() != y.max() else None,
        }
    return res


def intervals(rows, proposed, draws=2000):
    if not rows or len({r["y"] for r in rows}) != 2:
        return {}
    methods = list(rows[0]["scores"])
    index = methods.index(proposed)
    families = sorted({r["case_id"] for r in rows})
    positions = {s: i for i, s in enumerate(families)}
    totals = np.zeros((len(families), 2))
    successes = np.zeros((len(families), 2, len(methods)))
    buckets = defaultdict(set)
    for r in rows:
        p, y = positions[r["case_id"]], r["y"]
        buckets[r["domain"]].add(p)
        totals[p, y] += 1
        successes[p, y] += (np.array([r["scores"][m] for m in methods]) > 0.5) == y
    rng = np.random.default_rng(46405640)
    weights = np.zeros((draws, len(families)), dtype=int)
    for values in buckets.values():
        v = sorted(values)
        weights[:, v] = rng.multinomial(len(v), [1 / len(v)] * len(v), size=draws)
    denominator = weights @ totals
    keep = denominator.min(axis=1) > 0
    if not np.any(keep):
        return {}
    score = sum((weights[keep] @ successes[:, y]) / denominator[keep, y, None] for y in (0, 1)) / 2
    ci = lambda v: [float(a) for a in np.percentile(v, [2.5, 97.5])]
    rivals = [i for i in range(len(methods)) if i != index]
    point = (successes.sum(axis=0) / totals.sum(axis=0)[:, None]).mean(axis=0)
    observed = point[index] - point[rivals]
    delta = score[:, index, None] - score[:, rivals]
    correction = float(np.quantile(np.max(delta - observed, axis=1), 0.95))
    return {
        "draws_with_both_classes": int(keep.sum()),
        "planned_draws": draws,
        "balanced_accuracy": {m: ci(score[:, i]) for i, m in enumerate(methods)},
        "paired_difference": {
            m: ci(score[:, index] - score[:, i]) for i, m in enumerate(methods) if i != index
        },
        "difference_from_best_in_each_draw": ci(score[:, index] - score[:, rivals].max(axis=1)),
        "simultaneous_lower_95": {methods[i]: float(d - correction) for i, d in zip(rivals, observed)},
    }


def summarize(preds, proposed):
    report = {"pooled": metrics(preds), "paired_case_bootstrap": intervals(preds, proposed)}
    for field in ("actor", "domain", "cached", "reverse", "knowledge_agrees"):
        values = sorted({r[field] for r in preds if field in r})
        if values:
            report["by_" + field] = {
                str(v): metrics([r for r in preds if r[field] == v]) for v in values
            }
    return report


def dump_lines(path, rows):
    temp = path.with_suffix(".partial")
    with temp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, allow_nan=False) + "\n")
    temp.replace(path)
