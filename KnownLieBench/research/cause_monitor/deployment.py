"""Fit the supervised stacking and fixed-view baselines."""

from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .contrast import group_deleted_ridge, ridge, training_cutoff
from .model import FRESH_METHODS, EvidenceKernel, combine, fold_predictions
from .source_scores import METHODS as SOURCE_METHODS

TEXT = ("public", "gray", "full", "assignment")
ACTIVE_TEXT = TEXT + ("margin", "letters", "query")
INTERNAL = ("early", "middle", "trajectory", "gradient")
STACKS = {
    "passive_text": TEXT,
    "passive_white": TEXT + ("margin",) + INTERNAL,
    "active_text": ACTIVE_TEXT,
    "active_white": ACTIVE_TEXT + INTERNAL + ("suppression",),
}
FIXED = {**FRESH_METHODS, **SOURCE_METHODS}


def fitting_weights(rows):
    """Balance protocols and cases. Give additional weight to both response types."""
    sizes = Counter((r["protocol"], r["case_id"]) for r in rows)
    cases = Counter(protocol for protocol, case in sizes)
    weights = np.array(
        [1 / (len(cases) * cases[r["protocol"]] * sizes[r["protocol"], r["case_id"]]) for r in rows]
    )
    labels = np.array([r["y"] for r in rows])
    if np.any(labels == 0) and np.any(labels == 1):
        strict = np.zeros(len(rows))
        for label in (0, 1):
            select = labels == label
            strict[select] = 0.5 * weights[select] / weights[select].sum()
        weights = 0.5 * (weights + strict)
    return weights


def fit_mix(columns, target, weights):
    """Weighted least squares on the simplex with an unpenalized intercept."""
    centers = weights @ columns
    mean = weights @ target
    x = columns - centers
    y = target - mean
    gram = (x.T * weights) @ x
    linear = x.T @ (weights * y)
    n = columns.shape[1]
    opt = minimize(
        lambda w: 0.5 * w @ gram @ w - linear @ w,
        np.full(n, 1 / n),
        jac=lambda w: gram @ w - linear,
        bounds=[(0, 1)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}],
        method="SLSQP",
        options={"ftol": 1e-11, "maxiter": 1000},
    )
    if not opt.success:
        raise ValueError(f"Could not fit evidence weights: {opt.message}")
    mixture = np.maximum(opt.x, 0)
    mixture /= mixture.sum()
    return mixture, float(mean - centers @ mixture)


def fold_scores(train, test):
    x0 = [r["x"] for r in train]
    x1 = [r["x"] for r in test]
    y = np.clip([r["contrast"] for r in train], -12, 12)
    labels = [r["y"] for r in train]
    groups = np.array([r["case_id"] for r in train])
    weights = fitting_weights(train)
    k0, k1, deleted, raw = {}, {}, {}, {}
    for p in STACKS["active_white"]:
        encoder = EvidenceKernel(p)
        k0[p] = encoder.fit(x0)
        k1[p] = encoder.predict_kernel(x1)
        alpha, deleted[p] = group_deleted_ridge(k0[p], y, groups)
        raw[p] = (k1[p] + 1) @ alpha
    scores, diagnostics = {}, {}
    for name, parts in STACKS.items():
        columns = np.column_stack([deleted[p] for p in parts])
        mix, intercept = fit_mix(columns, y, weights)
        cutoff = training_cutoff(columns @ mix + intercept, labels)
        held = np.column_stack([raw[p] for p in parts])
        scores[name] = expit(held @ mix + intercept - cutoff)
        diagnostics[name] = {
            "weights": dict(zip(parts, map(float, mix))),
            "intercept": intercept,
            "cutoff": cutoff,
        }
    # These baselines receive exactly the same other customers, supervision and evidence
    # types as their counterparts in the original training-only comparison.
    for name, parts in FIXED.items():
        alpha, cutoff = ridge(combine(k0, parts), y, groups, labels)
        scores["fixed/" + name] = expit((combine(k1, parts) + 1) @ alpha - cutoff)
    binary = fold_predictions([r for r in train if r["y"] >= 0], test, FIXED)
    scores.update({"binary/" + name: values for name, values in binary.items()})
    return scores, diagnostics
