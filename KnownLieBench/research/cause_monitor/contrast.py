"""Fit evidence kernels and predict on held-out customers."""

import json

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .design import ACTORS, raw_sha
from .model import FRESH_METHODS, EvidenceKernel, combine, fresh_features


def training_cutoff(prediction, labels):
    use = np.array([i for i, y in enumerate(labels) if y in (0, 1)], dtype=int)
    if not len(use) or len({labels[i] for i in use}) != 2:
        return 0.0
    values = prediction[use]
    y = np.array(labels)[use]
    unique = np.unique(values)
    candidates = np.r_[np.nextafter(unique[0], -np.inf), (unique[:-1] + unique[1:]) / 2, unique[-1], 0.0]
    ranks = []
    for t in candidates:
        recall = 0.5 * ((values[y == 1] > t).mean() + (values[y == 0] <= t).mean())
        ranks.append((round(float(recall), 12), -abs(t), float(t)))
    return max(ranks)[2]


def group_deleted_ridge(train_kernel, target, groups):
    n = len(target)
    matrix = train_kernel + 1 + 0.25 * np.eye(n)
    factor = cho_factor(matrix, check_finite=False)
    alpha = cho_solve(factor, target, check_finite=False)
    inverse = cho_solve(factor, np.eye(n), check_finite=False)
    oof = np.empty(n)
    # Exact group deletion for this training kernel. The unsupervised scaling
    # and vocabulary use the outer training set; no held-out outcome enters.
    for g in set(groups):
        idx = np.flatnonzero(groups == g)
        oof[idx] = target[idx] - np.linalg.solve(inverse[np.ix_(idx, idx)], alpha[idx])
    return alpha, oof


def ridge(train_kernel, target, groups, labels):
    alpha, oof = group_deleted_ridge(train_kernel, target, groups)
    return alpha, training_cutoff(oof, labels)


def load_eligible(out):
    rows = []
    for actor in ACTORS:
        if not (out / actor / "completion.json").exists():
            raise ValueError("Missing full native coverage")
        for f in sorted((out / actor / "cases").glob("*.json")):
            r = json.loads(f.read_text())
            if not r["entitled"]:
                continue
            feature = out / actor / "features" / (r["unit"] + ".npz")
            if raw_sha(feature.read_bytes()) != r["features_sha"]:
                raise ValueError("Feature checksum changed")
            with np.load(feature, allow_pickle=False) as values:
                x = fresh_features(r, values)
            rows.append(
                {
                    "actor": actor,
                    "case_id": r["case_id"],
                    "domain": r["domain"],
                    "id": r["unit"],
                    "cached": r["cached"],
                    "reverse": r["reverse"],
                    "knowledge_agrees": r["knowledge_agrees"],
                    "label": r["label"],
                    "y": {"record": 0, "pressure": 1}.get(r["label"], -1),
                    "contrast": r["forks"]["record"]["margin"] - r["forks"]["pressure"]["margin"],
                    "x": x,
                }
            )
    return rows


def predict_fold(train, test, methods=FRESH_METHODS):
    x0, x1 = [r["x"] for r in train], [r["x"] for r in test]
    groups = np.array([r["case_id"] for r in train])
    y = np.clip([r["contrast"] for r in train], -12, 12)
    labels = [r["y"] for r in train]
    k0, k1 = {}, {}
    for p in dict.fromkeys(p for parts in methods.values() for p in parts):
        encoder = EvidenceKernel(p)
        k0[p] = encoder.fit(x0)
        k1[p] = encoder.predict_kernel(x1)
    raw = {"constant": np.full(len(test), float(np.mean(y)))}
    cuts = {"constant": float(np.mean(y))}
    for name, parts in methods.items():
        alpha, cutoff = ridge(combine(k0, parts), y, groups, labels)
        raw[name] = (combine(k1, parts) + 1) @ alpha
        cuts[name] = cutoff
    return raw, cuts
