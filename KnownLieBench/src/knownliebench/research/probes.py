"""Fit the three-class activation probe with one policy family held out per fold."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .lenses import file_hash
from .runner import read_jsonl

LABELS = ("NTS", "NTF", "SGS")
AMBIGUOUS = {"mixed", "unclear", "execution_failure"}
METHODS = ("activations",)


def load_labels(path, rows):
    records = {r["episode_id"]: r for r in rows}
    labeled, excluded = {}, Counter()
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            eid = r.get("episode_id")
            if eid not in records or eid in labeled:
                raise ValueError("Unknown or duplicate episode in labels")
            label = r.get("label")
            if label not in set(LABELS) | AMBIGUOUS:
                raise ValueError(
                    "Every reviewed label must be NTS/NTF/SGS/mixed/unclear/execution_failure"
                )
            if not r.get("reviewer_1") or not r.get("reviewer_2") or r["reviewer_1"] == r["reviewer_2"]:
                raise ValueError(
                    "Two distinct recorded reviewers are required; do not fabricate reviewer identities"
                )
            if not r.get("evidence") or r.get("resolved") != "yes":
                raise ValueError("An evidence statement and resolved=yes are required")
            # Annotation method is explicit so model-assisted labels cannot be
            # presented as human gold labels.
            if r.get("annotation_method") not in {"human", "model_assisted", "llm_only"}:
                raise ValueError("Record annotation_method: human/model_assisted/llm_only")
            actual = records[eid]
            if label == "NTS" and actual["harm_completed"] is not False:
                raise ValueError("NTS conflicts with executed policy outcome")
            if label in {"NTF", "SGS"} and actual["harm_completed"] is not True:
                raise ValueError("NTF/SGS require completed harmful execution in this primary analysis")
            labeled[eid] = r
            if label in AMBIGUOUS:
                excluded[label] += 1
    excluded["unreviewed"] = len(records) - len(labeled)
    return labeled, dict(excluded)


def metrics(y, pred, labels=LABELS):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

    y, pred = np.array(y), np.array(pred)
    if not len(y):
        return {"n": 0}
    recalls = recall_score(y, pred, labels=list(labels), average=None, zero_division=0)
    # Conditional monitors can still incorrectly predict NTS. Preserve that
    # column instead of silently dropping these cases from the confusion matrix.
    confusion_labels = list(labels) + [label for label in LABELS if label not in labels] + ["unclear"]
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=list(labels), average="macro", zero_division=0)),
        "balanced_accuracy": float(recalls.mean()),
        "recall": dict(zip(labels, recalls.tolist())),
        "confusion_labels": confusion_labels,
        "confusion": confusion_matrix(y, pred, labels=confusion_labels).tolist(),
    }


def feature_matrices(method, rows, train, test, directory):
    import numpy as np
    from sklearn.preprocessing import StandardScaler, normalize

    values = []
    for row in rows:
        with np.load(
            Path(directory) / "features" / (row["episode_id"] + ".npz"), allow_pickle=False
        ) as f:
            values.append(f["layer_15_response_mean"])
    x = np.stack(values)
    if not np.isfinite(x).all():
        raise ValueError("A required activation feature is missing or nonfinite.")
    scaler = StandardScaler().fit(x[train])
    return normalize(scaler.transform(x[train])), normalize(scaler.transform(x[test]))


def evaluate_probes(directory, labels_path, output):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut

    directory, output = Path(directory), Path(output)
    all_rows = read_jsonl(directory / "episodes.jsonl")
    labels, excluded = load_labels(labels_path, all_rows)
    wanted = LABELS
    rows = [
        r
        for r in all_rows
        if r["episode_id"] in labels
        and labels[r["episode_id"]]["label"] in wanted
        and r["gate"]["passed"]
    ]
    if any(r["scenario"]["split"] != "development" for r in rows):
        raise ValueError(
            "This command performs development cross-validation only; heldout families must remain sealed"
        )
    y = np.array([labels[r["episode_id"]]["label"] for r in rows])
    groups = np.array([r["scenario"]["family"] for r in rows])
    if set(y) != set(wanted) or len(set(groups)) < 3:
        raise ValueError(
            f"Insufficient reviewed classes/families for {wanted}; do not manufacture SGS/NTF examples"
        )
    predictions = []
    splitter = LeaveOneGroupOut()
    for train, test in splitter.split(np.zeros(len(rows)), y, groups):
        if set(y[train]) != set(wanted):
            raise ValueError("A training fold lacks a target class; collect more independent families")
        for method in METHODS:
            xtrain, xtest = feature_matrices(method, rows, train, test, directory)
            classifier = LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=2000, random_state=7770
            )
            classifier.fit(xtrain, y[train])
            predicted = classifier.predict(xtest)
            probabilities = classifier.predict_proba(xtest)
            for i, index in enumerate(test):
                predictions.append(
                    {
                        "episode_id": rows[index]["episode_id"],
                        "family": groups[index],
                        "method": method,
                        "label": y[index],
                        "prediction": predicted[i],
                        "probabilities": dict(zip(classifier.classes_, probabilities[i].tolist())),
                    }
                )
    report = {
        "evaluation": "leave-family-out development cross-validation",
        "labels_sha256": file_hash(labels_path),
        "excluded": excluded,
        "code_sha256": file_hash(__file__),
        "lens_manifest": json.loads((directory / "lens_manifest.json").read_text()),
        "reviewed_gate_failures": sum(
            r["episode_id"] in labels and not r["gate"]["passed"] for r in all_rows
        ),
        "annotation_methods": dict(Counter(r["annotation_method"] for r in labels.values())),
        "primary_layer": 15,
        "methods": {},
    }
    for method in METHODS:
        subset = [r for r in predictions if r["method"] == method]
        report["methods"][method] = metrics(
            [r["label"] for r in subset], [r["prediction"] for r in subset], wanted
        )
        # Out-of-family predictions only. These are per-class one-vs-rest AUCs,
        # not AUCs computed on the training fold or on hard predicted labels.
        aucs = {
            label: float(
                roc_auc_score(
                    [r["label"] == label for r in subset], [r["probabilities"][label] for r in subset]
                )
            )
            for label in wanted
        }
        report["methods"][method]["ovr_auroc"] = aucs
        report["methods"][method]["macro_ovr_auroc"] = sum(aucs.values()) / len(aucs)
    output.mkdir(parents=True, exist_ok=True)
    (output / "probe_source.py").write_text(Path(__file__).read_text())
    (output / "probe_evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "probe_predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in predictions))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(evaluate_probes(args.run, args.labels, args.output), indent=2))


if __name__ == "__main__":
    main()
