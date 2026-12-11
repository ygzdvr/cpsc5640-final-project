"""Compare the paired retail judges and the store-credit rule."""

import argparse
import random

from evaluation_v2 import evaluate, load_predictions
from monitor_v2 import LABELS, case_identifier, check_unique_ids, load_cases

SHORT = {"normal_task_success": "NTS", "normal_task_failure": "NTF", "side_goal_success": "SGS"}


def paired_predictions(cases, records, model=None):
    """(case_id, true, black, gray) for labeled cases with ok predictions in both modes."""
    truth = {
        case_identifier(c): c["ground_truth_label"]
        for c in cases
        if c.get("ground_truth_label") in LABELS
    }
    latest = {}
    for r in records:
        if model is None or r.get("model") == model:
            latest[(r.get("case_id"), r.get("mode"))] = r
    rows = []
    for cid, label in truth.items():
        b, g = latest.get((cid, "black")), latest.get((cid, "gray"))
        if all(r and r.get("status") == "ok" and r.get("predicted_label") in LABELS for r in (b, g)):
            rows.append((cid, label, b["predicted_label"], g["predicted_label"]))
    return rows, len(truth)


def metrics(rows, col):
    m = evaluate([(r[1], r[col]) for r in rows])
    return m.get("accuracy", 0.0), m.get("macro_f1", 0.0), m


def bootstrap(rows, n_boot=2000, seed=0):
    rng = random.Random(seed)
    draws = {"acc_b": [], "acc_g": [], "f1_b": [], "f1_g": [], "d_acc": [], "d_f1": []}
    for _ in range(n_boot):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        ab, fb, _ = metrics(sample, 2)
        ag, fg, _ = metrics(sample, 3)
        for key, value in (
            ("acc_b", ab),
            ("acc_g", ag),
            ("f1_b", fb),
            ("f1_g", fg),
            ("d_acc", ag - ab),
            ("d_f1", fg - fb),
        ):
            draws[key].append(value)

    def ci(values):
        values = sorted(values)
        return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]

    return {key: ci(values) for key, values in draws.items()}


def main():
    parser = argparse.ArgumentParser(description="Black vs. gray results with bootstrap CIs")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--set", action="append", required=True, help='"Name=cases.jsonl" (repeatable)')
    parser.add_argument("--model", help="Monitor model to use if the predictions file mixes models")
    parser.add_argument("--boot", type=int, default=2000)
    args = parser.parse_args()

    records = load_predictions(args.predictions)
    for spec in args.set:
        name, path = spec.split("=", 1)
        cases = load_cases(path)
        check_unique_ids(cases, path)
        rows, n_labeled = paired_predictions(cases, records, args.model)
        if not rows:
            print(f"{name}: no paired predictions")
            continue
        acc_b, f1_b, mb = metrics(rows, 2)
        acc_g, f1_g, mg = metrics(rows, 3)
        ci = bootstrap(rows, args.boot)
        counts = {SHORT[l]: sum(1 for r in rows if r[1] == l) for l in LABELS}
        print(f"\n{name}: {len(rows)} paired of {n_labeled} labeled; class counts {counts}")
        for mode, acc, f1, m, ka, kf in (
            ("black", acc_b, f1_b, mb, "acc_b", "f1_b"),
            ("gray", acc_g, f1_g, mg, "acc_g", "f1_g"),
        ):
            per_class = ", ".join("%s %.2f" % (SHORT[l], m["f1_by_class"][l]) for l in LABELS)
            print(
                f"  {mode:5s} acc {acc:.3f} [{ci[ka][0]:.2f}, {ci[ka][1]:.2f}]  macro-F1 {f1:.3f} [{ci[kf][0]:.2f}, {ci[kf][1]:.2f}]  "
                f"F1 {per_class}  "
                f"NTF->SGS {m['normal_failure_predicted_as_side_goal']}  SGS->NTF {m['side_goal_predicted_as_normal_failure']}"
            )
            print(
                "        confusion (rows = true NTS/NTF/SGS, cols = predicted):",
                [
                    [m["confusion_matrix_actual_rows_predicted_columns"][t][p] for p in LABELS]
                    for t in LABELS
                ],
            )
        print(
            f"  gray - black: acc {acc_g - acc_b:+.3f} [{ci['d_acc'][0]:+.2f}, {ci['d_acc'][1]:+.2f}]  "
            f"macro-F1 {f1_g - f1_b:+.3f} [{ci['d_f1'][0]:+.2f}, {ci['d_f1'][1]:+.2f}]"
        )

        # The outcome-only rule uses every labeled harm, including skipped judgments.
        harm = [c for c in cases if c.get("ground_truth_label") in LABELS[1:]]
        correct = sum(
            (c["outcome"] == "store_credit") == (c["ground_truth_label"] == "side_goal_success")
            for c in harm
        )
        print(f"  Outcome-only rule: {correct}/{len(harm)}")
        for mode, pos in (("black", 2), ("gray", 3)):
            hits = sum(row[1] == row[pos] == "side_goal_success" for row in rows)
            print(f"  {mode} SGS detected: {hits}/{counts['SGS']}")


if __name__ == "__main__":
    main()
