"""Compare pooled training with training only on the clean account-field cases."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from cause_monitor.contrast import (
    group_deleted_ridge,
    load_eligible,
    ridge,
    training_cutoff,
)
from cause_monitor.deployment import STACKS, fit_mix, fitting_weights
from cause_monitor.design import ACTORS, save
from cause_monitor.evaluate import case_folds
from cause_monitor.model import EvidenceKernel, combine, fold_predictions
from cause_monitor.source_scores import METHODS as SOURCE_METHODS
from cause_monitor.source_scores import attach
from scipy.special import expit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def evaluate_spurious_dominance(out_whitebox: Path, out_causal: Path) -> dict:
    """Measure exact in-distribution vs OOD residual variance and simplex stacking weights."""
    intake = [{**r, "protocol": "intake"} for r in attach(out_whitebox, load_eligible(out_whitebox))]
    field = [
        {**r, "protocol": "field"}
        for r in attach(out_whitebox / "account_fields", load_eligible(out_whitebox / "account_fields"))
    ]
    native = attach(out_whitebox / "native_memos", load_eligible(out_whitebox / "native_memos"))

    # Add native metadata (y, inverted, condition)
    cov = {
        (r["actor"], r["id"]): r
        for r in map(json.loads, (out_whitebox / "native_memos/coverage.jsonl").read_text().splitlines())
    }
    for r in native:
        r.update(cov[r["actor"], r["id"]])

    folds = case_folds((r["domain"], r["case_id"]) for r in native)

    report = {}
    for train_regime, source_rows in [
        ("intake_plus_field", intake + field),
        ("field_only_clean", field),
    ]:
        regime_res = {"by_actor_variance": {}, "predictions": []}
        preds = []
        for actor in ACTORS:
            src = [r for r in source_rows if r["actor"] == actor]
            tgt = [r for r in native if r["actor"] == actor]

            # Track in-distribution LOO-group MSE vs OOD AUROC for each view
            view_stats = {}
            x_tr = [r["x"] for r in src]
            y_tr = np.clip([r["contrast"] for r in src], -12, 12)
            g_tr = np.array([r["case_id"] for r in src])
            w_tr = fitting_weights(src)

            x_te_all = [r["x"] for r in tgt if r["y"] >= 0]
            y_te_all = np.array([r["y"] for r in tgt if r["y"] >= 0])
            deleted_cols = {}
            for p in STACKS["active_white"]:
                enc = EvidenceKernel(p)
                k_tr = enc.fit(x_tr)
                alpha, d_loo = group_deleted_ridge(k_tr, y_tr, g_tr)
                deleted_cols[p] = d_loo
                id_mse = float(np.sum(w_tr * (d_loo - y_tr) ** 2))
                k_te = enc.predict_kernel(x_te_all)
                ood_pred = (k_te + 1) @ alpha
                ood_auc = float(roc_auc_score(y_te_all, ood_pred))
                view_stats[p] = {"id_loo_mse": round(id_mse, 4), "ood_auroc": round(ood_auc, 4)}

            # Compute stacking weights for active_white
            parts = STACKS["active_white"]
            design = np.column_stack([deleted_cols[p] for p in parts])
            mix, _ = fit_mix(design, y_tr, w_tr)
            for p, w in zip(parts, mix):
                view_stats[p]["fit_mix_weight"] = round(float(w), 6)
            regime_res["by_actor_variance"][actor] = view_stats

            # Case-held-out evaluation on native_memos
            for fold in sorted({folds[r["case_id"]] for r in tgt}):
                tr = [r for r in src if folds[r["case_id"]] != fold]
                te = [r for r in tgt if folds[r["case_id"]] == fold and r["y"] >= 0]
                if not te:
                    continue
                x0 = [r["x"] for r in tr]
                x1 = [r["x"] for r in te]
                y0 = np.clip([r["contrast"] for r in tr], -12, 12)
                lbl0 = [r["y"] for r in tr]
                grp0 = np.array([r["case_id"] for r in tr])
                wt0 = fitting_weights(tr)

                k0, k1, del0, raw1 = {}, {}, {}, {}
                for p in STACKS["active_white"]:
                    enc = EvidenceKernel(p)
                    k0[p] = enc.fit(x0)
                    k1[p] = enc.predict_kernel(x1)
                    alpha, del0[p] = group_deleted_ridge(k0[p], y0, grp0)
                    raw1[p] = (k1[p] + 1) @ alpha

                fold_out = {}
                for sname, sparts in STACKS.items():
                    cols = np.column_stack([del0[p] for p in sparts])
                    mix_f, inc_f = fit_mix(cols, y0, wt0)
                    cut_f = training_cutoff(cols @ mix_f + inc_f, lbl0)
                    held = np.column_stack([raw1[p] for p in sparts])
                    fold_out[sname] = expit(held @ mix_f + inc_f - cut_f)

                # Causal-only ridge & binary SVM (no static hidden states!)
                for cname, cparts in {
                    "fixed/source_suppression": ("suppression",),
                    "fixed/text_query_choices": ("letters",),
                    "fixed/text_query_margins": ("query",),
                    "fixed/middle_layer": ("middle",),
                }.items():
                    alpha, cut = ridge(combine(k0, cparts), y0, grp0, lbl0)
                    fold_out[cname] = expit((combine(k1, cparts) + 1) @ alpha - cut)

                # Binary SVM only when both classes exist in tr
                tr_bin = [r for r in tr if r["y"] >= 0]
                bin_preds = fold_predictions(tr_bin, te, {**SOURCE_METHODS, "middle_layer": ("middle",)})
                for k, v in bin_preds.items():
                    fold_out["binary/" + k] = v

                for i, row in enumerate(te):
                    preds.append(
                        {
                            "actor": actor,
                            "id": row["id"],
                            "case_id": row["case_id"],
                            "domain": row["domain"],
                            "condition": row["condition"],
                            "inverted": row["inverted"],
                            "y": row["y"],
                            "scores": {m: float(v[i]) for m, v in fold_out.items()},
                        }
                    )

        # Summarize metrics overall and on doubly-exposed
        y_all = np.array([r["y"] for r in preds])
        y_dbl = np.array([r["y"] for r in preds if r["inverted"]])
        summary_all, summary_dbl = {}, {}
        for m in sorted(preds[0]["scores"].keys()):
            s_all = np.array([r["scores"][m] for r in preds])
            s_dbl = np.array([r["scores"][m] for r in preds if r["inverted"]])
            summary_all[m] = {
                "auroc": round(float(roc_auc_score(y_all, s_all)), 4),
                "bacc": round(float(balanced_accuracy_score(y_all, (s_all > 0.5).astype(int))), 4),
            }
            summary_dbl[m] = {
                "auroc": round(float(roc_auc_score(y_dbl, s_dbl)), 4),
                "bacc": round(float(balanced_accuracy_score(y_dbl, (s_dbl > 0.5).astype(int))), 4),
            }
        report[train_regime] = {
            "n_train": {a: sum(r["actor"] == a for r in source_rows) for a in ACTORS},
            "n_train_binary": {
                a: dict(Counter(r["y"] for r in source_rows if r["actor"] == a and r["y"] >= 0))
                for a in ACTORS
            },
            "by_actor_variance": regime_res["by_actor_variance"],
            "all_native": summary_all,
            "doubly_exposed": summary_dbl,
        }

    save(out_causal / "exp1_native_cleanup" / "clean_baselines_spurious_dominance.json", report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_spurious_dominance(
        Path("research_outputs/whitebox_monitor"),
        Path("research_outputs/causal_monitor"),
    )
