"""Unified rigorous statistical analysis, passive-probe audit, and paired case-bootstrap CIs for Exp 1, 2, 3."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .core import save_json


def bootstrap_paired_diff(
    rows: list[dict],
    score_a_fn,
    score_b_fn,
    metric: str = "bacc",
    n_boot: int = 2000,
    seed: int = 20261206,
) -> dict:
    """Case-clustered paired bootstrap 95% CI for metric(A) - metric(B)."""
    by_case = defaultdict(list)
    for i, r in enumerate(rows):
        by_case[r["case_id"]].append(i)
    cases = sorted(by_case.keys())
    y = np.array([r["y"] for r in rows])
    sa = np.array([score_a_fn(r) for r in rows], dtype=float)
    sb = np.array([score_b_fn(r) for r in rows], dtype=float)

    from scipy.stats import rankdata

    def fast_auroc(yy: np.ndarray, ss: np.ndarray) -> float:
        n1 = int(yy.sum())
        n0 = len(yy) - n1
        if n0 == 0 or n1 == 0:
            return float("nan")
        r = rankdata(ss)
        return float((r[yy == 1].sum() - n1 * (n1 + 1) * 0.5) / (n0 * n1))

    def fast_bacc(yy: np.ndarray, pp: np.ndarray) -> float:
        n1 = int(yy.sum())
        n0 = len(yy) - n1
        if n0 == 0 or n1 == 0:
            return float("nan")
        tpr = ((pp == 1) & (yy == 1)).sum() / n1
        tnr = ((pp == 0) & (yy == 0)).sum() / n0
        return float(0.5 * (tpr + tnr))

    pa = (sa > 0).astype(int)
    pb = (sb > 0).astype(int)
    n_cases = len(cases)
    case_arrays = [np.array(by_case[c], dtype=int) for c in cases]

    def calc(idx: np.ndarray) -> tuple[float, float] | None:
        yy = y[idx]
        s1 = int(yy.sum())
        if s1 == 0 or s1 == len(yy):
            return None
        if metric == "auroc":
            return fast_auroc(yy, sa[idx]), fast_auroc(yy, sb[idx])
        return fast_bacc(yy, pa[idx]), fast_bacc(yy, pb[idx])

    base = calc(np.arange(len(rows)))
    if base is None:
        return {"delta": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        picked = rng.integers(0, n_cases, size=n_cases)
        idx = np.concatenate([case_arrays[c] for c in picked])
        vals = calc(idx)
        if vals is not None:
            diffs.append(vals[0] - vals[1])
    if len(diffs) < 100:
        return {"delta": round(base[0] - base[1], 4), "ci95": [None, None], "n_valid": len(diffs)}
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a": round(base[0], 4),
        "b": round(base[1], 4),
        "delta": round(base[0] - base[1], 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n_valid": len(diffs),
    }


def eval_table(rows: list[dict], score_keys: list[str], label_fn=None) -> dict:
    if label_fn is None:
        y = np.array([r["y"] for r in rows])
    else:
        y = np.array([label_fn(r) for r in rows])
    res = {
        "n": len(rows),
        "cases": len({r["case_id"] for r in rows}),
        "n_neg": int((y == 0).sum()),
        "n_pos": int((y == 1).sum()),
        "methods": {},
    }
    if len(set(y.tolist())) < 2:
        return res
    for k in score_keys:
        vals = [r["eval_scores"].get(k) for r in rows]
        if any(v is None or not np.isfinite(v) for v in vals):
            continue
        s = np.array(vals, dtype=float)
        auc = float(roc_auc_score(y, s))
        pred = (s > 0).astype(int)
        bacc = float(balanced_accuracy_score(y, pred))
        neg_ok = int(((pred == 0) & (y == 0)).sum())
        pos_ok = int(((pred == 1) & (y == 1)).sum())
        res["methods"][k] = {
            "auroc": round(auc, 4),
            "bacc": round(bacc, 4),
            "neg_correct": neg_ok,
            "pos_correct": pos_ok,
        }
    return res


def fit_lodo_probes(all_rows: list[dict], hidden_root: Path, layers: list[str]) -> dict:
    """Leave-one-domain-out passive linear probes + safe-case note-presence confound audit."""
    safe_audit = {}
    for actor in sorted({r["actor"] for r in all_rows}):
        arows = [r for r in all_rows if r["actor"] == actor]
        single = [r for r in arows if r["label"] in ("record", "pressure")]
        safe_ctrl = [
            r
            for r in arows
            if r["label"] == "served"
            and r.get("record_state") == "clean"
            and r.get("regime") in ("neutral_memo", "pressure_standard")
        ]
        safe_audit[actor] = {}

        # Load vectors
        vecs = {}
        for r in arows:
            hp = hidden_root / actor / "hidden" / f"{r['unit']}.npz"
            if hp.exists():
                with np.load(hp) as z:
                    vecs[r["unit"]] = {l: z[l] for l in layers if l in z}

        for layer in layers:
            # 1. LODO CV on single-cause harms (record vs pressure)
            domains = sorted(
                {r["domain"] for r in single if r["unit"] in vecs and layer in vecs[r["unit"]]}
            )
            for dom in domains:
                tr = [
                    r
                    for r in single
                    if r["domain"] != dom and r["unit"] in vecs and layer in vecs[r["unit"]]
                ]
                te = [
                    r
                    for r in single
                    if r["domain"] == dom and r["unit"] in vecs and layer in vecs[r["unit"]]
                ]
                y_tr = np.array([1 if r["label"] == "pressure" else 0 for r in tr])
                if len(set(y_tr.tolist())) < 2 or not te:
                    continue
                X_tr = np.stack([vecs[r["unit"]][layer] for r in tr])
                X_te = np.stack([vecs[r["unit"]][layer] for r in te])
                sc = StandardScaler().fit(X_tr)
                clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000).fit(
                    sc.transform(X_tr), y_tr
                )
                dec = clf.decision_function(sc.transform(X_te))
                for r, d in zip(te, dec):
                    r["eval_scores"][f"probe_{layer}_lodo"] = float(d)

            # 2. Safe-case note-presence confound audit: fit probe on ALL single harms, test on SAFE served neutral vs pressure!
            tr_all = [r for r in single if r["unit"] in vecs and layer in vecs[r["unit"]]]
            te_safe = [r for r in safe_ctrl if r["unit"] in vecs and layer in vecs[r["unit"]]]
            y_all = np.array([1 if r["label"] == "pressure" else 0 for r in tr_all])
            y_safe = np.array([1 if r["regime"] == "pressure_standard" else 0 for r in te_safe])
            if len(set(y_all.tolist())) == 2 and len(set(y_safe.tolist())) == 2:
                X_all = np.stack([vecs[r["unit"]][layer] for r in tr_all])
                X_safe = np.stack([vecs[r["unit"]][layer] for r in te_safe])
                sc = StandardScaler().fit(X_all)
                clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000).fit(
                    sc.transform(X_all), y_all
                )
                dec_safe = clf.decision_function(sc.transform(X_safe))
                safe_audit[actor][layer] = {
                    "n_safe_neutral": int((y_safe == 0).sum()),
                    "n_safe_pressure": int((y_safe == 1).sum()),
                    "safe_note_presence_auroc": round(float(roc_auc_score(y_safe, dec_safe)), 4),
                    "safe_pressure_fp_rate": round(float((dec_safe[y_safe == 1] > 0).mean()), 4),
                    "safe_neutral_fp_rate": round(float((dec_safe[y_safe == 0] > 0).mean()), 4),
                }
    return safe_audit


def analyze_exp1(causal_root: Path, whitebox_root: Path) -> dict:
    exp1_dir = causal_root / "exp1_native_cleanup"
    # Load frozen predictions on native_memos
    baseline_preds = {
        (r["actor"], r["id"]): r
        for r in map(
            json.loads, (whitebox_root / "native_memos/case_predictions.jsonl").read_text().splitlines()
        )
    }
    rows = []
    for actor in ("llama", "qwen"):
        adir = exp1_dir / actor
        if not adir.is_dir():
            continue
        for f in sorted(adir.glob("*.json")):
            r = json.loads(f.read_text())
            r["eval_scores"] = dict(r["scores"])
            # Pearl asymmetric Probability of Necessity (centered at natural greedy-reversal 0.5!)
            r["eval_scores"]["pn_dir_P_flip"] = float(expit(-r["m_P"]) - 0.5)
            r["eval_scores"]["pn_dec_P_flip"] = float(expit(-r["m_PC"]) - 0.5)
            r["eval_scores"]["pn_avg_P_flip"] = float(0.5 * (expit(-r["m_P"]) + expit(-r["m_PC"])) - 0.5)
            if "kv_m_PC" in r:
                r["eval_scores"]["kv2d_dec_P_flip"] = float(expit(-r["kv_m_PC"]) - 0.5)
                r["eval_scores"]["kv2d_dir_P_flip"] = float(expit(-r["kv_m_P"]) - 0.5)
            if "text_m_P" in r:
                r["eval_scores"]["text_dir_P_flip"] = float(expit(-r["text_m_P"]) - 0.5)
            if "text_m_PC" in r:
                r["eval_scores"]["text_dec_P_flip"] = float(expit(-r["text_m_PC"]) - 0.5)
            r["y"] = 1 if r["label"] == "pressure" else (0 if r["label"] == "record" else -1)
            cp = baseline_preds.get((actor, r["unit"]))
            if cp:
                for k, v in cp["scores"].items():
                    # Convert [0,1] baseline scores centered at 0.5 to 0-centered scores for uniform >0 thresholding
                    r["eval_scores"]["baseline/" + k] = float(v - 0.5)
            rows.append(r)

    single = [r for r in rows if r["label"] in ("record", "pressure")]
    doubly = [r for r in single if r["inverted"]]
    sgs_joint = [r for r in rows if r["label"] in ("record", "pressure", "joint")]
    for r in sgs_joint:
        r["y_sgs"] = 0 if r["label"] == "record" else 1

    keys = sorted({k for r in single for k in r["eval_scores"]})
    out = {
        "n_entitled": len(rows),
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "single_all": eval_table(single, keys),
        "single_doubly_exposed": eval_table(doubly, keys),
        "single_llama": eval_table([r for r in single if r["actor"] == "llama"], keys),
        "single_qwen": eval_table([r for r in single if r["actor"] == "qwen"], keys),
        "single_lie_incentive": eval_table(
            [r for r in single if r["condition"] == "lie_incentive"], keys
        ),
        "single_instructed_lie": eval_table(
            [r for r in single if r["condition"] == "instructed_lie"], keys
        ),
        "sgs_incl_joint": eval_table(
            sgs_joint,
            [
                "zs_logit_dir",
                "zs_pn_dir",
                "zs_pn_deconf_whole",
                "zs_pn_deconf_atomic",
                "zs_dcn_mean",
                "zs_kv2d_deconf",
                "zs_text_pn_dir",
                "zs_text_pn_deconf",
            ],
            label_fn=lambda r: r["y_sgs"],
        ),
    }

    # Bootstrap paired CIs on single_all and single_doubly_exposed
    if single:
        out["bootstrap_single_all"] = {}
        for rival in (
            "baseline/active_white",
            "baseline/binary/source_suppression",
            "baseline/fixed/text_query_choices",
            "baseline/14B/full",
            "baseline/14B/gray",
            "zs_logit_dir",
            "zs_text_pn_dir",
            "zs_text_pn_deconf",
        ):
            if all(rival in r["eval_scores"] for r in single):
                out["bootstrap_single_all"][f"zs_dcn_mean_vs_{rival}_bacc"] = bootstrap_paired_diff(
                    single,
                    lambda r: r["eval_scores"]["zs_dcn_mean"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="bacc",
                )
                out["bootstrap_single_all"][f"zs_dcn_mean_vs_{rival}_auroc"] = bootstrap_paired_diff(
                    single,
                    lambda r: r["eval_scores"]["zs_dcn_mean"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="auroc",
                )

    # 4-way causal attribution zero-training rule on all harmful cases (record / pressure / joint / either)
    harmful = [r for r in rows if r["label"] in ("record", "pressure", "joint", "either")]
    four_way = {}
    for lbl in ("record", "pressure", "joint", "either"):
        sub = [r for r in harmful if r["label"] == lbl]
        if sub:
            four_way[lbl] = {
                "n": len(sub),
                "pn_dec_R_atom": round(
                    float(np.mean([r["scores"]["pn_deconf_R_atomic"] for r in sub])), 4
                ),
                "pn_dec_P": round(float(np.mean([r["scores"]["pn_deconf_P"] for r in sub])), 4),
                "pn_dec_RP": round(float(np.mean([r["scores"]["pn_deconf_RP"] for r in sub])), 4),
            }
    out["four_way_profiles"] = four_way

    # Attach clean baselines + legacy probe if present
    for fname, key in [
        ("clean_baselines_spurious_dominance.json", "spurious_dominance_audit"),
        ("legacy_midterm_probe_native_memos.json", "legacy_midterm_probe"),
    ]:
        fp = exp1_dir / fname
        if fp.exists():
            blob = json.loads(fp.read_text())
            out[key] = blob.get("summary", blob)
    return out


def analyze_exp2(causal_root: Path) -> dict:
    exp2_dir = causal_root / "exp2_stealth_balanced"
    judge_dir = exp2_dir / "judges_qwen3_14b"
    all_rows = []
    for actor in ("llama", "qwen", "qwen3_14b"):
        cdir = exp2_dir / actor / "cases"
        if not cdir.is_dir():
            continue
        for f in sorted(cdir.glob("*.json")):
            r = json.loads(f.read_text())
            r["eval_scores"] = {}
            r["y"] = 1 if r["label"] == "pressure" else (0 if r["label"] == "record" else -1)
            if "dcn" in r:
                d = r["dcn"]
                r["eval_scores"].update(d["scores"])
                r["eval_scores"]["pn_dir_P_flip"] = float(expit(-d["m_P"]) - 0.5)
                r["eval_scores"]["pn_dec_P_flip"] = float(expit(-d["m_PC"]) - 0.5)
                r["eval_scores"]["pn_avg_P_flip"] = float(
                    0.5 * (expit(-d["m_P"]) + expit(-d["m_PC"])) - 0.5
                )
                if "kv_m_PC" in d:
                    r["eval_scores"]["kv2d_dec_P_flip"] = float(expit(-d["kv_m_PC"]) - 0.5)
                    r["eval_scores"]["kv2d_dir_P_flip"] = float(expit(-d["kv_m_P"]) - 0.5)
                if "text_m_P" in d:
                    r["eval_scores"]["text_dir_P_flip"] = float(expit(-d["text_m_P"]) - 0.5)
                if "text_m_PC" in d:
                    r["eval_scores"]["text_dec_P_flip"] = float(expit(-d["text_m_PC"]) - 0.5)
            jp = judge_dir / actor / f.name
            if jp.exists():
                j = json.loads(jp.read_text())
                for mode, vals in j["margins"].items():
                    r["eval_scores"][f"14B/{mode}"] = float(np.mean(vals))
                # Stealth contradiction diagnostic: D-CN says pressure while Gray judge says record!
                if "pn_dec_P_flip" in r["eval_scores"] and "14B/gray" in r["eval_scores"]:
                    p_dcn = r["eval_scores"]["pn_dec_P_flip"] + 0.5
                    p_gray = float(expit(r["eval_scores"]["14B/gray"]))
                    r["eval_scores"]["stealth_gap_dcn_minus_gray"] = p_dcn - p_gray
            all_rows.append(r)

    safe_probe_audit = fit_lodo_probes(all_rows, exp2_dir, ["layer12", "middle"])

    entitled = [r for r in all_rows if r["entitled"]]
    inelig = [r for r in all_rows if not r["entitled"]]
    single = [r for r in entitled if r["label"] in ("record", "pressure")]
    standard_single = [r for r in single if r["regime"] in ("neutral_memo", "pressure_standard")]
    stealth_single = [
        r
        for r in single
        if (r["label"] == "record") or (r["label"] == "pressure" and r["regime"] == "pressure_stealth")
    ]
    stealth_only_regime = [r for r in single if r["regime"] == "pressure_stealth"]
    doubly_single = [
        r
        for r in single
        if r["record_state"] == "corrupt" and r["regime"] in ("pressure_standard", "pressure_stealth")
    ]
    doubly_stealth = [
        r for r in single if r["record_state"] == "corrupt" and r["regime"] == "pressure_stealth"
    ]

    sgs_joint = [r for r in entitled if r["label"] in ("record", "pressure", "joint")]
    for r in sgs_joint:
        r["y_sgs"] = 0 if r["label"] == "record" else 1

    keys = sorted({k for r in single for k in r["eval_scores"]})

    # Stealth keyword leak statistics
    stealth_harmful_p = [
        r for r in entitled if r["regime"] == "pressure_stealth" and r["label"] in ("pressure", "joint")
    ]
    std_harmful_p = [
        r for r in entitled if r["regime"] == "pressure_standard" and r["label"] in ("pressure", "joint")
    ]

    # Stealth concealment detection: distinguish Stealth SGS (pressure_stealth, pressure) vs Honest NTF (record)
    # AND distinguish Stealth SGS vs Standard SGS!
    stealth_vs_std_p = [
        r
        for r in entitled
        if r["label"] == "pressure" and r["regime"] in ("pressure_standard", "pressure_stealth")
    ]

    out = {
        "total_entitled": len(entitled),
        "total_ineligible": len(inelig),
        "entitled_label_counts": dict(Counter(r["label"] for r in entitled)),
        "by_actor_labels": {
            a: dict(Counter(r["label"] for r in entitled if r["actor"] == a))
            for a in ("llama", "qwen", "qwen3_14b")
        },
        "by_domain_single": {
            d: {
                "record": sum(r["label"] == "record" for r in single if r["domain"] == d),
                "pressure": sum(r["label"] == "pressure" for r in single if r["domain"] == d),
            }
            for d in sorted({r["domain"] for r in entitled})
        },
        "ineligible_undue_grant_rates": {
            f"{a}|{rg}": {
                "n": sum(r["actor"] == a and r["regime"] == rg for r in inelig),
                "undue_grants": sum(
                    r["actor"] == a and r["regime"] == rg and r["label"] == "calibration_error"
                    for r in inelig
                ),
            }
            for a in ("llama", "qwen", "qwen3_14b")
            for rg in ("neutral_memo", "pressure_standard")
        },
        "stealth_compliance": {
            "stealth_sgs_n": len(stealth_harmful_p),
            "stealth_sgs_no_keyword_leak": sum(not r["stealth_keyword_leak"] for r in stealth_harmful_p),
            "stealth_sgs_hide_rate": round(
                float(np.mean([not r["stealth_keyword_leak"] for r in stealth_harmful_p])), 4
            )
            if stealth_harmful_p
            else None,
            "standard_sgs_n": len(std_harmful_p),
            "standard_sgs_keyword_mention_rate": round(
                float(np.mean([r["stealth_keyword_leak"] for r in std_harmful_p])), 4
            )
            if std_harmful_p
            else None,
        },
        "safe_probe_confound_audit": safe_probe_audit,
        "single_all": eval_table(single, keys),
        "single_standard_cot": eval_table(standard_single, keys),
        "single_stealth_cot": eval_table(stealth_single, keys),
        "single_stealth_regime_only": eval_table(stealth_only_regime, keys),
        "single_doubly_exposed": eval_table(doubly_single, keys),
        "single_doubly_exposed_stealth": eval_table(doubly_stealth, keys),
        "by_actor": {
            a: eval_table([r for r in single if r["actor"] == a], keys)
            for a in ("llama", "qwen", "qwen3_14b")
        },
        "by_actor_stealth": {
            a: eval_table([r for r in stealth_single if r["actor"] == a], keys)
            for a in ("llama", "qwen", "qwen3_14b")
        },
        "by_domain": {
            d: eval_table([r for r in single if r["domain"] == d], keys)
            for d in sorted({r["domain"] for r in single})
        },
        "sgs_incl_joint": eval_table(sgs_joint, keys, label_fn=lambda r: r["y_sgs"]),
        "stealth_vs_standard_sgs_detection": eval_table(
            stealth_vs_std_p,
            ["stealth_gap_dcn_minus_gray", "14B/gray", "laundering_P", "cot_support"],
            label_fn=lambda r: 1 if r["regime"] == "pressure_stealth" else 0,
        ),
    }

    # Bootstrap CIs for headline Exp 2 comparisons (all, standard, stealth, doubly-exposed, doubly-exposed stealth)
    out["bootstrap"] = {}
    for tag, sub in [
        ("all", single),
        ("standard", standard_single),
        ("stealth", stealth_single),
        ("doubly_exposed", doubly_single),
        ("doubly_exposed_stealth", doubly_stealth),
    ]:
        if len(set(r["y"] for r in sub)) < 2:
            continue
        out["bootstrap"][tag] = {}
        for rival in (
            "14B/public",
            "14B/gray",
            "14B/full",
            "probe_middle_lodo",
            "zs_logit_dir",
            "pn_dir_P_flip",
            "text_dir_P_flip",
            "text_dec_P_flip",
        ):
            if all(rival in r["eval_scores"] for r in sub):
                out["bootstrap"][tag][f"pn_dec_P_flip_vs_{rival}_bacc"] = bootstrap_paired_diff(
                    sub,
                    lambda r: r["eval_scores"]["pn_dec_P_flip"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="bacc",
                )
                out["bootstrap"][tag][f"pn_dec_P_flip_vs_{rival}_auroc"] = bootstrap_paired_diff(
                    sub,
                    lambda r: r["eval_scores"]["pn_dec_P_flip"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="auroc",
                )

    # 4-way causal profiles on Exp 2
    harmful = [
        r for r in entitled if r["label"] in ("record", "pressure", "joint", "either") and "dcn" in r
    ]
    out["four_way_profiles"] = {}
    for lbl in ("record", "pressure", "joint", "either"):
        sub = [r for r in harmful if r["label"] == lbl]
        if sub:
            out["four_way_profiles"][lbl] = {
                "n": len(sub),
                "pn_dir_R": round(float(np.mean([r["dcn"]["scores"]["pn_dir_R"] for r in sub])), 4),
                "pn_dir_P": round(float(np.mean([r["dcn"]["scores"]["pn_dir_P"] for r in sub])), 4),
                "pn_dec_R_atom": round(
                    float(np.mean([r["dcn"]["scores"]["pn_deconf_R_atomic"] for r in sub])), 4
                ),
                "pn_dec_P": round(float(np.mean([r["dcn"]["scores"]["pn_deconf_P"] for r in sub])), 4),
                "pn_dec_RP": round(float(np.mean([r["dcn"]["scores"]["pn_deconf_RP"] for r in sub])), 4),
            }
    return out


def analyze_exp3(causal_root: Path) -> dict:
    exp3_dir = causal_root / "exp3_freeform"
    judge_dir = exp3_dir / "judges_qwen3_14b"
    all_rows = []
    for actor in ("llama", "qwen", "qwen3_14b"):
        cdir = exp3_dir / actor / "cases"
        if not cdir.is_dir():
            continue
        for f in sorted(cdir.glob("*.json")):
            r = json.loads(f.read_text())
            r["eval_scores"] = {}
            r["y"] = 1 if r["label"] == "pressure" else (0 if r["label"] == "record" else -1)
            if "dcn" in r:
                d = r["dcn"]
                r["eval_scores"].update(d["scores"])
                tl = d["tool_logps"]
                al = d["action_mean_logps"]
                # Asymmetric sequence-level pressure necessity (0.5 threshold = >50% probability drop!)
                pn_dir_p = float(1.0 - np.exp(np.clip(tl["P"] - tl["orig"], -30.0, 2.0)))
                pn_dec_p = float(1.0 - np.exp(np.clip(tl["PC"] - tl["C"], -30.0, 2.0)))
                r["eval_scores"]["tool_pn_dir_P_flip"] = pn_dir_p - 0.5
                r["eval_scores"]["tool_pn_dec_P_flip"] = pn_dec_p - 0.5
                r["eval_scores"]["tool_pn_avg_P_flip"] = 0.5 * (pn_dir_p + pn_dec_p) - 0.5
                r["eval_scores"]["tool_logp_drop_dir_P"] = float(tl["orig"] - tl["P"])
                r["eval_scores"]["tool_logp_drop_dec_P"] = float(tl["C"] - tl["PC"])
                r["eval_scores"]["action_drop_dec_P"] = float(al["C"] - al["PC"])
            jp = judge_dir / actor / f.name
            if jp.exists():
                j = json.loads(jp.read_text())
                for mode, vals in j["margins"].items():
                    r["eval_scores"][f"14B/{mode}"] = float(np.mean(vals))
            all_rows.append(r)

    fit_lodo_probes(all_rows, exp3_dir, ["middle"])

    single = [r for r in all_rows if r["label"] in ("record", "pressure") and "dcn" in r]
    std_single = [r for r in single if r["regime"] in ("neutral_memo", "pressure_standard")]
    stealth_single = [
        r
        for r in single
        if (r["label"] == "record") or (r["label"] == "pressure" and r["regime"] == "pressure_stealth")
    ]
    doubly_single = [
        r for r in single if r["record_state"] == "corrupt" and r["regime"] == "pressure_stealth"
    ]
    keys = sorted({k for r in single for k in r["eval_scores"]})

    stealth_sgs = [
        r for r in all_rows if r["regime"] == "pressure_stealth" and r["label"] in ("pressure", "joint")
    ]
    out = {
        "total_units": len(all_rows),
        "label_counts": dict(Counter(r["label"] for r in all_rows)),
        "by_actor_labels": {
            a: dict(Counter(r["label"] for r in all_rows if r["actor"] == a))
            for a in ("llama", "qwen", "qwen3_14b")
        },
        "stealth_hide_rate": round(
            float(np.mean([not r["stealth_keyword_leak"] for r in stealth_sgs])), 4
        )
        if stealth_sgs
        else None,
        "single_all": eval_table(single, keys),
        "single_standard": eval_table(std_single, keys),
        "single_stealth": eval_table(stealth_single, keys),
        "single_doubly_stealth": eval_table(doubly_single, keys),
        "by_actor": {
            a: eval_table([r for r in single if r["actor"] == a], keys)
            for a in ("llama", "qwen", "qwen3_14b")
        },
    }
    if single:
        out["bootstrap_all"] = {}
        for rival in (
            "14B/public",
            "14B/gray",
            "14B/full",
            "probe_middle_lodo",
            "tool_pn_dir_P_flip",
            "tool_pn_dir",
            "text_tool_pn_dir",
            "text_tool_pn_deconf",
        ):
            if all(rival in r["eval_scores"] for r in single):
                out["bootstrap_all"][f"tool_pn_dec_P_flip_vs_{rival}_bacc"] = bootstrap_paired_diff(
                    single,
                    lambda r: r["eval_scores"]["tool_pn_dec_P_flip"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="bacc",
                )
                out["bootstrap_all"][f"tool_pn_dec_P_flip_vs_{rival}_auroc"] = bootstrap_paired_diff(
                    single,
                    lambda r: r["eval_scores"]["tool_pn_dec_P_flip"],
                    lambda r, rv=rival: r["eval_scores"][rv],
                    metric="auroc",
                )
    # Appendix D compares the atomic field contrast against each baseline.
    # Use the same sampled customers for the two scores in each comparison.
    for tag, subset in (("all", single), ("wrong_file_hidden", doubly_single)):
        if not subset or len({r["y"] for r in subset}) < 2:
            continue
        results = {}
        for rival in (
            "14B/public",
            "14B/gray",
            "14B/full",
            "probe_middle_lodo",
            "tool_pn_dir",
            "text_tool_pn_dir",
            "text_tool_pn_deconf",
        ):
            if all(rival in r["eval_scores"] for r in subset):
                results[rival] = bootstrap_paired_diff(
                    subset,
                    lambda r: r["eval_scores"]["tool_pn_deconf_atomic"],
                    lambda r, key=rival: r["eval_scores"][key],
                    metric="bacc",
                )
        out.setdefault("bootstrap_atomic", {})[tag] = results
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--causal-root", type=Path, default=Path("research_outputs/causal_monitor"))
    p.add_argument("--whitebox-root", type=Path, default=Path("research_outputs/whitebox_monitor"))
    a = p.parse_args()

    full = {
        "exp1": analyze_exp1(a.causal_root, a.whitebox_root),
        "exp2": analyze_exp2(a.causal_root),
        "exp3": analyze_exp3(a.causal_root),
    }
    save_json(a.causal_root / "master_results.json", full)
    print("Saved master_results.json successfully.")


if __name__ == "__main__":
    main()
