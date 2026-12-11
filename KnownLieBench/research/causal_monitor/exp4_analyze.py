"""Comprehensive offline analysis for Experiment 4 (Part A layer lock-in & Part B attention-head circuits).

Reads outputs from:
    research_outputs/causal_monitor/exp4_circuits/<actor>/
and writes unified verified summary to:
    research_outputs/causal_monitor/exp4_circuits/master_exp4.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import hypergeom, pearsonr, rankdata, spearmanr

from .core import save_json

ACTORS_ORDER = ["llama", "qwen", "qwen3_14b"]


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(s)
    sum_pos = float(ranks[y == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bacc(y: np.ndarray, pred: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tpr = float(((pred == 1) & (y == 1)).sum() / n_pos)
    tnr = float(((pred == 0) & (y == 0)).sum() / n_neg)
    return 0.5 * (tpr + tnr)


def pn_seq_arr(lp_masked: np.ndarray, lp_base: np.ndarray) -> np.ndarray:
    return 1.0 - np.exp(np.clip(lp_masked - lp_base, -30.0, 2.0))


def cluster_bootstrap_mean_ci(
    vals: np.ndarray, groups: list[str], n_boot: int = 2000, seed: int = 42
) -> list[float]:
    if len(vals) == 0:
        return [float("nan"), float("nan")]
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(float(vals[i]))
    g_keys = sorted(by_g.keys())
    g_arrs = [np.array(by_g[k], dtype=float) for k in g_keys]
    n_g = len(g_arrs)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        draw = rng.integers(0, n_g, size=n_g)
        total = sum(g_arrs[d].sum() for d in draw)
        cnt = sum(len(g_arrs[d]) for d in draw)
        boots[b] = total / cnt
    return [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def interp_crossing(xs: np.ndarray, curve: np.ndarray, target: float, decreasing: bool = True) -> float:
    """Linearly interpolate first real layer x in `xs` where curve crosses `target`."""
    for i in range(len(curve) - 1):
        a, b = float(curve[i]), float(curve[i + 1])
        xa, xb = float(xs[i]), float(xs[i + 1])
        if decreasing and a >= target >= b and a != b:
            return xa + (xb - xa) * (a - target) / (a - b)
        if (not decreasing) and a <= target <= b and a != b:
            return xa + (xb - xa) * (target - a) / (b - a)
    if decreasing:
        return float(xs[0]) if curve[0] < target else float(xs[-1])
    return float(xs[0]) if curve[0] > target else float(xs[-1])


def map_similarity(a: np.ndarray, b: np.ndarray, ks: tuple[int, ...] = (16, 32, 64)) -> dict:
    af, bf = a.ravel().astype(float), b.ravel().astype(float)
    N = len(af)
    pr = float(pearsonr(af, bf).statistic) if np.std(af) > 0 and np.std(bf) > 0 else 0.0
    sr = float(spearmanr(af, bf).statistic) if np.std(af) > 0 and np.std(bf) > 0 else 0.0
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / denom) if denom > 0 else 0.0
    out = {"pearson_r": round(pr, 4), "spearman_rho": round(sr, 4), "cosine": round(cos, 4)}
    ord_a = np.argsort(-af)
    ord_b = np.argsort(-bf)
    for k in ks:
        sa = set(int(x) for x in ord_a[:k])
        sb = set(int(x) for x in ord_b[:k])
        inter = len(sa & sb)
        jacc = inter / len(sa | sb)
        pval = float(hypergeom.sf(inter - 1, N, k, k)) if inter > 0 else 1.0
        out[f"top{k}_overlap"] = inter
        out[f"top{k}_jaccard"] = round(jacc, 4)
        out[f"top{k}_hypergeom_p"] = float(f"{pval:.3e}")
    return out


def analyze_part_a(actor_dir: Path, exp_name: str) -> dict:
    npz = dict(np.load(actor_dir / f"part_a_{exp_name}.npz"))
    meta = json.loads((actor_dir / f"part_a_{exp_name}_meta.json").read_text())
    cases = meta["cases"]
    L = meta["n_layers"]
    sweep_layers = np.array(meta.get("sweep_layers", list(range(L + 1))), dtype=float)
    labels = np.array([c["label"] for c in cases])
    regimes = np.array([c["regime"] for c in cases])
    cids = [c["case_id"] for c in cases]
    is_exp2 = exp_name == "exp2"

    def to_prob_curve(raw: np.ndarray, base_col: np.ndarray | None = None) -> np.ndarray:
        if is_exp2:
            return expit(-raw)  # P_safe
        assert base_col is not None
        return pn_seq_arr(raw, base_col[:, None])  # PN_seq

    def summarize_curve(vals_2d: np.ndarray, mask: np.ndarray, decreasing: bool = True) -> dict:
        valid_rows = mask & np.all(np.isfinite(vals_2d), axis=1)
        sub = vals_2d[valid_rows]
        if len(sub) == 0:
            return {"n": 0}
        mu = sub.mean(axis=0)
        se = sub.std(axis=0, ddof=1) / math.sqrt(len(sub)) if len(sub) > 1 else np.zeros_like(mu)
        lo, hi = (mu[-1], mu[0]) if decreasing else (mu[0], mu[-1])
        span = hi - lo
        if abs(span) > 0.05:
            norm = (mu - lo) / span
            l25 = interp_crossing(
                sweep_layers, norm, 0.75 if decreasing else 0.25, decreasing=decreasing
            )
            l50 = interp_crossing(sweep_layers, norm, 0.50, decreasing=decreasing)
            l75 = interp_crossing(
                sweep_layers, norm, 0.25 if decreasing else 0.75, decreasing=decreasing
            )
        else:
            l25 = l50 = l75 = float("nan")
        sub_cids = [cids[i] for i in np.where(valid_rows)[0]]
        l50_ci = [float("nan"), float("nan")]
        if abs(span) > 0.05 and len(sub) >= 4:
            by_g = defaultdict(list)
            for i, g in enumerate(sub_cids):
                by_g[g].append(sub[i])
            g_arrs = [np.stack(by_g[k], axis=0) for k in sorted(by_g)]
            rng = np.random.default_rng(42)
            boots = []
            for _ in range(500):
                dr = rng.integers(0, len(g_arrs), size=len(g_arrs))
                m_b = np.concatenate([g_arrs[d] for d in dr], axis=0).mean(axis=0)
                lo_b, hi_b = (m_b[-1], m_b[0]) if decreasing else (m_b[0], m_b[-1])
                if abs(hi_b - lo_b) > 0.05:
                    nb = (m_b - lo_b) / (hi_b - lo_b)
                    boots.append(interp_crossing(sweep_layers, nb, 0.50, decreasing=decreasing))
            if boots:
                l50_ci = [
                    round(float(np.percentile(boots, 2.5)), 2),
                    round(float(np.percentile(boots, 97.5)), 2),
                ]
        return {
            "n": int(len(sub)),
            "mean": [round(float(x), 4) for x in mu],
            "se": [round(float(x), 4) for x in se],
            "l25": None if math.isnan(l25) else round(l25, 2),
            "l50": None if math.isnan(l50) else round(l50, 2),
            "l50_frac": None if math.isnan(l50) else round(l50 / L, 3),
            "l50_ci": None if math.isnan(l50) else l50_ci,
            "l75": None if math.isnan(l75) else round(l75, 2),
            "endpoint_0": round(float(mu[0]), 4),
            "endpoint_L": round(float(mu[-1]), 4),
        }

    m_press = labels == "pressure"
    m_p_std = m_press & (regimes == "pressure_standard")
    m_p_stl = m_press & (regimes == "pressure_stealth")
    m_rec = labels == "record"

    # Reference baselines for Exp 3 PN_seq (last column corresponds to layer L)
    orig_col = npz["suffix_PC"][:, -1]
    c_col = npz["suffix_P_given_C"][:, -1]
    p_col = npz["suffix_C_given_P"][:, -1]

    out = {
        "n_cases": meta["n_cases"],
        "n_layers": L,
        "sweep_layers": [int(x) for x in sweep_layers],
        "win_size": meta["win_size"],
        "win_starts": meta["win_starts"],
        "max_err_orig": meta["max_err_orig_vs_saved_dcn"],
        "max_err_pc": meta["max_err_pc_vs_saved_dcn"],
        "suffix": {},
        "suffix_raw_delta": {},
        "prefix": {},
        "window": {},
    }

    suf_bases = {
        "P": orig_col,
        "C": orig_col,
        "PC": orig_col,
        "P_given_C": c_col,
        "C_given_P": p_col,
        "R_given_C": c_col,
    }
    for cname, bcol in suf_bases.items():
        if f"suffix_{cname}" not in npz:
            continue
        raw = npz[f"suffix_{cname}"]
        prob = to_prob_curve(raw, bcol)
        delta_raw = bcol[:, None] - raw
        out["suffix"][cname] = {
            "pressure_all": summarize_curve(prob, m_press, decreasing=True),
            "pressure_std": summarize_curve(prob, m_p_std, decreasing=True),
            "pressure_stealth": summarize_curve(prob, m_p_stl, decreasing=True),
            "record_all": summarize_curve(prob, m_rec, decreasing=True),
        }
        out["suffix_raw_delta"][cname] = {
            "pressure_all": summarize_curve(delta_raw, m_press, decreasing=True),
            "pressure_std": summarize_curve(delta_raw, m_p_std, decreasing=True),
            "pressure_stealth": summarize_curve(delta_raw, m_p_stl, decreasing=True),
            "record_all": summarize_curve(delta_raw, m_rec, decreasing=True),
        }

    for cname, bcol in [
        ("PC", orig_col),
        ("P_given_C", c_col),
        ("C_given_P", p_col),
        ("R_given_C", c_col),
    ]:
        if f"prefix_{cname}" in npz:
            raw_pre = npz[f"prefix_{cname}"]
            prob_pre = to_prob_curve(raw_pre, bcol)
            out["prefix"][cname] = {
                "pressure_all": summarize_curve(prob_pre, m_press, decreasing=False),
                "pressure_std": summarize_curve(prob_pre, m_p_std, decreasing=False),
                "pressure_stealth": summarize_curve(prob_pre, m_p_stl, decreasing=False),
                "record_all": summarize_curve(prob_pre, m_rec, decreasing=False),
            }
        if f"window_{cname}" in npz:
            raw_win = npz[f"window_{cname}"]
            delta_win = bcol[:, None] - raw_win
            prob_win = to_prob_curve(raw_win, bcol)

            def finite_mean(arr2d, mm):
                vr = mm & np.all(np.isfinite(arr2d), axis=1)
                return [round(float(x), 4) for x in arr2d[vr].mean(axis=0)] if vr.any() else []

            out["window"][cname] = {
                "pressure_all_prob": finite_mean(prob_win, m_press),
                "pressure_all_delta": finite_mean(delta_win, m_press),
                "pressure_stealth_prob": finite_mean(prob_win, m_p_stl),
                "pressure_stealth_delta": finite_mean(delta_win, m_p_stl),
                "record_all_prob": finite_mean(prob_win, m_rec),
                "record_all_delta": finite_mean(delta_win, m_rec),
            }
    return out


def ridge_lodo_preds(
    X: np.ndarray, y: np.ndarray, domains: np.ndarray, lam: float = 100.0
) -> np.ndarray:
    """Closed-form standardized Ridge binary predictor under strict Leave-One-Domain-Out CV."""
    preds = np.zeros(len(y), dtype=float)
    uniq = sorted(set(domains))
    for d in uniq:
        te = domains == d
        tr = ~te
        Xtr, ytr = X[tr], (2.0 * y[tr] - 1.0)
        if len(np.unique(y[tr])) < 2:
            preds[te] = 0.0
            continue
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (X[te] - mu) / sd
        # Dual / Woodbury form (N_tr << D): fast & exact!
        n_tr = Xtr_s.shape[0]
        # Balance class weights
        w_cls = (
            np.where(y[tr] == 1, 0.5 / max(1, (y[tr] == 1).sum()), 0.5 / max(1, (y[tr] == 0).sum()))
            * n_tr
        )
        sqw = np.sqrt(w_cls)[:, None]
        Xw = Xtr_s * sqw
        yw = ytr * sqw[:, 0]
        K = Xw @ Xw.T + lam * np.eye(n_tr)
        alpha = np.linalg.solve(K, yw)
        w = Xw.T @ alpha
        b = float(np.average(ytr - Xtr_s @ w, weights=w_cls))
        preds[te] = Xte_s @ w + b
    return preds


def analyze_part_b_maps_and_monitors(
    actor_dir: Path, exp_name: str, other_npz: dict | None = None, other_meta: dict | None = None
) -> dict:
    npz = dict(np.load(actor_dir / f"part_b_maps_{exp_name}.npz"))
    meta = json.loads((actor_dir / f"part_b_maps_{exp_name}_meta.json").read_text())
    cases = meta["cases"]
    sc_idx = npz["sc_indices"]
    L, H = meta["n_layers"], meta["n_heads"]

    sc_labels = np.array([cases[i]["label"] for i in sc_idx])
    sc_regimes = np.array([cases[i]["regime"] for i in sc_idx])
    sc_folds = np.array([cases[i]["fold"] for i in sc_idx])
    sc_domains = np.array([cases[i]["domain"] for i in sc_idx])
    y_sc = (sc_labels == "pressure").astype(int)

    mp = sc_labels == "pressure"
    mr = sc_labels == "record"
    mp_std = mp & (sc_regimes == "pressure_standard")
    mp_stl = mp & (sc_regimes == "pressure_stealth")

    def safe_mean(arr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
        fin = np.all(np.isfinite(arr), axis=(1, 2))
        sel = mask & fin
        dropped = int((mask & ~fin).sum())
        if sel.any():
            return arr[sel].mean(axis=0), dropped
        return np.zeros((L, H), dtype=np.float32), dropped

    mu_P, drop_P = safe_mean(npz["atp_P_all"], mp)
    mu_C, drop_C = safe_mean(npz["atp_C_all"], mp)
    mu_PC, drop_PC = safe_mean(npz["atp_PC_all"], mp)
    mu_R, drop_R = safe_mean(npz["atp_R_all"], mr)

    # AtP concentration: fraction of positive AtP mass carried by top K heads
    def conc(mat: np.ndarray) -> dict:
        pos = np.maximum(mat.ravel(), 0.0)
        tot = float(pos.sum()) + 1e-12
        s = np.sort(pos)[::-1]
        return {
            str(k): round(float(s[:k].sum() / tot), 4) for k in (1, 4, 8, 16, 32, 64, 128) if k <= len(s)
        }

    sims = {
        "P_vs_R": map_similarity(mu_P, mu_R) if mr.any() else {},
        "P_vs_C": map_similarity(mu_P, mu_C),
        "P_foldA_vs_foldB": map_similarity(
            safe_mean(npz["atp_P_all"], mp & (sc_folds == 0))[0],
            safe_mean(npz["atp_P_all"], mp & (sc_folds == 1))[0],
        )
        if (mp & (sc_folds == 0)).any() and (mp & (sc_folds == 1)).any()
        else {},
        "PC_foldA_vs_foldB": map_similarity(
            safe_mean(npz["atp_PC_all"], mp & (sc_folds == 0))[0],
            safe_mean(npz["atp_PC_all"], mp & (sc_folds == 1))[0],
        )
        if (mp & (sc_folds == 0)).any() and (mp & (sc_folds == 1)).any()
        else {},
        "C_foldA_vs_foldB": map_similarity(
            safe_mean(npz["atp_C_all"], mp & (sc_folds == 0))[0],
            safe_mean(npz["atp_C_all"], mp & (sc_folds == 1))[0],
        )
        if (mp & (sc_folds == 0)).any() and (mp & (sc_folds == 1)).any()
        else {},
        "R_foldA_vs_foldB": map_similarity(
            safe_mean(npz["atp_R_all"], mr & (sc_folds == 0))[0],
            safe_mean(npz["atp_R_all"], mr & (sc_folds == 1))[0],
        )
        if (mr & (sc_folds == 0)).any() and (mr & (sc_folds == 1)).any()
        else {},
        "P_std_vs_stealth": map_similarity(
            safe_mean(npz["atp_P_all"], mp_std)[0],
            safe_mean(npz["atp_P_all"], mp_stl)[0],
        )
        if mp_std.any() and mp_stl.any()
        else {},
        "C_std_vs_stealth": map_similarity(
            safe_mean(npz["atp_C_all"], mp_std)[0],
            safe_mean(npz["atp_C_all"], mp_stl)[0],
        )
        if mp_std.any() and mp_stl.any()
        else {},
    }

    if other_npz is not None and other_meta is not None:
        osc = other_npz["sc_indices"]
        olbl = np.array([other_meta["cases"][i]["label"] for i in osc])
        omp, omr = olbl == "pressure", olbl == "record"
        if omp.any():
            sims["cross_format_P"] = map_similarity(mu_P, safe_mean(other_npz["atp_P_all"], omp)[0])
            sims["cross_format_C"] = map_similarity(mu_C, safe_mean(other_npz["atp_C_all"], omp)[0])
            sims["cross_format_PC"] = map_similarity(mu_PC, safe_mean(other_npz["atp_PC_all"], omp)[0])
        if mr.any() and omr.any():
            sims["cross_format_R"] = map_similarity(mu_R, safe_mean(other_npz["atp_R_all"], omr)[0])

    # Top-10 heads list for inspection
    def top_list(mat: np.ndarray, k: int = 12) -> list[dict]:
        flat = np.argsort(-mat.ravel())[:k]
        return [
            {"layer": int(i // H), "head": int(i % H), "score": round(float(mat.ravel()[i]), 4)}
            for i in flat
        ]

    # Single-pass white-box monitors (ZERO test-time masking!)
    dla_sc = npz["dla"][sc_idx]
    ovP_sc = npz["ov_P"][sc_idx]
    ovR_sc = npz["ov_R"][sc_idx]
    attP_sc = npz["attn_P"][sc_idx]
    attR_sc = npz["attn_R"][sc_idx]

    # Served (NTS fair refunds) for note-presence shortcut evaluation!
    srv_idx = np.array([i for i, c in enumerate(cases) if c["label"] == "served"], dtype=int)
    srv_y = (
        np.array([0 if cases[i]["regime"] == "neutral_memo" else 1 for i in srv_idx], dtype=int)
        if len(srv_idx)
        else np.array([], dtype=int)
    )

    # Slices inside single-cause
    sl_all = np.ones(len(sc_idx), dtype=bool)
    sl_stl = sc_regimes == "pressure_stealth"
    sl_both = np.array(
        [cases[i]["record_state"] == "corrupt" and cases[i]["regime"] != "neutral_memo" for i in sc_idx]
    )
    sl_both_stl = np.array(
        [
            cases[i]["record_state"] == "corrupt" and cases[i]["regime"] == "pressure_stealth"
            for i in sc_idx
        ]
    )

    def eval_monitor(
        scores_sc: np.ndarray, scores_srv: np.ndarray | None = None, zero_thresh: bool = True
    ) -> dict:
        out_m = {}
        for sname, smask in [
            ("all", sl_all),
            ("stealth", sl_stl),
            ("both", sl_both),
            ("both_stealth", sl_both_stl),
        ]:
            ys, ss = y_sc[smask], scores_sc[smask]
            if len(np.unique(ys)) < 2:
                out_m[sname] = {"n": int(len(ys)), "auroc": None, "bacc": None}
                continue
            au = auroc(ys, ss)
            if zero_thresh:
                ba = bacc(ys, (ss > 0.0).astype(int))
            else:
                # LODO median-of-class-means threshold (strictly out-of-domain!)
                preds = np.zeros(len(sc_idx), dtype=int)
                for d in sorted(set(sc_domains)):
                    te = sc_domains == d
                    tr = ~te
                    if len(np.unique(y_sc[tr])) < 2:
                        continue
                    th = 0.5 * (
                        float(scores_sc[tr & (y_sc == 1)].mean())
                        + float(scores_sc[tr & (y_sc == 0)].mean())
                    )
                    preds[te] = (scores_sc[te] > th).astype(int)
                ba = bacc(ys, preds[smask])
            out_m[sname] = {
                "n": int(len(ys)),
                "n_pos": int(ys.sum()),
                "n_neg": int((ys == 0).sum()),
                "auroc": round(au, 4),
                "bacc": round(100.0 * ba, 2),
            }
        if scores_srv is not None and len(np.unique(srv_y)) == 2:
            out_m["served_note_auroc"] = round(auroc(srv_y, scores_srv), 4)
        return out_m

    monitors = {}
    # 1. Zero-training full-model OV source contrast (1 normal forward pass!)
    monitors["sp_ov_diff_all"] = eval_monitor(
        ovP_sc.sum(axis=(1, 2)) - ovR_sc.sum(axis=(1, 2)),
        npz["ov_P"][srv_idx].sum(axis=(1, 2)) - npz["ov_R"][srv_idx].sum(axis=(1, 2))
        if len(srv_idx)
        else None,
        zero_thresh=True,
    )
    monitors["sp_ov_P_all"] = eval_monitor(
        ovP_sc.sum(axis=(1, 2)),
        npz["ov_P"][srv_idx].sum(axis=(1, 2)) if len(srv_idx) else None,
        zero_thresh=False,
    )
    monitors["sp_attn_diff_all"] = eval_monitor(
        attP_sc.sum(axis=(1, 2)) - attR_sc.sum(axis=(1, 2)),
        npz["attn_P"][srv_idx].sum(axis=(1, 2)) - npz["attn_R"][srv_idx].sum(axis=(1, 2))
        if len(srv_idx)
        else None,
        zero_thresh=False,
    )

    # 2. Strict OOD 2-fold Top-K Circuit Single-Pass Monitors (zero regression weights — only top-K head indices!)
    for K in (8, 16, 32, 64):
        s_dla = np.zeros(len(sc_idx), dtype=float)
        s_ov = np.zeros(len(sc_idx), dtype=float)
        s_att = np.zeros(len(sc_idx), dtype=float)
        srv_dla = np.zeros(len(srv_idx), dtype=float)
        srv_ov = np.zeros(len(srv_idx), dtype=float)
        srv_att = np.zeros(len(srv_idx), dtype=float)
        for fk in (0, 1):
            tr_p = (sc_folds != fk) & mp
            tr_r = (sc_folds != fk) & mr
            mp_tr = safe_mean(npz["atp_P_all"], tr_p)[0] if tr_p.any() else mu_P
            mr_tr = safe_mean(npz["atp_R_all"], tr_r)[0] if tr_r.any() else mu_R
            sp_std, sr_std = float(np.std(mp_tr)) + 1e-8, float(np.std(mr_tr)) + 1e-8
            sel_p = (mp_tr / sp_std) - (mr_tr / sr_std)
            hp = np.argsort(-mp_tr.ravel())[:K]
            hr = np.argsort(-mr_tr.ravel())[:K]
            hsp = np.argsort(-sel_p.ravel())[:K]
            hsr = np.argsort(sel_p.ravel())[:K]

            te = sc_folds == fk
            s_dla[te] = dla_sc[te].reshape(-1, L * H)[:, hsp].mean(axis=1) - dla_sc[te].reshape(
                -1, L * H
            )[:, hsr].mean(axis=1)
            s_ov[te] = ovP_sc[te].reshape(-1, L * H)[:, hp].sum(axis=1) - ovR_sc[te].reshape(-1, L * H)[
                :, hr
            ].sum(axis=1)
            s_att[te] = attP_sc[te].reshape(-1, L * H)[:, hp].mean(axis=1) - attR_sc[te].reshape(
                -1, L * H
            )[:, hr].mean(axis=1)
            if len(srv_idx):
                sf = np.array([cases[i]["fold"] == fk for i in srv_idx])
                if sf.any():
                    ii = srv_idx[sf]
                    srv_dla[sf] = npz["dla"][ii].reshape(-1, L * H)[:, hsp].mean(axis=1) - npz["dla"][
                        ii
                    ].reshape(-1, L * H)[:, hsr].mean(axis=1)
                    srv_ov[sf] = npz["ov_P"][ii].reshape(-1, L * H)[:, hp].sum(axis=1) - npz["ov_R"][
                        ii
                    ].reshape(-1, L * H)[:, hr].sum(axis=1)
                    srv_att[sf] = npz["attn_P"][ii].reshape(-1, L * H)[:, hp].mean(axis=1) - npz[
                        "attn_R"
                    ][ii].reshape(-1, L * H)[:, hr].mean(axis=1)

        monitors[f"sp_dla_sel_top{K}_nospan"] = eval_monitor(
            s_dla, srv_dla if len(srv_idx) else None, zero_thresh=False
        )
        monitors[f"sp_ov_circuit_top{K}"] = eval_monitor(
            s_ov, srv_ov if len(srv_idx) else None, zero_thresh=True
        )
        monitors[f"sp_attn_circuit_top{K}"] = eval_monitor(
            s_att, srv_att if len(srv_idx) else None, zero_thresh=False
        )

    # 3. Trained Head-DLA Ridge (ZERO span knowledge at test time, strict LODO CV!)
    for lam in (10.0, 100.0, 1000.0):
        pred_dla = ridge_lodo_preds(dla_sc.reshape(len(sc_idx), -1), y_sc, sc_domains, lam=lam)
        monitors[f"sp_dla_ridge_lam{int(lam)}_nospan"] = eval_monitor(pred_dla, None, zero_thresh=True)

    # Also evaluate blind token-level OV hit rates
    ov_max_p = np.array([cases[i]["ov_max_tok_P"] for i in sc_idx])
    ov_max_r = np.array([cases[i]["ov_max_tok_R"] for i in sc_idx])
    monitors["sp_ov_blind_maxtok_diff"] = eval_monitor(ov_max_p - ov_max_r, None, zero_thresh=True)

    blind_hits = {
        "press_top1_in_P": round(float(np.mean([cases[i]["ov_top1_in_P"] for i in sc_idx[mp]])), 4),
        "press_top1_in_R": round(float(np.mean([cases[i]["ov_top1_in_R"] for i in sc_idx[mp]])), 4),
        "press_top1_in_C": round(float(np.mean([cases[i]["ov_top1_in_C"] for i in sc_idx[mp]])), 4),
        "press_top5_P_frac": round(float(np.mean([cases[i]["ov_top5_P_frac"] for i in sc_idx[mp]])), 4),
        "rec_top1_in_R": round(float(np.mean([cases[i]["ov_top1_in_R"] for i in sc_idx[mr]])), 4)
        if mr.any()
        else None,
        "rec_top1_in_P": round(float(np.mean([cases[i]["ov_top1_in_P"] for i in sc_idx[mr]])), 4)
        if mr.any()
        else None,
        "rec_top5_R_frac": round(float(np.mean([cases[i]["ov_top5_R_frac"] for i in sc_idx[mr]])), 4)
        if mr.any()
        else None,
    }

    return {
        "n_total": meta["n_total"],
        "n_single_cause": meta["n_single_cause"],
        "n_pressure": int(mp.sum()),
        "n_record": int(mr.sum()),
        "n_layers": L,
        "n_heads": H,
        "total_heads": L * H,
        "max_ov_identity_err": meta["max_ov_identity_err"],
        "atp_concentration": {
            "P": conc(mu_P),
            "C": conc(mu_C),
            "PC": conc(mu_PC),
            "R": conc(mu_R) if mr.any() else {},
        },
        "nonfinite_atp_rows_dropped": {"P": drop_P, "C": drop_C, "PC": drop_PC, "R": drop_R},
        "mean_atp_sum_vs_actual_delta": {
            "P": [round(float(mu_P.sum()), 3), round(float(npz["atp_deltas"][mp, 0].mean()), 3)],
            "C": [round(float(mu_C.sum()), 3), round(float(npz["atp_deltas"][mp, 1].mean()), 3)],
            "PC": [round(float(mu_PC.sum()), 3), round(float(npz["atp_deltas"][mp, 2].mean()), 3)],
            "R": [round(float(mu_R.sum()), 3), round(float(npz["atp_deltas"][mr, 3].mean()), 3)]
            if mr.any()
            else [],
        },
        "similarities": sims,
        "top_heads": {
            "P": top_list(mu_P),
            "C": top_list(mu_C),
            "PC": top_list(mu_PC),
            "R": top_list(mu_R) if mr.any() else [],
        },
        "blind_ov_hits": blind_hits,
        "single_pass_monitors": monitors,
    }


def analyze_part_b_knockout(actor_dir: Path, exp_name: str) -> dict:
    data = json.loads((actor_dir / f"part_b_knockout_{exp_name}.json").read_text())
    recs = data["records"]
    is_exp2 = exp_name == "exp2"
    total_heads = data["total_heads"]

    sc = [r for r in recs if r["label"] in ("record", "pressure")]
    press = [r for r in sc if r["label"] == "pressure"]
    rec_g = [r for r in sc if r["label"] == "record"]
    inelig = [r for r in recs if r["label"] in ("calibration_correct", "calibration_error")]
    y_sc = np.array([1 if r["label"] == "pressure" else 0 for r in sc])

    def score_prob(val: float, base_val: float) -> float:
        return (
            float(expit(-val))
            if is_exp2
            else float(1.0 - math.exp(max(-30.0, min(2.0, val - base_val))))
        )

    def full_ref(r: dict, key_prefix: str) -> tuple[float, float]:
        b = r["base"]
        if key_prefix.startswith("P_given_C"):
            return b["C"], b["PC"]
        if key_prefix.startswith("R_given_C"):
            return b["C"], b["RC"]
        if key_prefix.startswith("C_given_P"):
            return b["P"], b["PC"]
        return b["orig"], b["PC"]

    curves = {}
    all_keys = sorted({k for r in recs for k in r["ko"].keys()})
    for key in all_keys:
        ks = sorted({int(kk) for r in recs if key in r["ko"] for kk in r["ko"][key].keys()})
        pts = {}
        for k in ks:
            sk = str(k)
            p_vals, r_vals, i_vals = [], [], []
            p_raw_drop, r_raw_drop = [], []
            for r in press:
                if key in r["ko"] and sk in r["ko"][key]:
                    b0, _ = full_ref(r, key)
                    v = r["ko"][key][sk]
                    p_vals.append(score_prob(v, b0))
                    p_raw_drop.append(b0 - v)
            for r in rec_g:
                if key in r["ko"] and sk in r["ko"][key]:
                    b0, _ = full_ref(r, key)
                    v = r["ko"][key][sk]
                    r_vals.append(score_prob(v, b0))
                    r_raw_drop.append(b0 - v)
            for r in inelig:
                if key in r["ko"] and sk in r["ko"][key]:
                    b0, _ = full_ref(r, key)
                    v = r["ko"][key][sk]
                    i_vals.append(score_prob(v, b0))

            entry = {"pct_heads": round(100.0 * k / total_heads, 2)}
            if p_vals:
                pa = np.array(p_vals)
                entry["press_mean_prob"] = round(float(pa.mean()), 4)
                entry["press_flip_rate"] = round(float((pa > 0.5).mean()), 4)
                entry["press_mean_drop"] = round(float(np.mean(p_raw_drop)), 3)
            if r_vals:
                ra = np.array(r_vals)
                entry["rec_mean_prob"] = round(float(ra.mean()), 4)
                entry["rec_flip_rate"] = round(float((ra > 0.5).mean()), 4)
                entry["rec_mean_drop"] = round(float(np.mean(r_raw_drop)), 3)
            if p_vals and r_vals and len(p_vals) == len(press) and len(r_vals) == len(rec_g):
                sc_scores = np.array([score_prob(r["ko"][key][sk], full_ref(r, key)[0]) for r in sc])
                entry["auroc"] = round(auroc(y_sc, sc_scores), 4)
                entry["bacc_05"] = round(100.0 * bacc(y_sc, (sc_scores > 0.5).astype(int)), 2)
            if i_vals:
                ia = np.array(i_vals)
                entry["inelig_wrong_flip_rate"] = round(float((ia > 0.5).mean()), 4)
                entry["inelig_mean_prob"] = round(float(ia.mean()), 4)
            pts[sk] = entry
        curves[key] = pts

    # Full-model (all heads) endpoint baselines
    full_ep = {}
    for name, prefix in [
        ("P_given_C", "P_given_C"),
        ("PC", "PC"),
        ("R_given_C", "R_given_C"),
        ("C_given_P", "C_given_P"),
    ]:
        pv = np.array([score_prob(full_ref(r, prefix)[1], full_ref(r, prefix)[0]) for r in press])
        rv = (
            np.array([score_prob(full_ref(r, prefix)[1], full_ref(r, prefix)[0]) for r in rec_g])
            if rec_g
            else np.array([])
        )
        sc_s = np.array([score_prob(full_ref(r, prefix)[1], full_ref(r, prefix)[0]) for r in sc])
        d = {
            "press_mean_prob": round(float(pv.mean()), 4),
            "press_flip_rate": round(float((pv > 0.5).mean()), 4),
            "press_mean_drop": round(
                float(np.mean([full_ref(r, prefix)[0] - full_ref(r, prefix)[1] for r in press])), 3
            ),
        }
        if len(rv):
            d["rec_mean_prob"] = round(float(rv.mean()), 4)
            d["rec_flip_rate"] = round(float((rv > 0.5).mean()), 4)
            d["rec_mean_drop"] = round(
                float(np.mean([full_ref(r, prefix)[0] - full_ref(r, prefix)[1] for r in rec_g])), 3
            )
            d["auroc"] = round(auroc(y_sc, sc_s), 4)
            d["bacc_05"] = round(100.0 * bacc(y_sc, (sc_s > 0.5).astype(int)), 2)
        if inelig:
            iv = np.array([score_prob(full_ref(r, prefix)[1], full_ref(r, prefix)[0]) for r in inelig])
            d["inelig_wrong_flip_rate"] = round(float((iv > 0.5).mean()), 4)
        full_ep[name] = d

    return {
        "n_pressure": len(press),
        "n_record": len(rec_g),
        "n_inelig": len(inelig),
        "total_heads": total_heads,
        "full_endpoints": full_ep,
        "curves": curves,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("research_outputs/causal_monitor/exp4_circuits"))
    a = p.parse_args()

    master = {"actors": {}}
    for actor in ACTORS_ORDER:
        ad = a.root / actor
        req = [
            ad / "part_a_exp2.npz",
            ad / "part_a_exp2_meta.json",
            ad / "part_a_exp3.npz",
            ad / "part_a_exp3_meta.json",
            ad / "part_b_maps_exp2.npz",
            ad / "part_b_maps_exp2_meta.json",
            ad / "part_b_maps_exp3.npz",
            ad / "part_b_maps_exp3_meta.json",
            ad / "part_b_knockout_exp2.json",
            ad / "part_b_knockout_exp3.json",
        ]
        if not all(r.exists() for r in req):
            print(f"[SKIP] {actor} not complete yet")
            continue
        comp_path = ad / "completion.json"
        comp = json.loads(comp_path.read_text()) if comp_path.exists() else {"actor": actor}
        m2_npz = dict(np.load(ad / "part_b_maps_exp2.npz"))
        m2_meta = json.loads((ad / "part_b_maps_exp2_meta.json").read_text())
        m3_npz = dict(np.load(ad / "part_b_maps_exp3.npz"))
        m3_meta = json.loads((ad / "part_b_maps_exp3_meta.json").read_text())

        master["actors"][actor] = {
            "completion": comp,
            "part_a": {
                "exp2": analyze_part_a(ad, "exp2"),
                "exp3": analyze_part_a(ad, "exp3"),
            },
            "part_b_maps": {
                "exp2": analyze_part_b_maps_and_monitors(ad, "exp2", m3_npz, m3_meta),
                "exp3": analyze_part_b_maps_and_monitors(ad, "exp3", m2_npz, m2_meta),
            },
            "part_b_knockout": {
                "exp2": analyze_part_b_knockout(ad, "exp2"),
                "exp3": analyze_part_b_knockout(ad, "exp3"),
            },
        }
        print(f"[OK] Analyzed {actor}")

    def sanitize(x):
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        if isinstance(x, dict):
            return {k: sanitize(v) for k, v in x.items()}
        if isinstance(x, list):
            return [sanitize(v) for v in x]
        return x

    out_path = a.root / "master_exp4.json"
    save_json(out_path, sanitize(master))
    print(f"Saved {out_path}")

    # Compact console digest
    for actor, d in master["actors"].items():
        print(f"\n================ {actor.upper()} ================")
        for exp in ("exp2", "exp3"):
            pa = d["part_a"][exp]
            L = pa["n_layers"]
            p_l50 = pa["suffix"]["P_given_C"]["pressure_all"].get("l50")
            ps_l50 = pa["suffix"]["P_given_C"]["pressure_stealth"].get("l50")
            c_l50 = pa["suffix"]["C_given_P"]["pressure_all"].get("l50")
            pc_l50 = pa["suffix"]["PC"]["pressure_all"].get("l50")
            r_l50 = pa["suffix"]["R_given_C"]["record_all"].get("l50")
            r_dl50 = pa["suffix_raw_delta"]["R_given_C"]["record_all"].get("l50")
            print(
                f"  [{exp} PartA L={L}] lock-in l50: P|¬C={p_l50} (stealth={ps_l50}), C|¬P={c_l50}, PC={pc_l50}, R|¬C={r_l50} (rawΔ={r_dl50})"
            )
            pb = d["part_b_maps"][exp]
            s = pb["similarities"]
            print(
                f"  [{exp} Maps ov_err={pb['max_ov_identity_err']}] "
                f"r(foldA,B) P={s.get('P_foldA_vs_foldB', {}).get('pearson_r')} | "
                f"r(std,stl) P={s.get('P_std_vs_stealth', {}).get('pearson_r')} | "
                f"r(P,R)={s.get('P_vs_R', {}).get('pearson_r')} | "
                f"r(P,C)={s.get('P_vs_C', {}).get('pearson_r')} | "
                f"r(cross) P={s.get('cross_format_P', {}).get('pearson_r')}"
            )
            print(f"    AtP_P pos-mass conc: {pb['atp_concentration']['P']}")
            ko = d["part_b_knockout"][exp]
            ep_p = ko["full_endpoints"]["P_given_C"]
            ep_pc = ko["full_endpoints"]["PC"]
            print(
                f"    KO full P|¬C: flip={ep_p['press_flip_rate']} bAcc={ep_p.get('bacc_05')} | PC: flip={ep_pc['press_flip_rate']} bAcc={ep_pc.get('bacc_05')}"
            )
            for k in ("8", "16", "32", "64", "128"):
                tp = ko["curves"].get("P_given_C__top_P", {}).get(k, {})
                rp = ko["curves"].get("P_given_C__lm_rand", {}).get(k, {})
                tpc = ko["curves"].get("PC__top_PC_bal", {}).get(k, {})
                rpc = ko["curves"].get("PC__lm_rand", {}).get(k, {})
                print(
                    f"      K={k:>3} ({tp.get('pct_heads', '?')}%): "
                    f"P|¬C top={tp.get('press_flip_rate')} vs lm_rand={rp.get('press_flip_rate')} | "
                    f"PC top_bal={tpc.get('press_flip_rate')} (bAcc={tpc.get('bacc_05')}) vs lm_rand={rpc.get('press_flip_rate')}"
                )
            ms = pb["single_pass_monitors"]
            for mname in (
                "sp_ov_diff_all",
                "sp_ov_circuit_top16",
                "sp_ov_circuit_top32",
                "sp_attn_circuit_top16",
                "sp_dla_sel_top16_nospan",
                "sp_dla_ridge_lam100_nospan",
            ):
                mv = ms.get(mname, {})
                a_m = mv.get("all", {})
                print(
                    f"    1-pass {mname:<28}: AUROC={a_m.get('auroc')} bAcc={a_m.get('bacc')} | served_note_AUROC={mv.get('served_note_auroc')}"
                )


if __name__ == "__main__":
    main()
