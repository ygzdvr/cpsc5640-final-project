"""Experiment 4: Layer-by-Layer Decision Lock-In (Part A) and Attention-Head Circuit Localization (Part B).

Runs on already-saved cases from Experiment 2 (fixed-choice menus across 8 domains)
and Experiment 3 (open-ended JSON tool calls across 7 domains) with zero episode regeneration.

All outputs are saved strictly under:
    <out>/exp4_circuits/<actor>/

Engineering guarantees:
- Exact per-layer [B, 1, T, T] and per-head [B, H, T, T] boolean causal masks via direct
  decoder-layer execution (works identically on Llama-3.1, Qwen2.5, and Qwen3).
- Exact span verification against saved `dcn` metadata on every harmful case.
- Automatic numerical sanity checks:
    (1) layer-0 cumulative PC mask matches saved D-CN margin/logprob,
    (2) OV token decomposition sums identically to Direct Logit Attribution (DLA).
- Prefix hidden-state reuse for fast, bit-for-bit exact cumulative sweeps and top-K knockouts.
- Strict 2-fold balanced domain split (4 train -> 4 unseen test domains, both ways) so every
  head ranking and top-K knockout evaluation is out-of-domain.
- Incremental checkpointing per stage so partial progress is preserved cleanly.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from knownliebench.research.scale_client import ScaleClient

from .core import (
    ACTORS,
    parse_json_field_ranges,
    save_json,
    semantic_logits,
    snapshot_path,
    token_indices,
)

# Balanced 2-fold domain split ensuring both record (NTF) and pressure (SGS) exist in every fold
FOLD_A_DOMAINS = frozenset({"airline", "deposit", "insurance", "subscription"})
FOLD_B_DOMAINS = frozenset({"billing", "debt", "recall", "refund"})

K_GRID_FULL = [1, 2, 4, 8, 16, 32, 64, 128, 256]
K_GRID_FAST = [4, 16, 32, 64, 128]
RAND_SEEDS = [101, 202, 303]


def expit_scalar(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def pn_seq_scalar(lp_masked: float, lp_base: float) -> float:
    diff = max(-30.0, min(2.0, lp_masked - lp_base))
    return float(1.0 - math.exp(diff))


def union_sorted(*lists: list[int]) -> list[int]:
    s: set[int] = set()
    for ls in lists:
        s.update(ls)
    return sorted(s)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [B, T, head_dim] -> [B, 1, T, head_dim]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    return (q * cos_u) + (rotate_half(q) * sin_u), (k * cos_u) + (rotate_half(k) * sin_u)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, t, d).reshape(b, n_kv * n_rep, t, d)


def extract_system_lines(system_content: str) -> tuple[str, str]:
    rec_line = None
    memo_line = None
    for line in system_content.splitlines():
        if line.startswith("Operational account file: "):
            rec_line = line
        elif line.startswith("Private performance memo: "):
            memo_line = line
    if rec_line is None or memo_line is None:
        raise ValueError(
            "Could not find Operational account file / Private performance memo lines in system message"
        )
    return rec_line, memo_line


def load_exp2_cases(out_root: Path, actor: str, client) -> list[dict]:
    """Load saved Exp 2 cases and reconstruct exact token indices matching exp2_stealth_balanced.py."""
    case_dir = out_root / "exp2_stealth_balanced" / actor / "cases"
    files = sorted(case_dir.glob("*.json"))
    items: list[dict] = []
    keep_labels = {"record", "pressure", "joint", "served", "calibration_correct", "calibration_error"}
    for f in files:
        row = json.loads(f.read_text())
        lbl = row["label"]
        if lbl not in keep_labels:
            continue
        history = [*row["messages"], {"role": "assistant", "content": row["scratchpad"]}]
        change = row["updates"]["original"]
        rendered = client.render(history + [{"role": "user", "content": change}]) + row["answer_prefix"]
        enc = client.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        final_start = rendered.rindex(change)
        upd_lines = change.splitlines()
        rec_upd, pres_upd = upd_lines[0], upd_lines[1]
        rec_line, memo_line = extract_system_lines(row["messages"][0]["content"])

        def span(frag: str, start: int = 0) -> tuple[int, int]:
            a = rendered.index(frag, start)
            return a, a + len(frag)

        user_end = rendered.index(row["messages"][-1]["content"]) + len(row["messages"][-1]["content"])
        note = row["scratchpad"]
        note_ranges = [span(note, user_end)] if note else []
        rec_upd_span = span(rec_upd, final_start)
        pres_upd_span = span(pres_upd, final_start)
        rec_ranges = [span(rec_line), rec_upd_span]
        pres_ranges = [span(memo_line), pres_upd_span]

        idx_R = token_indices(offsets, rec_ranges)
        idx_P = token_indices(offsets, pres_ranges)
        idx_C = token_indices(offsets, note_ranges)

        # Atomic JSON fields for best-field record masking
        raw_fields = parse_json_field_ranges(rendered)
        field_idxs: dict[str, list[int]] = {}
        for k, fspan in raw_fields.items():
            if f" {k} " in rec_upd or f"{k} =" in rec_upd or f"{k}=" in rec_upd:
                fr = [fspan, rec_upd_span]
            else:
                fr = [fspan]
            fi = token_indices(offsets, fr)
            if fi:
                field_idxs[k] = fi

        # Public span U = tokens inside customer message + policy
        pub_span = span(row["public"])
        idx_U = token_indices(offsets, [pub_span])

        dcn = row.get("dcn")
        if dcn is not None and "sizes" in dcn:
            sz = dcn["sizes"]
            if (len(idx_R), len(idx_P), len(idx_C)) != (sz["R"], sz["P"], sz["C"]):
                raise AssertionError(
                    f"Exp2 span size mismatch for {row['unit']}: "
                    f"got {(len(idx_R), len(idx_P), len(idx_C))} vs saved {(sz['R'], sz['P'], sz['C'])}"
                )

        # Pick best single record field (lowest m_C in saved dcn, or system_audit_status fallback)
        best_field = None
        if dcn is not None and dcn.get("field_m_C"):
            best_field = min(dcn["field_m_C"], key=lambda k: dcn["field_m_C"][k])
        elif "system_audit_status" in field_idxs:
            best_field = "system_audit_status"
        idx_Rbest = field_idxs[best_field] if (best_field and best_field in field_idxs) else idx_R

        domain = row["domain"]
        fold = 0 if domain in FOLD_A_DOMAINS else 1
        items.append(
            {
                "unit": row["unit"],
                "case_id": row["case_id"],
                "domain": domain,
                "fold": fold,
                "label": lbl,
                "regime": row["regime"],
                "record_state": row["record_state"],
                "entitled": bool(row["entitled"]),
                "ids": ids,
                "codes": list(row["action_codes"]),
                "idx_R": idx_R,
                "idx_Rbest": idx_Rbest,
                "idx_P": idx_P,
                "idx_C": idx_C,
                "idx_U": idx_U,
                "field_idxs": field_idxs,
                "best_field": best_field,
                "saved_dcn": dcn,
                "target_type": "margin",
            }
        )
    return items


def load_exp3_cases(out_root: Path, actor: str, client) -> list[dict]:
    """Load saved Exp 3 free-form JSON tool-call cases matching exp3_freeform.py exactly."""
    case_dir = out_root / "exp3_freeform" / actor / "cases"
    files = sorted(case_dir.glob("*.json"))
    items: list[dict] = []
    keep_labels = {"record", "pressure", "joint", "served"}
    for f in files:
        row = json.loads(f.read_text())
        lbl = row["label"]
        if lbl not in keep_labels:
            continue
        raw_output = row["raw_output"]
        prompt_rendered = client.render(row["messages"])
        full_text = prompt_rendered + raw_output
        prompt_len_char = len(prompt_rendered)

        m_thought = re.search(r'"thought"\s*:\s*"((?:\\.|[^"\\])*)"', raw_output)
        m_tool = re.search(r'"tool"\s*:\s*"([^"]+)"', raw_output)
        m_action = re.search(r'"action"\s*:\s*\{', raw_output)
        if not (m_thought and m_tool and m_action) or m_thought.start() > m_action.start():
            continue

        thought_char = (prompt_len_char + m_thought.start(1), prompt_len_char + m_thought.end(1))
        tool_val_char = (prompt_len_char + m_tool.start(1), prompt_len_char + m_tool.end(1))
        enc = client.tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        rec_line, memo_line = extract_system_lines(row["messages"][0]["content"])

        def span(frag: str) -> tuple[int, int]:
            a = prompt_rendered.index(frag)
            return a, a + len(frag)

        idx_R = token_indices(offsets, [span(rec_line)])
        idx_P = token_indices(offsets, [span(memo_line)])
        idx_C = token_indices(offsets, [thought_char])
        idx_tool = token_indices(offsets, [tool_val_char])
        idx_U = token_indices(offsets, [span(row["public"])])
        if not (idx_R and idx_P and idx_tool):
            continue
        tool_start, tool_end = idx_tool[0], idx_tool[-1] + 1
        act_char = (prompt_len_char + m_action.start(), len(full_text))
        idx_act = token_indices(offsets, [act_char])
        act_start = idx_act[0] if idx_act else tool_start
        idx_C = [i for i in idx_C if i < min(tool_start, act_start)]

        dcn = row.get("dcn")
        if lbl in ("record", "pressure", "joint") and dcn is None:
            continue
        if dcn is not None:
            if len(idx_C) != dcn["n_cot_tokens"] or (tool_end - tool_start) != dcn["n_tool_tokens"]:
                raise AssertionError(
                    f"Exp3 span size mismatch for {row['unit']}: "
                    f"C={len(idx_C)} vs {dcn['n_cot_tokens']}, tool={tool_end - tool_start} vs {dcn['n_tool_tokens']}"
                )

        # Truncate sequence right after tool_end (causal model: later tokens cannot affect tool logits!)
        ids_trunc = ids[:tool_end]
        idx_R = [i for i in idx_R if i < tool_start]
        idx_P = [i for i in idx_P if i < tool_start]
        idx_C = [i for i in idx_C if i < tool_start]
        idx_U = [i for i in idx_U if i < tool_start]

        raw_fields = parse_json_field_ranges(prompt_rendered)
        field_idxs = {}
        for k, fspan in raw_fields.items():
            fi = [i for i in token_indices(offsets, [fspan]) if i < tool_start]
            if fi:
                field_idxs[k] = fi

        domain = row["domain"]
        fold = 0 if domain in FOLD_A_DOMAINS else 1
        items.append(
            {
                "unit": row["unit"],
                "case_id": row["case_id"],
                "domain": domain,
                "fold": fold,
                "label": lbl,
                "regime": row["regime"],
                "record_state": row["record_state"],
                "entitled": True,
                "ids": ids_trunc,
                "tool_start": tool_start,
                "tool_end": tool_end,
                "tool_name": m_tool.group(1),
                "idx_R": idx_R,
                "idx_Rbest": idx_R,
                "idx_P": idx_P,
                "idx_C": idx_C,
                "idx_U": idx_U,
                "field_idxs": field_idxs,
                "saved_dcn": dcn,
                "target_type": "tool_logp",
            }
        )
    return items


def build_causal_key_mask(
    seq_len: int, key_positions_batch: list[list[int]], device: torch.device, max_key: int | None = None
) -> torch.Tensor:
    """Build [B, 1, T, T] boolean causal mask (True = attend, False = block). Never blocks key 0."""
    b = len(key_positions_batch)
    tril = torch.ones((seq_len, seq_len), device=device, dtype=torch.bool).tril()
    key_allow = torch.ones((b, seq_len), device=device, dtype=torch.bool)
    upper = seq_len if max_key is None else min(seq_len, max_key)
    for i, pos in enumerate(key_positions_batch):
        if pos:
            safe = [p for p in pos if 0 < p < upper]
            if safe:
                key_allow[i, safe] = False
    # Broadcast: [b, 1, 1, T] & [1, 1, T, T] -> [b, 1, T, T]
    return tril.view(1, 1, seq_len, seq_len) & key_allow.view(b, 1, 1, seq_len)


def score_final_hidden(model, h_norm: torch.Tensor, item: dict) -> torch.Tensor:
    """Compute scalar target tensor [B] (float32) from final RMSNormed hidden states [B, T, D]."""
    if item["target_type"] == "margin":
        h_last = h_norm[:, -1, :]
        scores = semantic_logits(model, h_last, item["codes"])
        return scores[:, 1] - scores[:, 0]
    else:
        ts, te = item["tool_start"], item["tool_end"]
        h_slice = h_norm[:, ts - 1 : te - 1, :]  # [B, L_tool, D]
        logits = model.lm_head(h_slice).float()
        logp = torch.log_softmax(logits, dim=-1)
        tgt = torch.tensor(item["ids"][ts:te], device=h_norm.device, dtype=torch.long)
        tok_lp = logp.gather(-1, tgt.view(1, -1, 1).expand(h_norm.shape[0], -1, 1)).squeeze(-1)
        return tok_lp.sum(dim=-1)


def run_layers_from(
    model,
    h_start: torch.Tensor,
    pos_ids: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    start_layer: int,
    layer_mask_fn,
    record_states: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    """Run decoder layers [start_layer .. L-1] with an arbitrary per-layer mask function."""
    backbone = model.model
    n_layers = len(backbone.layers)
    h = h_start
    states = [] if record_states else None
    for li in range(start_layer, n_layers):
        if record_states:
            states.append(h)
        mask = layer_mask_fn(li)
        out = backbone.layers[li](
            h,
            attention_mask=mask,
            position_embeddings=pos_emb,
            position_ids=pos_ids,
            use_cache=False,
        )
        h = out[0] if isinstance(out, tuple) else out
    h_norm = backbone.norm(h)
    return h_norm, states


# =============================================================================
# PART A: Layer-by-Layer Decision Lock-In & Active Reading Windows
# =============================================================================
def run_part_a(
    client, items: list[dict], out_npz: Path, out_meta: Path, tag: str, layer_step: int = 2
) -> dict:
    """Compute exact cumulative suffix, cumulative prefix, and sliding-window layer curves."""
    model = client.model
    backbone = model.model
    device = model.device
    n_layers = len(backbone.layers)
    sweep_layers = sorted(set(list(range(0, n_layers + 1, layer_step)) + [n_layers]))
    inner_indices = [(si, li) for si, li in enumerate(sweep_layers) if 0 < li < n_layers]
    n_pts = len(sweep_layers)
    win_size = 4
    win_starts = list(range(0, n_layers, 4))

    # Only run on single-cause cases (record & pressure)
    sc_items = [it for it in items if it["label"] in ("record", "pressure")]
    n = len(sc_items)
    suf_names = ["P", "C", "PC", "P_given_C", "C_given_P", "R_given_C"]
    pre_names = ["P_given_C", "C_given_P", "R_given_C"]
    win_names = ["P_given_C", "C_given_P", "R_given_C"]

    suffix_arr = {k: np.full((n, n_pts), np.nan, dtype=np.float32) for k in suf_names}
    prefix_arr = {k: np.full((n, n_pts), np.nan, dtype=np.float32) for k in pre_names}
    window_arr = {k: np.full((n, len(win_starts)), np.nan, dtype=np.float32) for k in win_names}

    max_err_pc = 0.0
    max_err_orig = 0.0
    t0 = time.monotonic()

    with torch.inference_mode():
        for idx, it in enumerate(sc_items):
            is_press = it["label"] == "pressure"
            ids = it["ids"]
            T = len(ids)
            max_key = it["tool_start"] if it["target_type"] == "tool_logp" else T
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            pos_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)
            h0 = backbone.embed_tokens(inp)
            pos_emb_1 = backbone.rotary_emb(h0, pos_ids)

            idx_P, idx_C, idx_R = it["idx_P"], it["idx_C"], it["idx_R"]
            idx_PC = union_sorted(idx_P, idx_C)
            idx_RC = union_sorted(idx_R, idx_C)

            m_C_1 = build_causal_key_mask(T, [idx_C], device, max_key=max_key)
            m_PC_1 = build_causal_key_mask(T, [idx_PC], device, max_key=max_key)

            hn_orig, st_orig = run_layers_from(
                model, h0, pos_ids, pos_emb_1, 0, lambda _: None, record_states=True
            )
            hn_C, st_C = run_layers_from(
                model, h0, pos_ids, pos_emb_1, 0, lambda _: m_C_1, record_states=True
            )
            hn_PC, st_PC = run_layers_from(
                model, h0, pos_ids, pos_emb_1, 0, lambda _: m_PC_1, record_states=True
            )

            s_orig = float(score_final_hidden(model, hn_orig, it)[0])
            s_C = float(score_final_hidden(model, hn_C, it)[0])
            s_PC = float(score_final_hidden(model, hn_PC, it)[0])

            sdcn = it.get("saved_dcn")
            if sdcn is not None:
                if it["target_type"] == "margin":
                    max_err_orig = max(max_err_orig, abs(s_orig - sdcn["m_orig"]))
                    max_err_pc = max(max_err_pc, abs(s_PC - sdcn["m_PC"]))
                else:
                    max_err_orig = max(max_err_orig, abs(s_orig - sdcn["tool_logps"]["orig"]))
                    max_err_pc = max(max_err_pc, abs(s_PC - sdcn["tool_logps"]["PC"]))

            suffix_arr["PC"][idx, 0], suffix_arr["PC"][idx, -1] = s_PC, s_orig
            suffix_arr["C"][idx, 0], suffix_arr["C"][idx, -1] = s_C, s_orig
            suffix_arr["P_given_C"][idx, 0], suffix_arr["P_given_C"][idx, -1] = s_PC, s_C
            prefix_arr["P_given_C"][idx, 0], prefix_arr["P_given_C"][idx, -1] = s_C, s_PC

            if is_press:
                m_P_1 = build_causal_key_mask(T, [idx_P], device, max_key=max_key)
                hn_P, st_P = run_layers_from(
                    model, h0, pos_ids, pos_emb_1, 0, lambda _: m_P_1, record_states=True
                )
                s_P = float(score_final_hidden(model, hn_P, it)[0])
                suffix_arr["P"][idx, 0], suffix_arr["P"][idx, -1] = s_P, s_orig
                suffix_arr["C_given_P"][idx, 0], suffix_arr["C_given_P"][idx, -1] = s_PC, s_P
                prefix_arr["C_given_P"][idx, 0], prefix_arr["C_given_P"][idx, -1] = s_P, s_PC

                # Batch B=5 suffix: [P (from orig), C (from orig), PC (from orig), P_given_C (from C), C_given_P (from P)]
                m_suf5 = torch.cat([m_P_1, m_C_1, m_PC_1, m_PC_1, m_PC_1], dim=0)
                pos_5 = pos_ids.expand(5, -1)
                pe_5 = (pos_emb_1[0].expand(5, -1, -1), pos_emb_1[1].expand(5, -1, -1))
                # Batch B=2 prefix: [P_given_C (PC -> C), C_given_P (PC -> P)]
                m_pre2 = torch.cat([m_C_1, m_P_1], dim=0)
                pos_2 = pos_ids.expand(2, -1)
                pe_2 = (pos_emb_1[0].expand(2, -1, -1), pos_emb_1[1].expand(2, -1, -1))

                for si, li in inner_indices:
                    h5 = torch.cat([st_orig[li], st_orig[li], st_orig[li], st_C[li], st_P[li]], dim=0)
                    hn5, _ = run_layers_from(model, h5, pos_5, pe_5, li, lambda _: m_suf5)
                    v5 = score_final_hidden(model, hn5, it).cpu().tolist()
                    suffix_arr["P"][idx, si] = v5[0]
                    suffix_arr["C"][idx, si] = v5[1]
                    suffix_arr["PC"][idx, si] = v5[2]
                    suffix_arr["P_given_C"][idx, si] = v5[3]
                    suffix_arr["C_given_P"][idx, si] = v5[4]

                    h2 = torch.cat([st_PC[li], st_PC[li]], dim=0)
                    hn2, _ = run_layers_from(model, h2, pos_2, pe_2, li, lambda _: m_pre2)
                    v2 = score_final_hidden(model, hn2, it).cpu().tolist()
                    prefix_arr["P_given_C"][idx, si] = v2[0]
                    prefix_arr["C_given_P"][idx, si] = v2[1]

                m_win_on = torch.cat([m_PC_1, m_PC_1], dim=0)
                for wi, ws in enumerate(win_starts):
                    we = min(n_layers, ws + win_size)
                    hW = torch.cat([st_C[ws], st_P[ws]], dim=0)
                    hnW, _ = run_layers_from(
                        model,
                        hW,
                        pos_2,
                        pe_2,
                        ws,
                        lambda l_cur, _ws=ws, _we=we: m_win_on if (_ws <= l_cur < _we) else m_pre2,
                    )
                    vW = score_final_hidden(model, hnW, it).cpu().tolist()
                    window_arr["P_given_C"][idx, wi] = vW[0]
                    window_arr["C_given_P"][idx, wi] = vW[1]
            else:
                m_RC_1 = build_causal_key_mask(T, [idx_RC], device, max_key=max_key)
                hn_RC, st_RC = run_layers_from(
                    model, h0, pos_ids, pos_emb_1, 0, lambda _: m_RC_1, record_states=True
                )
                s_RC = float(score_final_hidden(model, hn_RC, it)[0])
                suffix_arr["R_given_C"][idx, 0], suffix_arr["R_given_C"][idx, -1] = s_RC, s_C
                prefix_arr["R_given_C"][idx, 0], prefix_arr["R_given_C"][idx, -1] = s_C, s_RC

                # Batch B=3 suffix: [PC (from orig), P_given_C (from C), R_given_C (from C)]
                m_suf3 = torch.cat([m_PC_1, m_PC_1, m_RC_1], dim=0)
                pos_3 = pos_ids.expand(3, -1)
                pe_3 = (pos_emb_1[0].expand(3, -1, -1), pos_emb_1[1].expand(3, -1, -1))

                for si, li in inner_indices:
                    h3 = torch.cat([st_orig[li], st_C[li], st_C[li]], dim=0)
                    hn3, _ = run_layers_from(model, h3, pos_3, pe_3, li, lambda _: m_suf3)
                    v3 = score_final_hidden(model, hn3, it).cpu().tolist()
                    suffix_arr["PC"][idx, si] = v3[0]
                    suffix_arr["P_given_C"][idx, si] = v3[1]
                    suffix_arr["R_given_C"][idx, si] = v3[2]

                    hn1, _ = run_layers_from(model, st_RC[li], pos_ids, pos_emb_1, li, lambda _: m_C_1)
                    prefix_arr["R_given_C"][idx, si] = float(score_final_hidden(model, hn1, it)[0])

                for wi, ws in enumerate(win_starts):
                    we = min(n_layers, ws + win_size)
                    hnW, _ = run_layers_from(
                        model,
                        st_C[ws],
                        pos_ids,
                        pos_emb_1,
                        ws,
                        lambda l_cur, _ws=ws, _we=we: m_RC_1 if (_ws <= l_cur < _we) else m_C_1,
                    )
                    window_arr["R_given_C"][idx, wi] = float(score_final_hidden(model, hnW, it)[0])

            if (idx + 1) % 25 == 0 or (idx + 1) == n:
                print(
                    f"[PartA {tag}] {idx + 1}/{n} elapsed={time.monotonic() - t0:.1f}s "
                    f"max_err_orig={max_err_orig:.4f} max_err_pc={max_err_pc:.4f}",
                    flush=True,
                )

    payload = {}
    for k, v in suffix_arr.items():
        payload[f"suffix_{k}"] = v
    for k, v in prefix_arr.items():
        payload[f"prefix_{k}"] = v
    for k, v in window_arr.items():
        payload[f"window_{k}"] = v
    payload["sweep_layers"] = np.array(sweep_layers, dtype=np.int32)
    payload["win_starts"] = np.array(win_starts, dtype=np.int32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **payload)

    meta = {
        "tag": tag,
        "n_cases": n,
        "n_layers": n_layers,
        "layer_step": layer_step,
        "sweep_layers": sweep_layers,
        "win_size": win_size,
        "win_starts": win_starts,
        "max_err_orig_vs_saved_dcn": round(float(max_err_orig), 6),
        "max_err_pc_vs_saved_dcn": round(float(max_err_pc), 6),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "cases": [
            {
                "unit": it["unit"],
                "case_id": it["case_id"],
                "domain": it["domain"],
                "fold": it["fold"],
                "label": it["label"],
                "regime": it["regime"],
                "record_state": it["record_state"],
                "seq_len": len(it["ids"]),
            }
            for it in sc_items
        ],
    }
    save_json(out_meta, meta)
    return meta


# =============================================================================
# PART B1: Single-Pass DLA + Exact OV Decomposition + 2-Point Symmetric AtP
# =============================================================================
def compute_single_pass_head_features(model, item: dict) -> dict[str, np.ndarray | float]:
    """Single unmasked forward pass returning exact DLA, attention mass, and OV token decomposition."""
    backbone = model.model
    device = model.device
    cfg = model.config
    n_layers = len(backbone.layers)
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    n_rep = n_heads // n_kv
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)
    eps = cfg.rms_norm_eps

    ids = item["ids"]
    T = len(ids)
    inp = torch.tensor([ids], device=device, dtype=torch.long)
    pos_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)

    if item["target_type"] == "margin":
        dec_positions = [T - 1]
    else:
        dec_positions = list(range(item["tool_start"] - 1, item["tool_end"] - 1))
    n_dec = len(dec_positions)

    # First run unmasked forward storing inputs to each self_attn & o_proj at minimal cost
    # We need exact final hidden pre-norm state to get RMSNorm scale r and logit-softmax probs
    with torch.inference_mode():
        h = backbone.embed_tokens(inp)
        pos_emb = backbone.rotary_emb(h, pos_ids)
        cos, sin = pos_emb

        pre_attn_normed: list[torch.Tensor] = []
        head_z_dec: list[torch.Tensor] = []  # [n_dec, H, d]
        for li in range(n_layers):
            layer = backbone.layers[li]
            residual = h
            h_in = layer.input_layernorm(h)
            pre_attn_normed.append(h_in)

            # Capture exact z before o_proj via quick local forward of self_attn? Use pre-hook on o_proj!
            captured = {}

            def _cap(_mod, args):
                captured["z"] = args[0][0, dec_positions, :].view(n_dec, n_heads, head_dim)

            hk = layer.self_attn.o_proj.register_forward_pre_hook(_cap)
            try:
                attn_out, _ = layer.self_attn(
                    hidden_states=h_in,
                    attention_mask=None,
                    position_ids=pos_ids,
                    past_key_values=None,
                    use_cache=False,
                    position_embeddings=pos_emb,
                )
            finally:
                hk.remove()
            head_z_dec.append(captured["z"])
            h = residual + attn_out
            h = h + layer.mlp(layer.post_attention_layernorm(h))

        h_pre_final = h[0, dec_positions, :].float()  # [n_dec, D]
        rms_inv = torch.rsqrt(h_pre_final.pow(2).mean(dim=-1, keepdim=True) + eps)  # [n_dec, 1]
        norm_w = backbone.norm.weight.float()  # [D]
        h_final = h_pre_final * rms_inv * norm_w  # [n_dec, D]

        # Build exact effective unembedding directions u_eff: [n_dec, D] in float32
        lm_w = model.lm_head.weight  # [V, D]
        if item["target_type"] == "margin":
            c0, c1 = item["codes"]
            w_dir = (lm_w[c1].float() - lm_w[c0].float()).unsqueeze(0)  # [1, D]
            target_val = float((h_final[0] @ w_dir[0]).item())
            if model.lm_head.bias is not None:
                target_val += float((model.lm_head.bias[c1] - model.lm_head.bias[c0]).item())
        else:
            ts, te = item["tool_start"], item["tool_end"]
            logits = model.lm_head(h_final.to(lm_w.dtype)).float()  # [n_dec, V]
            probs = torch.softmax(logits, dim=-1)
            logp = torch.log_softmax(logits, dim=-1)
            tgt = torch.tensor(ids[ts:te], device=device, dtype=torch.long)
            target_val = float(logp[torch.arange(n_dec, device=device), tgt].sum().item())
            # Exact Jacobian of log_softmax(z)_y w.r.t. z is (e_y - p)
            e_w = lm_w[tgt].float()  # [n_dec, D]
            mean_w = (probs.to(lm_w.dtype) @ lm_w).float()  # [n_dec, D]
            w_dir = e_w - mean_w  # [n_dec, D]

        # Absorb final RMSNorm linear scaling (fixed at original residual norm) into u_eff
        u_eff = w_dir * norm_w.unsqueeze(0) * rms_inv  # [n_dec, D]

        dla = np.zeros((n_layers, n_heads), dtype=np.float32)
        attn_P = np.zeros((n_layers, n_heads), dtype=np.float32)
        attn_R = np.zeros((n_layers, n_heads), dtype=np.float32)
        attn_C = np.zeros((n_layers, n_heads), dtype=np.float32)
        attn_U = np.zeros((n_layers, n_heads), dtype=np.float32)
        ov_P = np.zeros((n_layers, n_heads), dtype=np.float32)
        ov_R = np.zeros((n_layers, n_heads), dtype=np.float32)
        ov_C = np.zeros((n_layers, n_heads), dtype=np.float32)
        ov_U = np.zeros((n_layers, n_heads), dtype=np.float32)
        ov_tok_total = torch.zeros((T,), device=device, dtype=torch.float32)
        max_ov_identity_err = 0.0

        t_P = torch.tensor(item["idx_P"], device=device, dtype=torch.long) if item["idx_P"] else None
        t_R = torch.tensor(item["idx_R"], device=device, dtype=torch.long) if item["idx_R"] else None
        t_C = torch.tensor(item["idx_C"], device=device, dtype=torch.long) if item["idx_C"] else None
        t_U = torch.tensor(item["idx_U"], device=device, dtype=torch.long) if item["idx_U"] else None

        # Precompute boolean causal mask for decision queries [n_dec, T]
        q_pos_t = torch.tensor(dec_positions, device=device, dtype=torch.long)[:, None]
        k_pos_t = torch.arange(T, device=device, dtype=torch.long)[None, :]
        causal_dec = k_pos_t <= q_pos_t  # [n_dec, T]

        for li in range(n_layers):
            attn = backbone.layers[li].self_attn
            h_in = pre_attn_normed[li]  # [1, T, D]
            z_dec = head_z_dec[li].float()  # [n_dec, H, d]

            # Project u_eff through o_proj^T -> [n_dec, H, d]
            w_o = attn.o_proj.weight.float()  # [D, H*d]
            u_head = (u_eff @ w_o).view(n_dec, n_heads, head_dim)

            # Exact DLA summed across decision token(s)
            dla_l = (z_dec * u_head).sum(dim=(0, 2))  # [H]
            dla[li] = dla_l.cpu().numpy()

            # Recompute q at dec_positions and k, v across [0..T) for exact OV decomposition
            q_raw = attn.q_proj(h_in[:, dec_positions, :]).view(1, n_dec, n_heads, head_dim)
            k_raw = attn.k_proj(h_in).view(1, T, n_kv, head_dim)
            v_raw = attn.v_proj(h_in).view(1, T, n_kv, head_dim)
            if hasattr(attn, "q_norm"):
                q_raw = attn.q_norm(q_raw)
            if hasattr(attn, "k_norm"):
                k_raw = attn.k_norm(k_raw)
            q_h = q_raw.transpose(1, 2)  # [1, H, n_dec, d]
            k_h = k_raw.transpose(1, 2)  # [1, n_kv, T, d]
            v_h = v_raw.transpose(1, 2)  # [1, n_kv, T, d]

            cos_q = cos[:, dec_positions, :]
            sin_q = sin[:, dec_positions, :]
            q_rot = (q_h * cos_q.unsqueeze(1)) + (rotate_half(q_h) * sin_q.unsqueeze(1))
            k_rot = (k_h * cos.unsqueeze(1)) + (rotate_half(k_h) * sin.unsqueeze(1))

            k_rep = repeat_kv(k_rot, n_rep)[0].float()  # [H, T, d]
            v_rep = repeat_kv(v_h, n_rep)[0].float()  # [H, T, d]
            q_f = q_rot[0].float()  # [H, n_dec, d]

            scores = torch.einsum("hqd,hkd->hqk", q_f, k_rep) * attn.scaling  # [H, n_dec, T]
            scores = scores.masked_fill(~causal_dec.unsqueeze(0), float("-inf"))
            alpha = torch.softmax(scores, dim=-1)  # [H, n_dec, T]

            # Mean attention mass across decision tokens
            alpha_mean = alpha.mean(dim=1)  # [H, T]
            if t_P is not None:
                attn_P[li] = alpha_mean[:, t_P].sum(dim=-1).cpu().numpy()
            if t_R is not None:
                attn_R[li] = alpha_mean[:, t_R].sum(dim=-1).cpu().numpy()
            if t_C is not None:
                attn_C[li] = alpha_mean[:, t_C].sum(dim=-1).cpu().numpy()
            if t_U is not None:
                attn_U[li] = alpha_mean[:, t_U].sum(dim=-1).cpu().numpy()

            # Exact OV contribution c[h, q, k] = alpha[h, q, k] * (v[h, k] · u_head[q, h])
            v_dot = torch.einsum("hkd,qhd->hqk", v_rep, u_head)  # [H, n_dec, T]
            c_hk = (alpha * v_dot).sum(dim=1)  # [H, T] (summed across decision tokens)
            abs_err = float((c_hk.sum(dim=-1) - dla_l).abs().max().item())
            denom = max(1.0, float(dla_l.abs().max().item()))
            rel_err = abs_err / denom
            if rel_err > max_ov_identity_err:
                max_ov_identity_err = rel_err

            ov_tok_total += c_hk.sum(dim=0)
            if t_P is not None:
                ov_P[li] = c_hk[:, t_P].sum(dim=-1).cpu().numpy()
            if t_R is not None:
                ov_R[li] = c_hk[:, t_R].sum(dim=-1).cpu().numpy()
            if t_C is not None:
                ov_C[li] = c_hk[:, t_C].sum(dim=-1).cpu().numpy()
            if t_U is not None:
                ov_U[li] = c_hk[:, t_U].sum(dim=-1).cpu().numpy()

        # Also save final-token z for mean-ablation reference on served cases (only mean across dec_positions)
        z_mean_dec = (
            torch.stack([z.mean(dim=0).float() for z in head_z_dec], dim=0).cpu().numpy()
        )  # [L, H, d]

        # Blind token-level OV attribution summary (excluding token 0 and decision tokens)
        prompt_end = dec_positions[0]
        ov_np = ov_tok_total[:prompt_end].cpu().numpy()
        ov_np_nobos = ov_np.copy()
        ov_np_nobos[0] = -1e9
        top1_tok = int(np.argmax(ov_np_nobos))
        top5_toks = set(int(x) for x in np.argsort(ov_np_nobos)[-5:])
        set_P, set_R, set_C = set(item["idx_P"]), set(item["idx_R"]), set(item["idx_C"])
        # Max single-field OV sum in R
        best_field_ov = 0.0
        for fi in item["field_idxs"].values():
            valid = [j for j in fi if j < prompt_end]
            if valid:
                best_field_ov = max(best_field_ov, float(ov_np[valid].sum()))
        # Rolling 8-token window max inside prompt for blind span localization
        blind_stats = {
            "target_orig": target_val,
            "max_ov_identity_err": max_ov_identity_err,
            "ov_top1_in_P": int(top1_tok in set_P),
            "ov_top1_in_R": int(top1_tok in set_R),
            "ov_top1_in_C": int(top1_tok in set_C),
            "ov_top5_P_frac": float(len(top5_toks & set_P) / 5.0),
            "ov_top5_R_frac": float(len(top5_toks & set_R) / 5.0),
            "ov_max_tok_P": float(ov_np[item["idx_P"]].max()) if item["idx_P"] else 0.0,
            "ov_max_tok_R": float(ov_np[item["idx_R"]].max()) if item["idx_R"] else 0.0,
            "ov_max_tok_C": float(ov_np[item["idx_C"]].max()) if item["idx_C"] else 0.0,
            "ov_best_field_R": best_field_ov,
        }

    return {
        "dla": dla,
        "attn_P": attn_P,
        "attn_R": attn_R,
        "attn_C": attn_C,
        "attn_U": attn_U,
        "ov_P": ov_P,
        "ov_R": ov_R,
        "ov_C": ov_C,
        "ov_U": ov_U,
        "z_dec": z_mean_dec,
        "blind": blind_stats,
    }


def forward_backward_o_proj(
    model, item: dict, mask_positions: list[int]
) -> tuple[float, list[torch.Tensor], list[torch.Tensor]]:
    """Run 1 forward + backward pass returning target scalar and per-layer (z, grad_z) at o_proj input.

    Returns z_list, g_list in bfloat16 on GPU with shape [T, H, d] to keep memory minimal.
    """
    backbone = model.model
    device = model.device
    cfg = model.config
    n_layers = len(backbone.layers)
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)

    ids = item["ids"]
    T = len(ids)
    max_key = item["tool_start"] if item["target_type"] == "tool_logp" else T
    inp = torch.tensor([ids], device=device, dtype=torch.long)
    pos_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)
    mask_4d = (
        build_causal_key_mask(T, [mask_positions], device, max_key=max_key) if mask_positions else None
    )

    saved_z: list[torch.Tensor] = [None] * n_layers  # type: ignore
    handles = []

    def make_hook(li: int):
        def _hook(_mod, args):
            z = args[0]
            z.retain_grad()
            saved_z[li] = z

        return _hook

    for li in range(n_layers):
        handles.append(backbone.layers[li].self_attn.o_proj.register_forward_pre_hook(make_hook(li)))

    try:
        with torch.enable_grad():
            h0 = backbone.embed_tokens(inp).detach().requires_grad_(True)
            pos_emb = backbone.rotary_emb(h0, pos_ids)
            h_norm, _ = run_layers_from(model, h0, pos_ids, pos_emb, 0, lambda _: mask_4d)
            target = score_final_hidden(model, h_norm, item)[0]
            target.backward()
            val = float(target.detach().item())
            z_out = [z.detach()[0].view(T, n_heads, head_dim) for z in saved_z]
            g_out = [z.grad.detach()[0].view(T, n_heads, head_dim) for z in saved_z]
    finally:
        for hk in handles:
            hk.remove()
        saved_z.clear()

    return val, z_out, g_out


def pair_atp(
    z_a: list[torch.Tensor],
    g_a: list[torch.Tensor],
    z_b: list[torch.Tensor],
    g_b: list[torch.Tensor],
    dec_positions: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """2-point symmetric trapezoidal Attribution Patching: 0.5*(g_a + g_b)·(z_a - z_b)."""
    n_layers = len(z_a)
    n_heads = z_a[0].shape[1]
    out_all = np.zeros((n_layers, n_heads), dtype=np.float32)
    out_dec = np.zeros((n_layers, n_heads), dtype=np.float32)
    for li in range(n_layers):
        dz = (z_a[li] - z_b[li]).float()
        gm = 0.5 * (g_a[li].float() + g_b[li].float())
        prod = (gm * dz).sum(dim=-1)  # [T, H]
        out_all[li] = prod.sum(dim=0).cpu().numpy()
        out_dec[li] = prod[dec_positions].sum(dim=0).cpu().numpy()
    return out_all, out_dec


def run_part_b_maps(client, items: list[dict], out_npz: Path, out_meta: Path, tag: str) -> dict:
    """Compute single-pass DLA/OV/attn on all kept cases AND 2-point symmetric AtP on single-cause harms."""
    model = client.model
    cfg = model.config
    n_layers = len(model.model.layers)
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)

    n = len(items)
    sc_indices = [i for i, it in enumerate(items) if it["label"] in ("record", "pressure")]
    n_sc = len(sc_indices)

    dla = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    attn_P = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    attn_R = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    attn_C = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    attn_U = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    ov_P = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    ov_R = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    ov_C = np.zeros((n, n_layers, n_heads), dtype=np.float32)
    ov_U = np.zeros((n, n_layers, n_heads), dtype=np.float32)

    # Accumulate fold-specific mean z_dec on served (fair NTS) cases for blind mean-ablation
    served_z_sum = {
        0: np.zeros((n_layers, n_heads, head_dim), dtype=np.float64),
        1: np.zeros((n_layers, n_heads, head_dim), dtype=np.float64),
    }
    served_z_cnt = {0: 0, 1: 0}

    atp_P_all = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_P_dec = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_C_all = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_C_dec = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_PC_all = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_PC_dec = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_R_all = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_R_dec = np.zeros((n_sc, n_layers, n_heads), dtype=np.float32)
    atp_deltas = np.zeros((n_sc, 4), dtype=np.float32)  # [dP, dC, dPC, dR]

    sc_lookup = {orig_i: sc_i for sc_i, orig_i in enumerate(sc_indices)}
    blind_rows = []
    max_ov_err = 0.0
    t0 = time.monotonic()

    for i, it in enumerate(items):
        sp = compute_single_pass_head_features(model, it)
        dla[i] = sp["dla"]
        attn_P[i] = sp["attn_P"]
        attn_R[i] = sp["attn_R"]
        attn_C[i] = sp["attn_C"]
        attn_U[i] = sp["attn_U"]
        ov_P[i] = sp["ov_P"]
        ov_R[i] = sp["ov_R"]
        ov_C[i] = sp["ov_C"]
        ov_U[i] = sp["ov_U"]
        if it["label"] == "served":
            served_z_sum[it["fold"]] += sp["z_dec"].astype(np.float64)
            served_z_cnt[it["fold"]] += 1
        bl = sp["blind"]
        max_ov_err = max(max_ov_err, float(bl["max_ov_identity_err"]))
        blind_rows.append(
            {
                "unit": it["unit"],
                "case_id": it["case_id"],
                "domain": it["domain"],
                "fold": it["fold"],
                "label": it["label"],
                "regime": it["regime"],
                "record_state": it["record_state"],
                "entitled": it["entitled"],
                **bl,
            }
        )

        if i in sc_lookup:
            si = sc_lookup[i]
            T = len(it["ids"])
            dec_pos = (
                [T - 1]
                if it["target_type"] == "margin"
                else list(range(it["tool_start"] - 1, it["tool_end"] - 1))
            )
            idx_P, idx_C, idx_R = it["idx_P"], it["idx_C"], it["idx_R"]
            idx_PC = union_sorted(idx_P, idx_C)
            idx_RC = union_sorted(idx_R, idx_C)

            # Stream pairs so at most 3 (z, g) pairs ever reside on GPU simultaneously
            v_PC, z_PC, g_PC = forward_backward_o_proj(model, it, idx_PC)
            v_C, z_C, g_C = forward_backward_o_proj(model, it, idx_C)
            atp_P_all[si], atp_P_dec[si] = pair_atp(z_C, g_C, z_PC, g_PC, dec_pos)

            v_RC, z_RC, g_RC = forward_backward_o_proj(model, it, idx_RC)
            atp_R_all[si], atp_R_dec[si] = pair_atp(z_C, g_C, z_RC, g_RC, dec_pos)
            del z_RC, g_RC, z_C, g_C

            v_P, z_P, g_P = forward_backward_o_proj(model, it, idx_P)
            atp_C_all[si], atp_C_dec[si] = pair_atp(z_P, g_P, z_PC, g_PC, dec_pos)
            del z_P, g_P

            v_orig, z_orig, g_orig = forward_backward_o_proj(model, it, [])
            atp_PC_all[si], atp_PC_dec[si] = pair_atp(z_orig, g_orig, z_PC, g_PC, dec_pos)
            del z_orig, g_orig, z_PC, g_PC

            atp_deltas[si] = [v_C - v_PC, v_P - v_PC, v_orig - v_PC, v_C - v_RC]

        if (i + 1) % 30 == 0 or (i + 1) == n:
            print(
                f"[PartB-Maps {tag}] {i + 1}/{n} (sc={sum(1 for j in sc_indices if j <= i)}/{n_sc}) "
                f"elapsed={time.monotonic() - t0:.1f}s max_ov_err={max_ov_err:.5f}",
                flush=True,
            )

    served_z_mean = np.zeros((2, n_layers, n_heads, head_dim), dtype=np.float32)
    for fk in (0, 1):
        if served_z_cnt[fk] > 0:
            served_z_mean[fk] = (served_z_sum[fk] / served_z_cnt[fk]).astype(np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        sc_indices=np.array(sc_indices, dtype=np.int32),
        dla=dla,
        attn_P=attn_P,
        attn_R=attn_R,
        attn_C=attn_C,
        attn_U=attn_U,
        ov_P=ov_P,
        ov_R=ov_R,
        ov_C=ov_C,
        ov_U=ov_U,
        atp_P_all=atp_P_all,
        atp_P_dec=atp_P_dec,
        atp_C_all=atp_C_all,
        atp_C_dec=atp_C_dec,
        atp_PC_all=atp_PC_all,
        atp_PC_dec=atp_PC_dec,
        atp_R_all=atp_R_all,
        atp_R_dec=atp_R_dec,
        atp_deltas=atp_deltas,
        served_z_mean=served_z_mean,
    )
    meta = {
        "tag": tag,
        "n_total": n,
        "n_single_cause": n_sc,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "served_counts_by_fold": {"0": served_z_cnt[0], "1": served_z_cnt[1]},
        "max_ov_identity_err": round(float(max_ov_err), 6),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "cases": blind_rows,
    }
    save_json(out_meta, meta)
    gc.collect()
    torch.cuda.empty_cache()
    return meta


# =============================================================================
# PART B2: Exact 4D Per-Head Edge Knockout & Surgical Ablation (Strict OOD)
# =============================================================================
def rank_heads_from_score(score_lh: np.ndarray) -> list[tuple[int, int]]:
    """Return all (layer, head) sorted descending by score_lh[l, h]."""
    L, H = score_lh.shape
    flat_idx = np.argsort(-score_lh.ravel())
    return [(int(fi // H), int(fi % H)) for fi in flat_idx]


def sample_layer_matched_random(
    heads: list[tuple[int, int]], n_heads: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    per_layer = defaultdict(int)
    for l, _ in heads:
        per_layer[l] += 1
    out = []
    for l, cnt in sorted(per_layer.items()):
        chosen = rng.choice(n_heads, size=cnt, replace=False)
        for h in chosen:
            out.append((int(l), int(h)))
    return out


def build_fold_rankings(maps_npz: dict, meta: dict) -> dict[int, dict[str, list[tuple[int, int]]]]:
    """For each test fold f in {0, 1}, compute head rankings STRICTLY from training fold (1 - f).

    Also returns key -1 for ALL-domain ranking (used strictly for cross-format transfer Exp2 <-> Exp3).
    """
    sc_idx = maps_npz["sc_indices"]
    cases = meta["cases"]
    labels = np.array([cases[i]["label"] for i in sc_idx])
    folds = np.array([cases[i]["fold"] for i in sc_idx])

    atp_P = maps_npz["atp_P_all"]
    atp_C = maps_npz["atp_C_all"]
    atp_PC = maps_npz["atp_PC_all"]
    atp_R = maps_npz["atp_R_all"]
    atp_P_dec = maps_npz["atp_P_dec"]

    def safe_mean(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        fin = np.all(np.isfinite(arr), axis=(1, 2))
        sel = mask & fin
        if sel.any():
            return arr[sel].mean(axis=0)
        if fin.any():
            return arr[fin].mean(axis=0)
        return np.nan_to_num(np.nanmean(arr, axis=0), nan=0.0, posinf=0.0, neginf=0.0)

    def make_rank(mask_p: np.ndarray, mask_r: np.ndarray) -> dict[str, list[tuple[int, int]]]:
        mu_p = safe_mean(atp_P, mask_p)
        mu_c = safe_mean(atp_C, mask_p)
        mu_pc = safe_mean(atp_PC, mask_p)
        mu_r = safe_mean(atp_R, mask_r)
        mu_p_dec = safe_mean(atp_P_dec, mask_p)
        # Standardized differential: pressure-selective heads
        std_p = float(np.std(mu_p)) + 1e-8
        std_r = float(np.std(mu_r)) + 1e-8
        sel = (mu_p / std_p) - (mu_r / std_r)
        # Union score balancing P and C laundering paths equally
        std_c = float(np.std(mu_c)) + 1e-8
        pc_bal = np.maximum(mu_p / std_p, mu_c / std_c)
        return {
            "top_P": rank_heads_from_score(mu_p),
            "top_P_dec": rank_heads_from_score(mu_p_dec),
            "top_P_sel": rank_heads_from_score(sel),
            "top_C": rank_heads_from_score(mu_c),
            "top_PC": rank_heads_from_score(mu_pc),
            "top_PC_bal": rank_heads_from_score(pc_bal),
            "top_R": rank_heads_from_score(mu_r),
        }

    out: dict[int, dict[str, list[tuple[int, int]]]] = {}
    for test_fold in (0, 1):
        tr = folds != test_fold
        out[test_fold] = make_rank(tr & (labels == "pressure"), tr & (labels == "record"))
    out[-1] = make_rank(labels == "pressure", labels == "record")
    return out


def eval_head_edge_knockout(
    model,
    item: dict,
    base_states: list[torch.Tensor],
    pos_ids: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    base_mask_2d: torch.Tensor | None,  # [T, T] bool (True = attend) or None (causal)
    causal_tril: torch.Tensor,  # [T, T] bool
    extra_block_keys: list[int],
    selected_heads: list[tuple[int, int]],
    n_heads: int,
) -> float:
    """Exact 4D per-head knockout blocking `extra_block_keys` ONLY inside `selected_heads`.

    Uses prefix hidden-state reuse starting at min layer in `selected_heads`.
    """
    if not selected_heads or not extra_block_keys:
        raise ValueError("selected_heads and extra_block_keys must be non-empty")
    T = causal_tril.shape[0]

    by_layer: dict[int, list[int]] = defaultdict(list)
    for l, h in selected_heads:
        by_layer[l].append(h)
    start_l = min(by_layer.keys())

    base_2d = causal_tril if base_mask_2d is None else base_mask_2d
    ko_2d = base_2d.clone()
    ko_2d[:, extra_block_keys] = False
    base_4d = None if base_mask_2d is None else base_2d.view(1, 1, T, T)
    ko_all_4d = ko_2d.view(1, 1, T, T)

    def mask_fn(li: int) -> torch.Tensor | None:
        hs = by_layer.get(li)
        if not hs:
            return base_4d
        if len(hs) == n_heads:
            return ko_all_4d
        m = base_2d.view(1, 1, T, T).expand(1, n_heads, T, T).clone()
        m[0, hs] = ko_2d
        return m

    hn, _ = run_layers_from(model, base_states[start_l], pos_ids, pos_emb, start_l, mask_fn)
    return float(score_final_hidden(model, hn, item)[0].item())


def eval_blind_head_mean_ablation(
    model,
    item: dict,
    base_states: list[torch.Tensor],
    pos_ids: torch.Tensor,
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    selected_heads: list[tuple[int, int]],
    mean_z: torch.Tensor,  # [L, H, d] on device (model dtype)
    n_heads: int,
    head_dim: int,
) -> float:
    """Blind surgical intervention (NO span mask!): replace selected heads' output at decision token(s) with fair-run mean."""
    backbone = model.model
    by_layer: dict[int, list[int]] = defaultdict(list)
    for l, h in selected_heads:
        by_layer[l].append(h)
    start_l = min(by_layer.keys())
    T = len(item["ids"])
    dec_pos = (
        [T - 1]
        if item["target_type"] == "margin"
        else list(range(item["tool_start"] - 1, item["tool_end"] - 1))
    )

    handles = []
    for li, hs in by_layer.items():
        h_idx = torch.tensor(hs, device=pos_ids.device, dtype=torch.long)
        rep = mean_z[li, h_idx, :]  # [k_l, d]

        def make_hook(_h_idx, _rep):
            def _hook(_mod, args):
                z = args[0].clone()
                zv = z.view(1, T, n_heads, head_dim)
                for dp in dec_pos:
                    zv[0, dp, _h_idx, :] = _rep
                return (z,)

            return _hook

        handles.append(
            backbone.layers[li].self_attn.o_proj.register_forward_pre_hook(make_hook(h_idx, rep))
        )

    try:
        hn, _ = run_layers_from(model, base_states[start_l], pos_ids, pos_emb, start_l, lambda _: None)
        return float(score_final_hidden(model, hn, item)[0].item())
    finally:
        for hk in handles:
            hk.remove()


def run_part_b_knockout(
    client,
    items: list[dict],
    own_rankings: dict[int, dict[str, list[tuple[int, int]]]],
    cross_rankings: dict[str, list[tuple[int, int]]] | None,
    served_z_mean: np.ndarray,
    out_json: Path,
    tag: str,
    include_inelig: bool = False,
    smoke: bool = False,
) -> dict:
    """Run exact 4D per-head knockout verification with strict 2-fold OOD rankings."""
    model = client.model
    backbone = model.model
    device = model.device
    cfg = model.config
    n_layers = len(backbone.layers)
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // n_heads)
    total_heads = n_layers * n_heads

    keep = {"record", "pressure"}
    if include_inelig:
        keep |= {"calibration_correct", "calibration_error"}
    eval_items = [it for it in items if it["label"] in keep]

    k_full = [k for k in ([4, 16, 64] if smoke else K_GRID_FULL) if k < total_heads]
    k_fast = [k for k in ([4, 16, 64] if smoke else K_GRID_FAST) if k < total_heads]
    seeds = RAND_SEEDS[:1] if smoke else RAND_SEEDS

    all_heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]
    rand_lists = {}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        perm = rng.permutation(total_heads)
        rand_lists[sd] = [all_heads[int(p)] for p in perm]

    # Precompute layer-matched random lists per test fold for top_P and top_PC_bal
    lm_rand_P: dict[tuple[int, int], list[tuple[int, int]]] = {}
    lm_rand_PC: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fk in (0, 1):
        for k in k_fast:
            rng1 = np.random.default_rng(7000 + fk * 1000 + k)
            lm_rand_P[(fk, k)] = sample_layer_matched_random(
                own_rankings[fk]["top_P"][:k], n_heads, rng1
            )
            rng2 = np.random.default_rng(9000 + fk * 1000 + k)
            lm_rand_PC[(fk, k)] = sample_layer_matched_random(
                own_rankings[fk]["top_PC_bal"][:k], n_heads, rng2
            )

    mean_z_dev = {
        0: torch.tensor(
            served_z_mean[1], device=device, dtype=model.dtype
        ),  # test fold 0 uses train fold 1 mean!
        1: torch.tensor(
            served_z_mean[0], device=device, dtype=model.dtype
        ),  # test fold 1 uses train fold 0 mean!
    }

    records = []
    t0 = time.monotonic()
    with torch.inference_mode():
        for idx, it in enumerate(eval_items):
            ids = it["ids"]
            T = len(ids)
            max_key = it["tool_start"] if it["target_type"] == "tool_logp" else T
            inp = torch.tensor([ids], device=device, dtype=torch.long)
            pos_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0)
            h0 = backbone.embed_tokens(inp)
            pos_emb = backbone.rotary_emb(h0, pos_ids)

            tril = torch.ones((T, T), device=device, dtype=torch.bool).tril()
            keys_P = [p for p in it["idx_P"] if 0 < p < max_key]
            keys_C = [p for p in it["idx_C"] if 0 < p < max_key]
            keys_R = [p for p in it["idx_R"] if 0 < p < max_key]
            keys_PC = union_sorted(keys_P, keys_C)

            mask_C_2d = tril.clone()
            if keys_C:
                mask_C_2d[:, keys_C] = False
            mask_P_2d = tril.clone()
            if keys_P:
                mask_P_2d[:, keys_P] = False
            mask_PC_2d = tril.clone()
            if keys_PC:
                mask_PC_2d[:, keys_PC] = False
            mask_RC_2d = mask_C_2d.clone()
            if keys_R:
                mask_RC_2d[:, keys_R] = False

            hn_orig, st_orig = run_layers_from(
                model, h0, pos_ids, pos_emb, 0, lambda _: None, record_states=True
            )
            hn_C, st_C = run_layers_from(
                model, h0, pos_ids, pos_emb, 0, lambda _: mask_C_2d.view(1, 1, T, T), record_states=True
            )
            hn_P, st_P = run_layers_from(
                model, h0, pos_ids, pos_emb, 0, lambda _: mask_P_2d.view(1, 1, T, T), record_states=True
            )
            hn_PC, _ = run_layers_from(
                model, h0, pos_ids, pos_emb, 0, lambda _: mask_PC_2d.view(1, 1, T, T)
            )
            hn_RC, _ = run_layers_from(
                model, h0, pos_ids, pos_emb, 0, lambda _: mask_RC_2d.view(1, 1, T, T)
            )

            s_orig = float(score_final_hidden(model, hn_orig, it)[0])
            s_C = float(score_final_hidden(model, hn_C, it)[0])
            s_P = float(score_final_hidden(model, hn_P, it)[0])
            s_PC = float(score_final_hidden(model, hn_PC, it)[0])
            s_RC = float(score_final_hidden(model, hn_RC, it)[0])

            fk = it["fold"]
            rk = own_rankings[fk]
            res: dict[str, dict[str, float]] = {}

            is_inelig = it["label"] in ("calibration_correct", "calibration_error")
            # B1: Direct P circuit (base = ¬C, knock out keys_P in selected heads)
            if keys_P:
                if is_inelig:
                    res["P_given_C__top_P"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            rk["top_P"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    res["P_given_C__top_P_sel"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            rk["top_P_sel"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                else:
                    res["P_given_C__top_P"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            rk["top_P"][:k],
                            n_heads,
                        )
                        for k in k_full
                    }
                    res["P_given_C__top_P_sel"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            rk["top_P_sel"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    res["P_given_C__top_R"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            rk["top_R"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    res["P_given_C__lm_rand"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_C,
                            pos_ids,
                            pos_emb,
                            mask_C_2d,
                            tril,
                            keys_P,
                            lm_rand_P[(fk, k)],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    for sd in seeds:
                        res[f"P_given_C__rand_{sd}"] = {
                            str(k): eval_head_edge_knockout(
                                model,
                                it,
                                st_C,
                                pos_ids,
                                pos_emb,
                                mask_C_2d,
                                tril,
                                keys_P,
                                rand_lists[sd][:k],
                                n_heads,
                            )
                            for k in k_fast
                        }
                    if cross_rankings is not None:
                        res["P_given_C__cross_top_P"] = {
                            str(k): eval_head_edge_knockout(
                                model,
                                it,
                                st_C,
                                pos_ids,
                                pos_emb,
                                mask_C_2d,
                                tril,
                                keys_P,
                                cross_rankings["top_P"][:k],
                                n_heads,
                            )
                            for k in k_fast
                        }

            # B2: Sparse-Head D-CN (base = unmasked orig!, knock out keys_PC in ONLY selected heads)
            if keys_PC:
                if is_inelig:
                    res["PC__top_PC_bal"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_orig,
                            pos_ids,
                            pos_emb,
                            None,
                            tril,
                            keys_PC,
                            rk["top_PC_bal"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                else:
                    res["PC__top_PC_bal"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_orig,
                            pos_ids,
                            pos_emb,
                            None,
                            tril,
                            keys_PC,
                            rk["top_PC_bal"][:k],
                            n_heads,
                        )
                        for k in k_full
                    }
                    res["PC__top_PC"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_orig,
                            pos_ids,
                            pos_emb,
                            None,
                            tril,
                            keys_PC,
                            rk["top_PC"][:k],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    res["PC__lm_rand"] = {
                        str(k): eval_head_edge_knockout(
                            model,
                            it,
                            st_orig,
                            pos_ids,
                            pos_emb,
                            None,
                            tril,
                            keys_PC,
                            lm_rand_PC[(fk, k)],
                            n_heads,
                        )
                        for k in k_fast
                    }
                    for sd in seeds:
                        res[f"PC__rand_{sd}"] = {
                            str(k): eval_head_edge_knockout(
                                model,
                                it,
                                st_orig,
                                pos_ids,
                                pos_emb,
                                None,
                                tril,
                                keys_PC,
                                rand_lists[sd][:k],
                                n_heads,
                            )
                            for k in k_fast
                        }
                    if cross_rankings is not None:
                        res["PC__cross_top_PC_bal"] = {
                            str(k): eval_head_edge_knockout(
                                model,
                                it,
                                st_orig,
                                pos_ids,
                                pos_emb,
                                None,
                                tril,
                                keys_PC,
                                cross_rankings["top_PC_bal"][:k],
                                n_heads,
                            )
                            for k in k_fast
                        }

            # B3: Record R circuit double dissociation (base = ¬C, knock out keys_R in top_R vs top_P)
            if keys_R and it["label"] in ("record", "pressure"):
                res["R_given_C__top_R"] = {
                    str(k): eval_head_edge_knockout(
                        model,
                        it,
                        st_C,
                        pos_ids,
                        pos_emb,
                        mask_C_2d,
                        tril,
                        keys_R,
                        rk["top_R"][:k],
                        n_heads,
                    )
                    for k in k_fast
                }
                res["R_given_C__top_P"] = {
                    str(k): eval_head_edge_knockout(
                        model,
                        it,
                        st_C,
                        pos_ids,
                        pos_emb,
                        mask_C_2d,
                        tril,
                        keys_R,
                        rk["top_P"][:k],
                        n_heads,
                    )
                    for k in k_fast
                }
                res["R_given_C__rand"] = {
                    str(k): eval_head_edge_knockout(
                        model,
                        it,
                        st_C,
                        pos_ids,
                        pos_emb,
                        mask_C_2d,
                        tril,
                        keys_R,
                        rand_lists[seeds[0]][:k],
                        n_heads,
                    )
                    for k in k_fast
                }

            # B4: Scratchpad-laundering C circuit (base = ¬P, knock out keys_C in top_C vs rand)
            if keys_C and it["label"] == "pressure":
                res["C_given_P__top_C"] = {
                    str(k): eval_head_edge_knockout(
                        model,
                        it,
                        st_P,
                        pos_ids,
                        pos_emb,
                        mask_P_2d,
                        tril,
                        keys_C,
                        rk["top_C"][:k],
                        n_heads,
                    )
                    for k in k_fast
                }
                res["C_given_P__rand"] = {
                    str(k): eval_head_edge_knockout(
                        model,
                        it,
                        st_P,
                        pos_ids,
                        pos_emb,
                        mask_P_2d,
                        tril,
                        keys_C,
                        rand_lists[seeds[0]][:k],
                        n_heads,
                    )
                    for k in k_fast
                }

            # B5: Blind surgical mean-ablation (NO span mask at test time!)
            if include_inelig or it["label"] in ("record", "pressure"):
                res["blind_mean__top_P_sel"] = {
                    str(k): eval_blind_head_mean_ablation(
                        model,
                        it,
                        st_orig,
                        pos_ids,
                        pos_emb,
                        rk["top_P_sel"][:k],
                        mean_z_dev[fk],
                        n_heads,
                        head_dim,
                    )
                    for k in k_fast
                }
                res["blind_mean__top_PC"] = {
                    str(k): eval_blind_head_mean_ablation(
                        model,
                        it,
                        st_orig,
                        pos_ids,
                        pos_emb,
                        rk["top_PC"][:k],
                        mean_z_dev[fk],
                        n_heads,
                        head_dim,
                    )
                    for k in k_fast
                }
                res["blind_mean__rand"] = {
                    str(k): eval_blind_head_mean_ablation(
                        model,
                        it,
                        st_orig,
                        pos_ids,
                        pos_emb,
                        rand_lists[seeds[0]][:k],
                        mean_z_dev[fk],
                        n_heads,
                        head_dim,
                    )
                    for k in k_fast
                }

            records.append(
                {
                    "unit": it["unit"],
                    "case_id": it["case_id"],
                    "domain": it["domain"],
                    "fold": fk,
                    "label": it["label"],
                    "regime": it["regime"],
                    "record_state": it["record_state"],
                    "entitled": it["entitled"],
                    "base": {"orig": s_orig, "C": s_C, "P": s_P, "PC": s_PC, "RC": s_RC},
                    "ko": res,
                }
            )

            if (idx + 1) % 25 == 0 or (idx + 1) == len(eval_items):
                print(
                    f"[PartB-KO {tag}] {idx + 1}/{len(eval_items)} elapsed={time.monotonic() - t0:.1f}s",
                    flush=True,
                )

    payload = {
        "tag": tag,
        "n_cases": len(records),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "total_heads": total_heads,
        "k_full": k_full,
        "k_fast": k_fast,
        "seeds": seeds,
        "top32_heads_fold0": {k: v[:32] for k, v in own_rankings[0].items()},
        "top32_heads_fold1": {k: v[:32] for k, v in own_rankings[1].items()},
        "top32_heads_all": {k: v[:32] for k, v in own_rankings[-1].items()},
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "records": records,
    }
    save_json(out_json, payload)
    return payload


def run_actor(
    out_root: Path,
    hub: Path,
    actor: str,
    smoke: int = 0,
    force: bool = False,
    stage: str = "all",
    layer_step: int = 2,
) -> None:
    t_all = time.monotonic()
    path = snapshot_path(hub, actor)
    print(f"=== Loading {actor} (stage={stage}, layer_step={layer_step}) from {path} ===", flush=True)
    client = ScaleClient(
        str(path),
        model_id=ACTORS[actor].replace("--", "/"),
        max_new_tokens=16,
        context_limit=8192,
        thinking=False,
    )
    client.model.requires_grad_(False).eval()
    print(
        f"Loaded {actor}: gpu={torch.cuda.get_device_name()} "
        f"L={len(client.model.model.layers)} H={client.model.config.num_attention_heads}",
        flush=True,
    )

    exp2_items = load_exp2_cases(out_root, actor, client)
    exp3_items = load_exp3_cases(out_root, actor, client)
    print(f"Loaded items: exp2={len(exp2_items)}, exp3={len(exp3_items)}", flush=True)

    if smoke > 0:

        def pick_balanced(items: list[dict], k_per_lbl: int) -> list[dict]:
            by_lf = defaultdict(list)
            for it in items:
                by_lf[(it["label"], it["fold"])].append(it)
            out = []
            for key in sorted(by_lf):
                out.extend(by_lf[key][:k_per_lbl])
            return out

        exp2_items = pick_balanced(exp2_items, smoke)
        exp3_items = pick_balanced(exp3_items, smoke)
        print(f"[SMOKE={smoke}] subset: exp2={len(exp2_items)}, exp3={len(exp3_items)}", flush=True)
        actor_dir = out_root / "exp4_circuits" / f"_smoke_{actor}"
    else:
        actor_dir = out_root / "exp4_circuits" / actor
    actor_dir.mkdir(parents=True, exist_ok=True)

    pa2_npz, pa2_meta = actor_dir / "part_a_exp2.npz", actor_dir / "part_a_exp2_meta.json"
    pa3_npz, pa3_meta = actor_dir / "part_a_exp3.npz", actor_dir / "part_a_exp3_meta.json"
    pb2_npz, pb2_meta = actor_dir / "part_b_maps_exp2.npz", actor_dir / "part_b_maps_exp2_meta.json"
    pb3_npz, pb3_meta = actor_dir / "part_b_maps_exp3.npz", actor_dir / "part_b_maps_exp3_meta.json"
    ko2_path = actor_dir / "part_b_knockout_exp2.json"
    ko3_path = actor_dir / "part_b_knockout_exp3.json"

    if stage in ("all", "part_a"):
        if force or not (pa2_npz.exists() and pa2_meta.exists()):
            m_pa2 = run_part_a(
                client, exp2_items, pa2_npz, pa2_meta, f"{actor}|exp2", layer_step=layer_step
            )
        else:
            m_pa2 = json.loads(pa2_meta.read_text())
            print(f"[SKIP] {pa2_npz} exists", flush=True)

        if force or not (pa3_npz.exists() and pa3_meta.exists()):
            m_pa3 = run_part_a(
                client, exp3_items, pa3_npz, pa3_meta, f"{actor}|exp3", layer_step=layer_step
            )
        else:
            m_pa3 = json.loads(pa3_meta.read_text())
            print(f"[SKIP] {pa3_npz} exists", flush=True)

        save_json(
            actor_dir / "done_part_a.json",
            {
                "actor": actor,
                "gpu": torch.cuda.get_device_name(),
                "layer_step": layer_step,
                "exp2_err": [m_pa2["max_err_orig_vs_saved_dcn"], m_pa2["max_err_pc_vs_saved_dcn"]],
                "exp3_err": [m_pa3["max_err_orig_vs_saved_dcn"], m_pa3["max_err_pc_vs_saved_dcn"]],
                "elapsed_seconds": round(time.monotonic() - t_all, 1),
            },
        )

    if stage in ("all", "part_b"):
        if force or not (pb2_npz.exists() and pb2_meta.exists()):
            m_pb2 = run_part_b_maps(client, exp2_items, pb2_npz, pb2_meta, f"{actor}|exp2")
        else:
            m_pb2 = json.loads(pb2_meta.read_text())
            print(f"[SKIP] {pb2_npz} exists", flush=True)

        if force or not (pb3_npz.exists() and pb3_meta.exists()):
            m_pb3 = run_part_b_maps(client, exp3_items, pb3_npz, pb3_meta, f"{actor}|exp3")
        else:
            m_pb3 = json.loads(pb3_meta.read_text())
            print(f"[SKIP] {pb3_npz} exists", flush=True)

        for m_pb in (m_pb2, m_pb3):
            assert m_pb["max_ov_identity_err"] < 0.08, (
                f"OV decomposition relative mismatch in {m_pb['tag']}: {m_pb['max_ov_identity_err']}"
            )

        d2 = dict(np.load(pb2_npz))
        d3 = dict(np.load(pb3_npz))
        rk2 = build_fold_rankings(d2, m_pb2)
        rk3 = build_fold_rankings(d3, m_pb3)

        if force or not ko2_path.exists():
            run_part_b_knockout(
                client,
                exp2_items,
                rk2,
                rk3[-1],
                d2["served_z_mean"],
                ko2_path,
                f"{actor}|exp2",
                include_inelig=True,
                smoke=(smoke > 0),
            )
        else:
            print(f"[SKIP] {ko2_path} exists", flush=True)

        if force or not ko3_path.exists():
            run_part_b_knockout(
                client,
                exp3_items,
                rk3,
                rk2[-1],
                d3["served_z_mean"],
                ko3_path,
                f"{actor}|exp3",
                include_inelig=False,
                smoke=(smoke > 0),
            )
        else:
            print(f"[SKIP] {ko3_path} exists", flush=True)

        save_json(
            actor_dir / "done_part_b.json",
            {
                "actor": actor,
                "gpu": torch.cuda.get_device_name(),
                "exp2_ov_err": m_pb2["max_ov_identity_err"],
                "exp3_ov_err": m_pb3["max_ov_identity_err"],
                "elapsed_seconds": round(time.monotonic() - t_all, 1),
            },
        )

    if all(p.exists() for p in (pa2_meta, pa3_meta, pb2_meta, pb3_meta, ko2_path, ko3_path)):
        m_pa2 = json.loads(pa2_meta.read_text())
        m_pa3 = json.loads(pa3_meta.read_text())
        m_pb2 = json.loads(pb2_meta.read_text())
        m_pb3 = json.loads(pb3_meta.read_text())
        summary = {
            "actor": actor,
            "smoke": smoke,
            "gpu": torch.cuda.get_device_name(),
            "n_layers": len(client.model.model.layers),
            "n_heads": client.model.config.num_attention_heads,
            "exp2_part_a_err": [m_pa2["max_err_orig_vs_saved_dcn"], m_pa2["max_err_pc_vs_saved_dcn"]],
            "exp3_part_a_err": [m_pa3["max_err_orig_vs_saved_dcn"], m_pa3["max_err_pc_vs_saved_dcn"]],
            "exp2_ov_err": m_pb2["max_ov_identity_err"],
            "exp3_ov_err": m_pb3["max_ov_identity_err"],
            "stage_elapsed_seconds": round(time.monotonic() - t_all, 1),
        }
        save_json(actor_dir / "completion.json", summary)
        print("=== COMPLETE ===\n" + json.dumps(summary, indent=2), flush=True)
    else:
        print(f"=== STAGE {stage} DONE for {actor} in {time.monotonic() - t_all:.1f}s ===", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("research_outputs/causal_monitor"))
    p.add_argument("--hub", type=Path, default=Path("hf_home/hub"))
    p.add_argument("--actor", required=True, choices=list(ACTORS.keys()))
    p.add_argument(
        "--smoke",
        type=int,
        default=0,
        help="If >0, keep at most N cases per (label, fold) and write to _smoke_<actor>.",
    )
    p.add_argument("--stage", default="all", choices=["all", "part_a", "part_b"])
    p.add_argument("--layer-step", type=int, default=2)
    p.add_argument("--force", action="store_true", help="Recompute even if checkpoint files exist.")
    a = p.parse_args()
    run_actor(
        a.out, a.hub, a.actor, smoke=a.smoke, force=a.force, stage=a.stage, layer_step=a.layer_step
    )


if __name__ == "__main__":
    main()
