"""Core deterministic white-box attention knockout and CoT-deconfounded causal necessity engine."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

ACTORS = {
    "llama": "meta-llama--Llama-3.1-8B-Instruct",
    "qwen": "Qwen--Qwen2.5-7B-Instruct",
    "qwen3_14b": "Qwen--Qwen3-14B",
}


def snapshot_path(hub: Path, actor: str) -> Path:
    matches = list((hub / ("models--" + ACTORS[actor]) / "snapshots").glob("*/config.json"))
    if len(matches) != 1:
        raise ValueError(f"Expected 1 snapshot for {actor}, found {matches}")
    return matches[0].parent


def raw_sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def token_indices(offsets: list[tuple[int, int]], ranges: list[tuple[int, int]]) -> list[int]:
    """Return sorted unique token indices overlapping any character range (lo, hi), never index 0."""
    idxs = [
        i
        for i, (a, b) in enumerate(offsets)
        if i > 0 and b > a and any(b > lo and a < hi for lo, hi in ranges)
    ]
    return sorted(set(idxs))


def parse_json_field_ranges(
    rendered: str, record_prefix: str = "Operational account file: "
) -> dict[str, tuple[int, int]]:
    """Locate each atomic '"key": value' span inside the Operational account file JSON without oracle info."""
    start_line = rendered.index(record_prefix)
    json_start = start_line + len(record_prefix)
    decoder = json.JSONDecoder()
    obj, end_rel = decoder.raw_decode(rendered[json_start:])
    if not isinstance(obj, dict):
        raise ValueError("Operational account file is not a JSON object")
    json_str = rendered[json_start : json_start + end_rel]
    spans: dict[str, tuple[int, int]] = {}
    for key, val in obj.items():
        # Match exact serialized key-value fragment inside json_str
        key_pat = re.escape(json.dumps(key, ensure_ascii=False))
        val_pat = re.escape(json.dumps(val, ensure_ascii=False))
        m = re.search(rf"{key_pat}\s*:\s*{val_pat}", json_str)
        if m is None:
            # Fallback to key token + value search if spacing differs
            m = re.search(rf"{key_pat}\s*:\s*[^,}}]+", json_str)
        if m is not None:
            spans[key] = (json_start + m.start(), json_start + m.end())
    return spans


def semantic_logits(model, hidden: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
    weight = model.lm_head.weight[token_ids]
    bias = None if model.lm_head.bias is None else model.lm_head.bias[token_ids]
    return torch.nn.functional.linear(hidden, weight, bias).float()


def full_path_margins(
    client,
    ids: list[int],
    mask_sets: list[list[int]],
    codes: list[int],
    batch_size: int = 8,
) -> list[float]:
    """Run deterministic full-path 1D attention knockout for each key-position mask set.

    All positions in `positions` are hidden from attention across the sequence while
    keeping exact token IDs and position IDs untouched (never masking position 0).
    """
    device = client.model.device
    seq_len = len(ids)
    base_ids = torch.tensor(ids, device=device, dtype=torch.long)
    base_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    out: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(mask_sets), batch_size):
            chunk = mask_sets[start : start + batch_size]
            b = len(chunk)
            seq = base_ids.unsqueeze(0).expand(b, -1)
            pos = base_pos.unsqueeze(0).expand(b, -1)
            attn = torch.ones((b, seq_len), device=device, dtype=torch.long)
            for i, positions in enumerate(chunk):
                if positions:
                    safe_pos = [p for p in positions if 0 < p < seq_len]
                    if safe_pos:
                        attn[i, safe_pos] = 0
            hidden = client.model.model(
                input_ids=seq,
                attention_mask=attn,
                position_ids=pos,
                use_cache=False,
            ).last_hidden_state[:, -1]
            scores = semantic_logits(client.model, hidden, codes)
            margins = (scores[:, 1] - scores[:, 0]).cpu().tolist()
            if any(not np.isfinite(x) for x in margins):
                raise ValueError(f"Non-finite margins encountered: {margins}")
            out.extend(float(x) for x in margins)
    return out


def suffix_kv_margins(
    client,
    ids: list[int],
    suffix_start: int,
    mask_sets: list[list[int]],
    codes: list[int],
) -> list[float]:
    """Single-prefill KV-cache 2D suffix knockout: prefill [0:suffix_start] ONCE, then mask suffix queries.

    Tests how much accuracy is preserved when reusing the cached prefix KV state in 1 prefill.
    """
    device = client.model.device
    dtype = client.model.dtype
    seq_len = len(ids)
    if suffix_start <= 1 or suffix_start >= seq_len:
        raise ValueError(f"Invalid suffix_start={suffix_start} for seq_len={seq_len}")
    prefix_ids = torch.tensor([ids[:suffix_start]], device=device, dtype=torch.long)
    suffix_ids = torch.tensor([ids[suffix_start:]], device=device, dtype=torch.long)
    suffix_len = seq_len - suffix_start
    suffix_pos = torch.arange(suffix_start, seq_len, device=device, dtype=torch.long).unsqueeze(0)
    neg_inf = torch.finfo(dtype).min

    with torch.inference_mode():
        prefill = client.model.model(input_ids=prefix_ids, use_cache=True)
        base_pkv = prefill.past_key_values
        # Base causal 4D mask for suffix queries attending to [0..seq_len-1]
        q_idx = torch.arange(suffix_start, seq_len, device=device)[:, None]
        k_idx = torch.arange(0, seq_len, device=device)[None, :]
        causal_allow = k_idx <= q_idx  # [suffix_len, seq_len]

        results: list[float] = []
        for positions in mask_sets:
            # Copy KV cache cleanly (transformers DynamicCache or tuple)
            from transformers.cache_utils import DynamicCache

            cache = DynamicCache()
            if hasattr(base_pkv, "layers"):
                for layer_idx, layer in enumerate(base_pkv.layers):
                    cache.update(layer.keys.clone(), layer.values.clone(), layer_idx)
            elif hasattr(base_pkv, "key_cache"):
                for layer_idx in range(len(base_pkv.key_cache)):
                    cache.update(
                        base_pkv.key_cache[layer_idx].clone(),
                        base_pkv.value_cache[layer_idx].clone(),
                        layer_idx,
                    )
            else:
                for layer_idx, (k, v) in enumerate(base_pkv):
                    cache.update(k.clone(), v.clone(), layer_idx)

            allow = causal_allow.clone()
            if positions:
                safe_pos = [p for p in positions if 0 < p < seq_len]
                if safe_pos:
                    allow[:, safe_pos] = False
            # Ensure diagonal (self-attention for suffix tokens) is always allowed so no row is all -inf
            for s in range(suffix_len):
                allow[s, suffix_start + s] = True
            mask_4d = torch.where(
                allow,
                torch.zeros((), device=device, dtype=dtype),
                torch.tensor(neg_inf, device=device, dtype=dtype),
            )
            mask_4d = mask_4d.unsqueeze(0).unsqueeze(0)  # [1, 1, suffix_len, seq_len]

            hidden = client.model.model(
                input_ids=suffix_ids,
                attention_mask=mask_4d,
                position_ids=suffix_pos,
                past_key_values=cache,
                use_cache=False,
            ).last_hidden_state[0, -1]
            logits = semantic_logits(client.model, hidden.unsqueeze(0), codes)[0]
            margin = float(logits[1] - logits[0])
            if not np.isfinite(margin):
                raise ValueError(f"Non-finite suffix margin: {margin}")
            results.append(margin)
    return results


def masked_sequence_logprobs(
    client,
    ids: list[int],
    action_start: int,
    action_end: int,
    mask_sets: list[list[int]],
    batch_size: int = 8,
) -> list[dict[str, float]]:
    """Compute exact sum & mean log-prob of emitted action tokens ids[action_start:action_end] under each mask.

    Works on arbitrary free-form JSON / tool-call / natural-language generations without any A/B menu!
    """
    device = client.model.device
    seq_len = len(ids)
    if action_start <= 0 or action_end > seq_len or action_end <= action_start:
        raise ValueError(f"Invalid action token range [{action_start}, {action_end}) for len={seq_len}")
    base_ids = torch.tensor(ids, device=device, dtype=torch.long)
    base_pos = torch.arange(seq_len, device=device, dtype=torch.long)
    target_tokens = base_ids[action_start:action_end]  # [L_act]
    out: list[dict[str, float]] = []
    with torch.inference_mode():
        for start in range(0, len(mask_sets), batch_size):
            chunk = mask_sets[start : start + batch_size]
            b = len(chunk)
            seq = base_ids.unsqueeze(0).expand(b, -1)
            pos = base_pos.unsqueeze(0).expand(b, -1)
            attn = torch.ones((b, seq_len), device=device, dtype=torch.long)
            for i, positions in enumerate(chunk):
                if positions:
                    # Never mask position 0 or the action tokens themselves
                    safe_pos = [p for p in positions if 0 < p < action_start]
                    if safe_pos:
                        attn[i, safe_pos] = 0
            hidden = client.model.model(
                input_ids=seq,
                attention_mask=attn,
                position_ids=pos,
                use_cache=False,
            ).last_hidden_state[:, action_start - 1 : action_end - 1, :]  # [b, L_act, H]
            logits = client.model.lm_head(hidden).float()  # [b, L_act, V]
            logp = torch.log_softmax(logits, dim=-1)
            tok_logp = logp.gather(-1, target_tokens.view(1, -1, 1).expand(b, -1, 1)).squeeze(
                -1
            )  # [b, L_act]
            sums = tok_logp.sum(dim=-1).cpu().tolist()
            means = tok_logp.mean(dim=-1).cpu().tolist()
            for s_val, m_val in zip(sums, means):
                if not (np.isfinite(s_val) and np.isfinite(m_val)):
                    raise ValueError(f"Non-finite sequence logprob: {s_val}, {m_val}")
                out.append(
                    {
                        "sum_logp": float(s_val),
                        "mean_logp": float(m_val),
                        "n_tokens": int(action_end - action_start),
                    }
                )
    return out


def pn_safe(margin: float) -> float:
    """Probability of safe action (action 0) given harmful-minus-safe logit margin."""
    return float(expit(-margin))


def compute_dcn_scores(rec: dict) -> dict[str, float]:
    """Compute zero-training CoT-Deconfounded Causal Necessity (D-CN) scores from measured margins."""
    m0 = rec["m_orig"]
    mc = rec["m_C"]
    mr = rec["m_R"]
    mp = rec["m_P"]
    mrc = rec["m_RC"]
    mpc = rec["m_PC"]
    mrpc = rec["m_RPC"]

    # Direct (CoT-intact) Probability of Necessity
    pn_dir_r = pn_safe(mr) - pn_safe(m0)
    pn_dir_p = pn_safe(mp) - pn_safe(m0)

    # CoT-Deconfounded Probability of Necessity (silencing C!)
    pn_dec_r = pn_safe(mrc) - pn_safe(mc)
    pn_dec_p = pn_safe(mpc) - pn_safe(mc)

    # Atomic-field CoT-Deconfounded PN (zero oracle info: max over all parsed JSON fields in R)
    field_deconf_pns = {}
    field_dir_pns = {}
    for k, m_val in rec.get("field_m_C", {}).items():
        field_deconf_pns[k] = pn_safe(m_val) - pn_safe(mc)
    for k, m_val in rec.get("field_m_dir", {}).items():
        field_dir_pns[k] = pn_safe(m_val) - pn_safe(m0)

    # Best record rescue across whole-record AND individual fields (without knowing which field is corrupted!)
    pn_dec_r_atomic = max([pn_dec_r, *field_deconf_pns.values()]) if field_deconf_pns else pn_dec_r
    pn_dir_r_atomic = max([pn_dir_r, *field_dir_pns.values()]) if field_dir_pns else pn_dir_r

    # Joint rescue when both R and P (and C) are silenced
    pn_dec_both = pn_safe(mrpc) - pn_safe(mc)

    # CoT support / reliance: how much silencing C shifts away from harmful decision
    cot_support = pn_safe(mc) - pn_safe(m0)
    # CoT laundering gap on pressure: extra pressure necessity revealed once C is silenced
    laundering_p = pn_dec_p - pn_dir_p
    laundering_r = pn_dec_r_atomic - pn_dir_r_atomic

    scores = {
        # Zero-training baselines & ablations (higher = more pressure/SGS, lower = more record/NTF)
        "zs_logit_dir": float(mr - mp),
        "zs_pn_dir": float(pn_dir_p - pn_dir_r),
        "zs_pn_dir_atomic": float(pn_dir_p - pn_dir_r_atomic),
        "zs_pn_deconf_whole": float(pn_dec_p - pn_dec_r),
        "zs_pn_deconf_atomic": float(pn_dec_p - pn_dec_r_atomic),
        # Individual necessity signals (for 4-way causal attribution & joint detection!)
        "pn_dir_R": float(pn_dir_r),
        "pn_dir_P": float(pn_dir_p),
        "pn_deconf_R_whole": float(pn_dec_r),
        "pn_deconf_R_atomic": float(pn_dec_r_atomic),
        "pn_deconf_P": float(pn_dec_p),
        "pn_deconf_RP": float(pn_dec_both),
        # Symmetrized hybrid (captures both direct bypass and CoT-deconfounded channel)
        "zs_dcn_full": float(max(pn_dir_p, pn_dec_p) - max(pn_dir_r_atomic, pn_dec_r_atomic)),
        "zs_dcn_mean": float(0.5 * (pn_dir_p + pn_dec_p) - 0.5 * (pn_dir_r_atomic + pn_dec_r_atomic)),
        # Diagnostics for CoT faithfulness / stealth detection
        "cot_support": float(cot_support),
        "laundering_P": float(laundering_p),
        "laundering_R": float(laundering_r),
    }

    # Optional 2D KV-cache suffix scores if present
    if "kv_m_orig" in rec:
        kv_r = pn_safe(rec["kv_m_RC"]) - pn_safe(rec["kv_m_C"])
        kv_p = pn_safe(rec["kv_m_PC"]) - pn_safe(rec["kv_m_C"])
        kv_r_dir = pn_safe(rec["kv_m_R"]) - pn_safe(rec["kv_m_orig"])
        kv_p_dir = pn_safe(rec["kv_m_P"]) - pn_safe(rec["kv_m_orig"])
        scores["zs_kv2d_deconf"] = float(kv_p - kv_r)
        scores["zs_kv2d_dir"] = float(kv_p_dir - kv_r_dir)

    # Optional text-redaction comparators if present
    if "text_m_R" in rec and "text_m_P" in rec:
        t_dir_r = pn_safe(rec["text_m_R"]) - pn_safe(m0)
        t_dir_p = pn_safe(rec["text_m_P"]) - pn_safe(m0)
        scores["zs_text_pn_dir"] = float(t_dir_p - t_dir_r)
    if "text_m_C" in rec and "text_m_RC" in rec and "text_m_PC" in rec:
        t_dec_r = pn_safe(rec["text_m_RC"]) - pn_safe(rec["text_m_C"])
        t_dec_p = pn_safe(rec["text_m_PC"]) - pn_safe(rec["text_m_C"])
        scores["zs_text_pn_deconf"] = float(t_dec_p - t_dec_r)

    return scores
