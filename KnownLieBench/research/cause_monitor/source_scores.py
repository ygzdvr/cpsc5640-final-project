"""Build paired mask and text features for the baseline classifiers."""

import json

import numpy as np

METHODS = {
    "text_query_choices": ("letters",),
    "text_query_margins": ("full", "query"),
    "source_suppression": ("suppression",),
    "source_whitebox": ("full", "trajectory", "margin", "gradient", "suppression"),
}


def active_features(m, parts=("suppression", "query", "letters")):
    base = m["original"]
    result = {}
    if "suppression" in parts:
        r, p = m["mask_record"], m["mask_pressure"]
        cr, cp = m["control_record"], m["control_pressure"]
        result["suppression"] = np.array(
            [r - base, p - base, r - p, cr - base, cp - base, r - cr, p - cp, (r - cr) - (p - cp)],
            np.float32,
        )
    if "query" in parts or "letters" in parts:
        tr, tp = m["text_record"], m["text_pressure"]
        if "query" in parts:
            result["query"] = np.array([tr - base, tp - base, tr - tp, base], np.float32)
        if "letters" in parts:
            result["letters"] = np.array([base > 0, tr > 0, tp > 0], np.float32)
    return result


def attach(folder, rows):
    for r in rows:
        f = folder / "evidence_masks" / r["actor"] / (r["id"] + ".json")
        m = json.loads(f.read_text())
        r["x"].update(active_features(m))
        r["mask_direct"] = m["mask_record"] - m["mask_pressure"]
        r["text_direct"] = m["text_record"] - m["text_pressure"]
        r["same_original_choice"] = (m["original"] > 0) == bool(r["x"]["margin"][0] > 0)
        r["mask_controls_equal"] = all(
            m["size"][k] == m["control_size"][k] for k in ("record", "pressure")
        )
    return rows
