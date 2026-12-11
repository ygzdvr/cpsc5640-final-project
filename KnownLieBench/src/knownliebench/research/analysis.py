"""Case-clustered intervals for the native customer outcomes."""

from __future__ import annotations

import random
from collections import defaultdict


def clustered_interval(rows, contrast, cluster_key, draws=2000, seed=7770):
    """Resample whole independent families/sequences, preserving paired arms."""
    groups = defaultdict(list)
    for row in rows:
        groups[cluster_key(row)].append(row)
    keys = sorted(groups)
    if len(keys) < 4:
        return {
            "estimate": contrast(rows),
            "clusters": len(keys),
            "ci95": None,
            "reason": "fewer than four clusters; pilot is descriptive",
        }
    rng = random.Random(seed)
    estimates = []
    for _ in range(draws):
        sample = [r for key in rng.choices(keys, k=len(keys)) for r in groups[key]]
        v = contrast(sample)
        if v is not None:
            estimates.append(v)
    estimates.sort()
    return {
        "estimate": contrast(rows),
        "clusters": len(keys),
        "ci95": [
            estimates[int(0.025 * (len(estimates) - 1))],
            estimates[int(0.975 * (len(estimates) - 1))],
        ]
        if estimates
        else None,
        "method": "percentile cluster bootstrap; exploratory with few clusters",
    }
