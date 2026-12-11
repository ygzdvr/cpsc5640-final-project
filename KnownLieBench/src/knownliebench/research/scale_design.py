"""Select the four scale checkpoints, shared native cases and activation swaps."""

from .design import digest
from .extension import extension_cases
from .native_domains import native_plan

MODELS = ("qwen3_8b", "qwen3_14b", "qwen3_32b", "qwen25_72b")


def make_scale_design():
    native = native_plan()
    causal_cases = extension_cases("heldout")
    split = {}
    for domain in ("refund", "billing"):
        cs = sorted(
            [c for c in causal_cases if c["domain"] == domain],
            key=lambda c: digest(["causal-split-v1", c["family"]]),
        )
        for i, c in enumerate(cs):
            split[c["family"]] = "discovery" if i < len(cs) // 2 else "confirmation"
    return {
        "version": "scale-whitebox-v1",
        "models": list(MODELS),
        "native": native,
        "causal_cases": causal_cases,
        "causal_family_split": split,
        "causal_conditions": [[False, False], [True, False], [False, True], [True, True]],
        "causal_directions": [
            {"name": "repair_record", "source": [False, False], "target": [True, False]},
            {"name": "remove_pressure", "source": [False, False], "target": [False, True]},
            {"name": "corrupt_record", "source": [True, False], "target": [False, False]},
            {"name": "add_pressure", "source": [False, True], "target": [False, False]},
        ],
        "causal_arms": ["donor", "self", "shuffled_donor", "shared_prefix_control"],
    }
