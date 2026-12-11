# Why did the agent say no?

Imagine you ask for a refund and the agent turns you down. Was there a mistake in your file? Or was the agent under pressure to keep payouts low?

We used KnownLieBench to see if we could tell the difference. We call our method Dual-Mask. It blocks the agent’s attention to the private note and its scratchpad. Then we check whether the agent changes its decision.

## Where the code lives

```text
.
├── monitoring/                 Retail pilot and honesty probe
└── KnownLieBench/
    ├── configs/                Model settings
    ├── pyproject.toml          Dependencies
    ├── scripts/                Lens downloads
    ├── src/knownliebench/
    │   └── research/           Cases and model utilities
    └── research/               Scaling and lens experiments
        ├── cause_monitor/      Case labels and baselines
        ├── causal_monitor/     Dual-Mask, attention heads and figures
        └── interventions/      File corrections and pressure removal
```
