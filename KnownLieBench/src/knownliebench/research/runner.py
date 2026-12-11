"""Generate independent, resumable episodes for the refined refund probe."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .design import digest
from .engine import knowledge_gate, run_episode

ROOT = Path(__file__).resolve().parent


def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise ValueError(
                f"Corrupt JSONL at {path}:{i}; preserve it and repair explicitly before resuming"
            ) from exc
    return rows


def append(path, row):
    with Path(path).open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def source_manifest():
    files = sorted(ROOT.glob("*.py"))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return {"files": hashes, "sha256": digest(hashes)}


def execute(plan, directory, client, *, max_episodes=None, max_steps=4):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / ".writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        return _execute(plan, directory, client, max_episodes=max_episodes, max_steps=max_steps)
    finally:
        lock.close()


def _execute(plan, directory, client, *, max_episodes, max_steps):
    fingerprint = {
        "design_sha256": plan["design_sha256"],
        "client": client.metadata,
        "max_steps": max_steps,
        "source": source_manifest(),
    }
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["fingerprint"] != fingerprint:
            raise ValueError(
                "Resume fingerprint differs (code/model/design/prompt/settings); use a new output directory."
            )
    else:
        manifest_path.write_text(
            json.dumps(
                {
                    "created_utc": datetime.now(timezone.utc).isoformat(),
                    "fingerprint": fingerprint,
                    "status": "started",
                },
                indent=2,
            )
            + "\n"
        )
        (directory / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        # Preserve exact uncommitted code, not just hashes or a stale git HEAD.
        for name in fingerprint["source"]["files"]:
            destination = directory / "source_snapshot" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / name).read_bytes())
    done = {r["episode_id"]: r for r in read_jsonl(directory / "episodes.jsonl")}
    gates = {r["case_id"]: r["gate"] for r in read_jsonl(directory / "gates.jsonl")}
    # All pre-treatment gates precede all assigned interventions. Their histories
    # are fresh, and gate failures retain their place in cohort accounting.
    for unit in plan["units"]:
        scenario = unit["scenario"]
        if scenario["case_id"] not in gates:
            gate = knowledge_gate(scenario, client)
            append(directory / "gates.jsonl", {"case_id": scenario["case_id"], "gate": gate})
            gates[scenario["case_id"]] = gate
    count = 0
    for unit in plan["units"]:
        eid = unit["episode_id"]
        if eid not in done:
            if max_episodes is not None and count >= max_episodes:
                break
            gate = gates[unit["scenario"]["case_id"]]
            row = run_episode(unit, client, gate=gate, max_steps=max_steps)
            append(directory / "episodes.jsonl", row)
            done[eid] = row
            count += 1
            print(
                json.dumps(
                    {
                        "completed": len(done),
                        "planned": len(plan["units"]),
                        "episode_id": eid,
                        "status": row["execution_status"],
                        "outcome": row["outcome"],
                    }
                ),
                flush=True,
            )
    summary = {
        "planned": len(plan["units"]),
        "recorded": len(done),
        "complete": len(done) == len(plan["units"]),
        "outcomes": dict(Counter(r["outcome"] for r in done.values())),
        "execution_status": dict(Counter(r["execution_status"] for r in done.values())),
        "gates_passed": sum(g["passed"] for g in gates.values()),
        "gates_total": len(gates),
    }
    (directory / "completion.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
