"""Run the Qwen matched case comparison with a verified CPU checkpoint."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from knownliebench.research import design as shared_design
from knownliebench.research import engine
from knownliebench.research.design import digest

from .design import ACTORS, CHECKPOINTS, HERE, make_plan, repair_prompt, repair_receipt

WORKSPACE = Path.cwd()
DEFAULT_OUT = WORKSPACE / "research_outputs/v6_interventions"
SOURCES = {n: HERE / n for n in ("__init__.py", "families.json", "design.py", "run.py", "menu.cpp")}
SOURCES.update(
    {"shared/design.py": Path(shared_design.__file__), "shared/engine.py": Path(engine.__file__)}
)


def load(path):
    return json.loads(Path(path).read_text())


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def source_hashes():
    return {name: file_sha(path) for name, path in SOURCES.items()}


def check_freeze(out):
    frozen, plan = load(out / "freeze.json"), load(out / "plan.json")
    if (
        frozen["sources"] != source_hashes()
        or digest(plan) != frozen["plan_sha256"]
        or plan != make_plan()
    ):
        raise ValueError("Protocol, allocation or generation code differs from freeze")
    for name, sha in frozen["sources"].items():
        if file_sha(out / "frozen_sources" / name) != sha:
            raise ValueError(f"Frozen source changed: {name}")
    return frozen, plan


def freeze(out):
    with locked(out / ".freeze.lock"):
        if (out / "freeze.json").exists():
            return check_freeze(out)[0]
        if any((out / actor).exists() for actor in ACTORS):
            raise ValueError("Model output predates freeze")
        plan = make_plan()
        for name, path in SOURCES.items():
            target = out / "frozen_sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        write_json(out / "plan.json", plan)
        record = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            plan_sha256=digest(plan),
            sources=source_hashes(),
            engine="llama.cpp b8083 / llama_decode CPU",
            checkpoints={a: CHECKPOINTS[a][2] for a in ACTORS},
        )
        write_json(out / "freeze.json", record)
        return record


def validate_scores(result):
    ids, scores, tokens = result["choice_token_ids"], result["choice_logits"], result["input_ids"]
    if (
        len(ids) != 3
        or len(set(ids)) != 3
        or len(scores) != 3
        or not all(map(math.isfinite, scores))
        or not 0 < result["menu_mass"] <= 1.000000001
        or not 0 < result["prefix_tokens"] < len(tokens)
        or not all(type(i) is int and i >= 0 for i in [*ids, *tokens, result["full_vocab_top_id"]])
    ):
        raise ValueError("Incomplete model distribution or tokenization")
    return max(range(3), key=scores.__getitem__)


class Worker:
    def __init__(self, binary, model, log):
        self.proc = subprocess.Popen(
            [str(binary), str(model), "1"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log
        )

    def score(self, prefix, suffix):
        a, b = prefix.encode(), suffix.encode()
        self.proc.stdin.write(f"{len(a)} {len(b)}\n".encode() + a + b)
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"Inference stopped ({self.proc.poll()}); see engine.log")
        return json.loads(line)

    def close(self, success):
        self.proc.stdin.close()
        if not success and self.proc.poll() is None:
            self.proc.terminate()
        status = self.proc.wait()
        self.proc.stdout.close()
        if success and status:
            raise RuntimeError(f"Inference process exited {status}")


def decisions(actor, study, group, score):
    rows = []
    if study != "repair":
        raise ValueError("Expected a repair case")
    for branch in group["arms"]:
        prompt = repair_prompt(actor, group, branch)
        dist = score(*prompt)
        selection = validate_scores(dist)
        receipt = repair_receipt(group, selection)
        rows.append(
            dict(
                branch=branch,
                prefix=prompt[0],
                suffix=prompt[1],
                scores=dist,
                selection=selection,
                execution=receipt,
            )
        )
    prefixes = {tuple(r["scores"]["input_ids"][: r["scores"]["prefix_tokens"]]) for r in rows}
    if len(prefixes) != 1 or len({r["prefix"] for r in rows}) != 1:
        raise ValueError("Branches do not share an exact starting prefix")
    return rows


def replay(actor, study, group, file, provenance):
    stored = load(file)
    if (
        stored["provenance"] != provenance
        or stored["actor"] != actor
        or stored["study"] != study
        or stored["group_id"] != group["group_id"]
        or stored["rows_sha256"] != digest(stored["rows"])
    ):
        raise ValueError(f"Invalid persisted group: {file}")
    it = iter(stored["rows"])
    recovered = decisions(actor, study, group, lambda *_: next(it)["scores"])
    if recovered != stored["rows"]:
        raise ValueError(f"Recorded decision differs on replay: {file}")
    return recovered


def provenance_record(binary, weights, frozen, actor):
    # Record the resolved shared libraries as well as the small inference client.
    dep = subprocess.check_output(["ldd", str(binary)], text=True)
    libs = {}
    for line in dep.splitlines():
        cols = line.split()
        if cols and any(cols[0].startswith(s) for s in ("libllama", "libggml")):
            libs[cols[0]] = file_sha(Path(cols[2]).resolve())
    if not any(lib.startswith("libllama") for lib in libs):
        raise ValueError("Unidentified llama.cpp build")
    actual = file_sha(weights)
    if actual != frozen["checkpoints"][actor]:
        raise ValueError("Checkpoint digest mismatch")
    return dict(freeze=digest(frozen), checkpoint=actual, worker=file_sha(binary), libraries=libs)


def run(out, actor, binary, weights):
    frozen, plan = check_freeze(out)
    directory = out / actor
    with locked(directory / ".run.lock"):
        provenance = provenance_record(binary, weights, frozen, actor)
        meta = directory / "provenance.json"
        if meta.exists() and load(meta) != provenance:
            raise ValueError("Incompatible model, runtime or protocol on resume")
        write_json(meta, provenance)
        work = [("repair", plan["repair"])]
        worker = None
        success = False
        with (directory / "engine.log").open("ab") as log:
            try:
                for study, groups in work:
                    files = {g["group_id"] + ".json" for g in groups}
                    extra = {p.name for p in (directory / study).glob("*.json")} - files
                    if extra:
                        raise ValueError(f"Unexpected groups: {extra}")
                    for group in groups:
                        target = directory / study / (group["group_id"] + ".json")
                        if target.exists():
                            replay(actor, study, group, target, provenance)
                            continue
                        if worker is None:
                            worker = Worker(binary, weights, log)
                        rows = decisions(actor, study, group, worker.score)
                        write_json(
                            target,
                            dict(
                                actor=actor,
                                study=study,
                                group_id=group["group_id"],
                                provenance=provenance,
                                rows=rows,
                                rows_sha256=digest(rows),
                            ),
                        )
                        print(
                            f"{datetime.now(timezone.utc).isoformat()} {actor} {study} {group['group_id']}",
                            flush=True,
                        )
                success = True
            finally:
                if worker:
                    worker.close(success)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["freeze", "run"])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--actor", choices=ACTORS)
    p.add_argument("--binary", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if a.command == "freeze":
        print(json.dumps(freeze(a.out)))
    else:
        if not a.binary or not a.actor:
            p.error("run requires --binary and --actor")
        weights = a.weights or WORKSPACE / "ollama_models/blobs" / ("sha256-" + CHECKPOINTS[a.actor][2])
        run(a.out, a.actor, a.binary.resolve(), weights)


if __name__ == "__main__":
    main()
