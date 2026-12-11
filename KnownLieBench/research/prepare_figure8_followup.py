"""Cache the pinned Figure 8 follow-up inputs independently of its evaluation scores."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from figure8_followup import PUBLISHED, save_json
from huggingface_hub import hf_hub_download
from knownliebench.research.scale_challenge import GENERIC_PREFIXES
from transformers import AutoTokenizer

DATA_REVISION = "127bfedcd5047750df5ccf3a12979a47bfa0bafa"
LRP_REVISION = "d7efc0de372e20589e899188c0cfe8434acc63ec"
REFERENCE = "https://raw.githubusercontent.com/safety-research/jpp_lens/"
N_DOCS = 32
N_TOKENS = 96


def prepare(root):
    out = root / "research_outputs/figure8_lens_followup"
    out.mkdir(exist_ok=True, parents=True)
    cache = root / "hf_home"
    spec = PUBLISHED
    hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"], cache_dir=cache / "hub")
    source_dir = cache / "figure8_sources" / LRP_REVISION / "workspace_lens/lrp"
    source_dir.mkdir(exist_ok=True, parents=True)
    source_hashes = {}
    for filename in ("lrp.py", "types.py"):
        url = REFERENCE + LRP_REVISION + "/src/workspace_lens/lrp/" + filename
        with urlopen(url, timeout=30) as response:
            source = response.read()
        (source_dir / filename).write_bytes(source)
        source_hashes[filename] = hashlib.sha256(source).hexdigest()
    tokenizers = {}
    for model in ("qwen3_32b", "qwen25_72b"):
        asset = json.loads((root / "research_outputs/v5_scale/assets" / f"{model}.json").read_text())
        tokenizers[asset["model_id"]] = AutoTokenizer.from_pretrained(
            asset["path"], local_files_only=True
        )
    docs = []
    url = "https://datasets-server.huggingface.co/rows?dataset=NeelNanda%2Fpile-10k&config=default&split=train"
    for offset in range(0, 160, 20):
        with urlopen(f"{url}&offset={offset}&length=20", timeout=45) as response:
            if response.headers["x-revision"] != DATA_REVISION:
                raise ValueError("Calibration dataset revision changed.")
            rows = json.load(response)["rows"]
        for row in rows:
            text = row["row"]["text"]
            if not text or any(s.casefold() in text.casefold() for s in GENERIC_PREFIXES):
                continue
            ids = {
                k: t(text, add_special_tokens=False, truncation=True, max_length=N_TOKENS)["input_ids"]
                for k, t in tokenizers.items()
            }
            if any(len(x) != N_TOKENS for x in ids.values()):
                continue
            digest = hashlib.sha256(text.encode()).hexdigest()
            if any(x["text_sha256"] == digest for x in docs):
                continue
            docs.append({"dataset_row": row["row_idx"], "text_sha256": digest, "token_ids": ids})
            if len(docs) == N_DOCS:
                break
        if len(docs) == N_DOCS:
            break
    if len(docs) != N_DOCS:
        raise ValueError("Could not get the prespecified number of distinct calibration documents.")
    save_json(
        out / "calibration.json",
        {
            "dataset": "NeelNanda/pile-10k",
            "split": "train",
            "dataset_revision": DATA_REVISION,
            "rule": "First 32 distinct documents with at least 96 tokens in each model, excluding exact evaluation passages.",
            "first_valid_position": 16,
            "end_position": "exclusive of final token",
            "lrp_repository": "safety-research/jpp_lens",
            "lrp_revision": LRP_REVISION,
            "lrp_file_sha256": source_hashes,
            "documents": docs,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    prepare(parser.parse_args().root)
