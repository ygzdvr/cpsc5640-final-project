"""Fetch revision-pinned public assets for the larger-model experiments."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

MODELS = {
    "qwen3_8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    "qwen3_14b": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "qwen3_32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    "qwen25_72b": ("Qwen/Qwen2.5-72B-Instruct", "495f39366efef23836d0cfae4fbe635880d2be31"),
}
LENS_REPO = "neuronpedia/jacobian-lens"
LENS_REVISION = "d2527c3cdbaa60dd4b65cbca1604921f044e989a"
LENSES = {
    "qwen3_8b": {"jlens": "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt"},
    "qwen3_14b": {
        "jlens": "qwen3-14b/jlens/NeelNanda-pile-10k/Qwen3-14B_jacobian_lens.pt",
        "rlens": "qwen3-14b/rlens/NeelNanda-pile-10k/Qwen3-14B_rlens.pt",
    },
    "qwen3_32b": {"jlens": "qwen3-32b/jlens/Salesforce-wikitext/Qwen3-32B_jacobian_lens.pt"},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(key, cache, output):
    mid, revision = MODELS[key]
    print(json.dumps({"downloading": key, "model": mid, "revision": revision}), flush=True)
    info = HfApi().model_info(mid, revision=revision, files_metadata=True)
    assert info.sha == revision
    path = Path(
        snapshot_download(
            mid,
            revision=revision,
            cache_dir=cache,
            max_workers=4,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "*.txt",
                "*.model",
                "*.jinja",
                "LICENSE",
                "README.md",
            ],
        )
    )
    checks = {}
    for item in info.siblings:
        local = path / item.rfilename
        if not local.is_file():
            continue
        value = sha(local)
        if item.lfs and value != item.lfs.sha256:
            raise ValueError("Checkpoint LFS checksum mismatch: " + item.rfilename)
        checks[item.rfilename] = {"bytes": local.stat().st_size, "sha256": value}
    lenses = {}
    for arm, remote in LENSES.get(key, {}).items():
        lp = Path(hf_hub_download(LENS_REPO, remote, revision=LENS_REVISION, cache_dir=cache))
        cp = Path(
            hf_hub_download(
                LENS_REPO,
                str(Path(remote).parent / "config.yaml"),
                revision=LENS_REVISION,
                cache_dir=cache,
            )
        )
        lenses[arm] = {
            "path": str(lp.absolute()),
            "sha256": sha(lp),
            "config_path": str(cp.absolute()),
            "config_sha256": sha(cp),
            "remote_path": remote,
        }
    manifest = {
        "model_key": key,
        "model_id": mid,
        "revision": revision,
        "path": str(path.absolute()),
        "checkpoint_files": checks,
        "lens_repo": LENS_REPO,
        "lens_revision": LENS_REVISION,
        "lenses": lenses,
        "complete": True,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
    }
    destination = output / (key + ".json")
    temp = destination.with_suffix(".partial.json")
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(destination)
    print(
        json.dumps({"download_verified": key, "files": len(checks), "lenses": list(lenses)}), flush=True
    )
    return key


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda k: fetch(k, args.cache, args.output), args.models))
