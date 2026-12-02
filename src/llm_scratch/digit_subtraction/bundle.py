"""One local training ZIP: pinned wheel, data, tokenizer, recipe and source weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from llm_scratch.curriculum.evaluation import load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import Corpus
from llm_scratch.digit_subtraction.runner import audit_parts
from llm_scratch.easy_recovery.runner import load_recipe
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.environment import package_fingerprint

FILES = {
    "data/manifest.json",
    "data/train-digit.jsonl",
    "data/train-control.jsonl",
    "data/selection-digit.jsonl",
    "data/selection-control.jsonl",
    "data/gate.jsonl",
    "data/offset_gate.jsonl",
    "data/digit_cells.jsonl",
    "tokenizer/vocab.json",
    "tokenizer/merges.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/tokenizer_manifest.json",
    "digit_subtraction.toml",
    "grast-0.1.0-py3-none-any.whl",
    "source_model.pt",
}


def verify(root):
    root = Path(root)
    m = json.loads((root / "bundle_manifest.json").read_text(encoding="utf-8"))
    if m.get("scope") != "digit-subtraction-colab-kaggle-v1" or set(m.get("files", {})) != FILES:
        raise ValueError("Invalid digit kit manifest")
    if m.get("implementation_sha256") != package_fingerprint()["sha256"]:
        raise ValueError("Install the kit wheel before verifying the digit kit")
    for name, expected in m["files"].items():
        if (root / name).is_symlink() or file_sha256(root / name) != expected:
            raise ValueError(f"Digit kit checksum mismatch: {name}")
    codec = ByteBPETokenizer.load(root / "tokenizer")
    parts = {
        k: Corpus(root / "data", k, codec) for k in ("train", "selection", "gate", "offset_gate")
    }
    audit_parts(parts)
    recipe = load_recipe(root / "digit_subtraction.toml").data
    if (
        m["dataset_fingerprint"] != parts["train"].meta["fingerprint"]
        or m["source_checkpoint_sha256"] != recipe["initialization"]["sha256"]
        or file_sha256(root / "source_model.pt") != m["source_checkpoint_sha256"]
    ):
        raise ValueError("Digit kit recipe/data/source mismatch")
    return root


def create(data, tokenizer, recipe, wheel, source, output, source_commit):
    if not re.fullmatch(r"[a-f0-9]{40}", source_commit):
        raise ValueError("Need the source commit used to build the wheel")
    data, tokenizer, recipe, wheel, source, output = map(
        Path, (data, tokenizer, recipe, wheel, source, output)
    )
    codec = ByteBPETokenizer.load(tokenizer)
    parts = {k: Corpus(data, k, codec) for k in ("train", "selection", "gate", "offset_gate")}
    audit_parts(parts)
    settings = load_recipe(recipe).data
    model, _ = load_selected(source, codec, settings["initialization"]["sha256"])
    del model
    paths = {
        name: data / Path(name).name
        if name.startswith("data/")
        else tokenizer / Path(name).name
        if name.startswith("tokenizer/")
        else source
        if name == "source_model.pt"
        else recipe
        if name.endswith(".toml")
        else wheel
        for name in FILES
    }
    manifest = {
        "schema_version": 1,
        "scope": "digit-subtraction-colab-kaggle-v1",
        "source_commit": source_commit,
        "contains_weights": True,
        "publication": "local_training_handoff_only",
        "dataset_fingerprint": parts["train"].meta["fingerprint"],
        "source_checkpoint_sha256": settings["initialization"]["sha256"],
        "files": {name: file_sha256(p) for name, p in sorted(paths.items())},
    }
    with zipfile.ZipFile(wheel) as z:
        files = {
            name.removeprefix("llm_scratch/"): hashlib.sha256(z.read(name)).hexdigest()
            for name in z.namelist()
            if name.startswith("llm_scratch/") and name.endswith(".py")
        }
    manifest["implementation_sha256"] = config_digest(files)
    if manifest["implementation_sha256"] != package_fingerprint()["sha256"]:
        raise ValueError("Build a wheel matching the current verified training implementation")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, p in sorted(paths.items()):
            z.write(p, name)
        z.writestr("bundle_manifest.json", json.dumps(manifest, indent=2))
    receipt = {
        "path": str(output),
        "sha256": file_sha256(output),
        "bytes": output.stat().st_size,
        "source_commit": source_commit,
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "contains_weights": True,
        "publication": manifest["publication"],
    }
    output.with_suffix(".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def extract(archive, output, expected_sha256):
    archive, output = Path(archive), Path(output)
    if file_sha256(archive) != expected_sha256:
        raise ValueError("Digit archive SHA256 mismatch")
    with zipfile.ZipFile(archive) as z:
        if (
            len(z.namelist()) != len(set(z.namelist()))
            or set(z.namelist()) != FILES | {"bundle_manifest.json"}
            or sum(i.file_size for i in z.infolist()) > 1024**3
            or any((i.external_attr >> 16) & 0o170000 == 0o120000 for i in z.infolist())
        ):
            raise ValueError("Unsafe digit archive")
        output.mkdir(parents=True, exist_ok=False)
        for name in sorted(z.namelist()):
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    return verify(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "tokenizer", "recipe", "wheel", "source", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    a = parser.parse_args()
    print(
        json.dumps(
            create(a.data, a.tokenizer, a.recipe, a.wheel, a.source, a.output, a.source_commit)
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
