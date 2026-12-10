"""Package existing local weights, tokenizer, wheel and audited evidence for WP11.3."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.demo import load_assets
from llm_scratch.reproduction import safe_name
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.environment import package_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def build(wheel, output):
    assets, _ = load_assets(ROOT / "configs/demo/selected900.json")
    checkpoint = Path(assets["checkpoint"]["path"])
    if file_sha256(checkpoint) != assets["checkpoint"]["sha256"]:
        raise ValueError("Local selected-900 checkpoint differs from the locked asset")
    codec_path = Path(assets["tokenizer"]["path"])
    ByteBPETokenizer.load(codec_path, expected_fingerprint=assets["tokenizer"]["fingerprint"])
    receipt = json.loads((ROOT / "experiments/wp10_4_validation_20261130.json").read_text())
    archive = ROOT / receipt["archive"]["path"]
    if file_sha256(archive) != receipt["archive"]["sha256"]:
        raise ValueError("The audited WP10.4 archive checksum changed")
    wheel = Path(wheel).resolve()
    if not wheel.is_file() or wheel.suffix != ".whl":
        raise ValueError("Build the current wheel first and pass --wheel")
    implementation = package_fingerprint()
    with zipfile.ZipFile(wheel) as package:
        for name, sha in implementation["files"].items():
            if hashlib.sha256(package.read("llm_scratch/" + name)).hexdigest() != sha:
                raise ValueError("Wheel does not match the current implementation; rebuild it")
    # The kit is local output, never staged into Git. It contains the raw frozen bank.
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:

        def add(name, *, data=None, file=None):
            safe_name(name)
            if name in files:
                raise ValueError("Duplicate kit payload")
            if file is not None:
                bundle.write(file, name)
                sha, size = file_sha256(file), Path(file).stat().st_size
            else:
                bundle.writestr(name, data)
                sha, size = hashlib.sha256(data).hexdigest(), len(data)
            files[name] = {"sha256": sha, "bytes": size}

        add("assets/selected_model.pt", file=checkpoint)
        for filename in (
            "vocab.json",
            "merges.json",
            "tokenizer_config.json",
            "tokenizer_manifest.json",
        ):
            add("assets/tokenizer/" + filename, file=codec_path / filename)
        asset_manifest = {
            "schema_version": 1,
            "checkpoint": {"path": "selected_model.pt", "sha256": assets["checkpoint"]["sha256"]},
            "tokenizer": {"path": "tokenizer", "fingerprint": assets["tokenizer"]["fingerprint"]},
        }
        add("assets/assets.json", data=(json.dumps(asset_manifest, indent=2) + "\n").encode())
        with zipfile.ZipFile(archive) as source:
            for name in source.namelist():
                add("review/" + safe_name(name), data=source.read(name))
            report = json.loads(source.read("report/report.json"))
        add("package/" + wheel.name, file=wheel)
        instructions = (ROOT / "docs/wp11_demo.md").read_bytes()
        add("README.md", data=instructions)
        manifest = {
            "format": "grast-demo-repro-v1",
            "files": files,
            "assets": "assets/assets.json",
            "review_config": "review/configs/wp10_review.json",
            "expected_report": "review/report/report.json",
            "expected_report_fingerprint": config_digest(report),
            "wheel": "package/" + wheel.name,
            "implementation": implementation,
        }
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2).encode())
    result = {
        "kit": str(output),
        "sha256": file_sha256(output),
        "bytes": output.stat().st_size,
        "wheel_sha256": file_sha256(wheel),
        "payload_files": len(files),
        "checkpoint_sha256": assets["checkpoint"]["sha256"],
        "tokenizer_fingerprint": assets["tokenizer"]["fingerprint"],
        "report_fingerprint": manifest["expected_report_fingerprint"],
        "contains_weights_and_raw_bank": True,
        "publication": "local_only",
    }
    output.with_suffix(".receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/grast-wp11-3-demo-repro.zip")
    args = parser.parse_args()
    build(args.wheel, args.output)
