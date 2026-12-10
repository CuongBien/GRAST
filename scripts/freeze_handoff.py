"""Freeze a committed local handoff, including its explicitly local runtime kit."""

import argparse
import json
import subprocess
import zipfile
from pathlib import Path

from check_handoff import ROOT, audit, sha


def freeze(source_commit, output):
    checks = audit()
    revision = subprocess.run(
        ["git", "rev-parse", "--verify", source_commit + "^{commit}"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if revision != head:
        raise ValueError("Freeze the current checked-out commit so materials match the source")
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise ValueError("Commit the reviewable handoff before freezing its source archive")
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("The handoff is local output inside the project workspace")
    output.parent.mkdir(parents=True, exist_ok=True)
    source_zip = ROOT / "artifacts/wp11-4" / f"source-{revision[:12]}.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "--output", str(source_zip), revision],
        cwd=ROOT,
        check=True,
    )
    inputs = {
        "README.md": ROOT / "docs/wp11_handoff.md",
        "documents/grast_proposal.pdf": ROOT / "output/pdf/grast_proposal.pdf",
        "documents/grast_paper.pdf": ROOT / "output/pdf/grast_paper.pdf",
        "presentation/grast_defense.pptx": ROOT / "output/presentations/grast_defense.pptx",
        "presentation/speaker_notes.md": ROOT / "reports/defense/speaker_notes.md",
        "presentation/defense_qa.md": ROOT / "reports/defense/defense_qa.md",
        "review/final_rubric.json": ROOT / "reports/defense/final_rubric.json",
        "review/final_rubric.md": ROOT / "reports/defense/final_rubric.md",
        "review/wp11_4_validation.json": ROOT / "experiments/wp11_4_validation_20261201.json",
        "source/grast-source.zip": source_zip,
        "source/grast-paper-source.zip": ROOT / "dist/grast-paper-source-20261201.zip",
        "runtime/grast-wp11-3-demo-repro.zip": ROOT / "dist/grast-wp11-3-demo-repro.zip",
        "runtime/grast-wp11-3-demo-repro.receipt.json": ROOT
        / "dist/grast-wp11-3-demo-repro.receipt.json",
    }
    manifest = {
        "format": "grast-local-handoff-v1",
        "date": "2026-12-01",
        "source_commit": revision,
        "local_tag": "wp11-local-freeze-20261201",
        "contains_weights_and_raw_bank": True,
        "publication": "local_only",
        "submitted": False,
        "checks": checks,
        "files": {
            name: {"sha256": sha(file), "bytes": file.stat().st_size}
            for name, file in inputs.items()
        },
    }
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED) as bundle:
        for name, file in inputs.items():
            bundle.write(file, name)
        bundle.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    receipt = {
        "archive": output.relative_to(ROOT).as_posix(),
        "sha256": sha(output),
        "bytes": output.stat().st_size,
        "source_commit": revision,
        "local_tag": manifest["local_tag"],
        "payload_files": len(inputs),
        "contains_weights_and_raw_bank": True,
        "publication": "local_only",
        "submitted": False,
    }
    output.with_suffix(".receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/grast-wp11-local-handoff-20261201.zip"
    )
    args = parser.parse_args()
    freeze(args.source_commit, args.output)
