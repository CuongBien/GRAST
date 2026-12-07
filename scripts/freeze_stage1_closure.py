"""Freeze the final private handoff from a clean, tagged commit; no model inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.utils.environment import package_fingerprint
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
TAG = "grast-stage1-final-20261207"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def git(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def freeze(output):
    output = Path(output).resolve()
    if not output.is_relative_to((ROOT / "dist").resolve()) or output.exists():
        raise ValueError("Use a new local archive path inside dist/")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit the reviewed closure before freezing")
    commit = git("rev-parse", "HEAD")
    if git("rev-parse", TAG + "^{}") != commit:
        raise ValueError("Final local source tag must identify current HEAD")
    closure = read(ROOT / "experiments/grast_stage1_closure_20261207.json")
    if not closure["visual_review"]["passed"] or not closure["experiment_collection_closed"]:
        raise ValueError("Closure review has not passed")
    if package_fingerprint()["sha256"] != closure["library_fingerprint"]:
        raise ValueError("Library changed after final verification")
    if git("rev-parse", "main") != closure["main_unchanged"]:
        raise ValueError("Historical main differs")
    if git("rev-parse", "wp11-local-freeze-20261201^{}") != closure["wp11_tag_unchanged"]:
        raise ValueError("Historical WP11 tag differs")
    for relative, expected in closure["artifact_sha256"].items():
        if file_sha256(ROOT / relative) != expected:
            raise ValueError("Reviewed material changed: " + relative)
    stage = ROOT / "artifacts/stage1-closure-20261207"
    source = stage / f"source-{commit[:12]}.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "--output", str(source), commit], cwd=ROOT, check=True
    )
    kit = ROOT / "dist/context-temperature-pilot-v1/kit"
    km = read(kit / "bundle_manifest.json")
    if km["fingerprint"] != closure["temperature_kit_fingerprint"]:
        raise ValueError("Current runtime kit differs")
    files = {}
    for name, sha in km["files"].items():
        if file_sha256(kit / name) != sha:
            raise ValueError("Runtime kit checksum mismatch: " + name)
        files["runtime/kit/" + name] = kit / name
    files["runtime/kit/bundle_manifest.json"] = kit / "bundle_manifest.json"
    assets = stage / "demo_assets.json"
    write_json(
        assets,
        {
            "schema_version": 1,
            "checkpoint": {"path": "kit/source_model.pt", "sha256": km["files"]["source_model.pt"]},
            "tokenizer": {"path": "kit/tokenizer", "fingerprint": closure["tokenizer_fingerprint"]},
        },
    )
    files["runtime/demo_assets.json"] = assets
    raw = ROOT / "artifacts/context-temperature-pilot-v1/cloud-result-audit-20261207"
    prompt = read(kit / "frozen.json")["question_ids"][0]
    candidate = next(
        json.loads(line)
        for line in (raw / "received/greedy.jsonl").read_text().splitlines()
        if json.loads(line)["question_id"] == prompt
    )
    demo = stage / "recorded_demo.json"
    write_json(
        demo,
        {
            "scope": "recorded_cloud_greedy_first_frozen_question_not_live_timing",
            "checkpoint_sha256": km["files"]["source_model.pt"],
            "seed": 42,
            "question": candidate["question"],
            "generated_text": candidate["generated_text"],
            "generated_ids": candidate["generated_ids"],
            "finish_reason": candidate["finish_reason"],
        },
    )
    files["evidence/recorded_demo.json"] = demo
    fixed = {
        "documents/grast_paper_final.pdf": "output/pdf/grast_paper_final.pdf",
        "documents/grast_final_addendum.pdf": "output/pdf/grast_final_addendum.pdf",
        "documents/grast_proposal.pdf": "output/pdf/grast_proposal.pdf",
        "presentation/historical_defense.pptx": "output/presentations/grast_defense.pptx",
        "presentation/current_closure_notes.md": "reports/defense/closure_notes.md",
        "presentation/historical_qa.md": "reports/defense/defense_qa.md",
        "review/closure.md": "docs/grast_stage1_closure.md",
        "review/closure.json": "experiments/grast_stage1_closure_20261207.json",
        "evidence/completed.json": "experiments/context_temperature_completed_20261207.json",
        "evidence/analysis.json": "experiments/context_temperature_analysis_20261207.json",
        "evidence/audit.json": "experiments/context_temperature_result_audit_20261207.json",
        "evidence/final_temperature_results.zip": str(
            (raw / "incoming/grast-context-temperature-full-results.zip").relative_to(ROOT)
        ),
        "evidence/final_accuracy_cost.png": (
            "artifacts/stage1-closure-20261207/final_accuracy_cost.png"
        ),
        "evidence/final_accuracy_cost.pdf": (
            "artifacts/stage1-closure-20261207/final_accuracy_cost.pdf"
        ),
    }
    files.update({name: ROOT / relative for name, relative in fixed.items()})
    files["source/repository.zip"] = source
    question = candidate["question"]
    if any(c in question for c in ('"', "$", "`")):
        raise ValueError("Unexpected shell characters in fixed technical demo question")
    guide = stage / "FINAL_README.md"
    demo_command = (
        "python -m llm_scratch.cli demo --assets runtime/demo_assets.json "
        f'--prompt "{question}" --seed 42 --max-new-tokens 384 --device cuda'
    )
    audit_command = (
        "python source/repository/scripts/audit_context_temperature_result.py "
        "--archive evidence/final_temperature_results.zip --kit runtime/kit "
        "--output reproduced-final-audit"
    )
    guide.write_text(
        f"""# GRAST stage 1 - final private handoff

Research collection is CLOSED. Source commit: {commit}. Local source tag: {TAG}.
This is a local materials package, not a submission receipt or instructor grade.
It contains private checkpoint weights and raw sample banks; no publication is performed.

Start with documents/grast_paper_final.pdf (eight pages) and review/closure.md.
The original seven-page IEEE study is preserved, followed by a dated final appendix.
presentation/historical_defense.pptx covers the original experiment; use the current
closure notes and final appendix for the follow-up. The updated talk plan totals 600 s.
Human rehearsal, portal/template confirmation, submission and defense remain human actions.

## Current result

Greedy: 45/48 core prompts. K=4 at T=0.8/1.2: 46/48 in both seeds.
K=16: 45/48 at all temperatures/seeds. The four selected regressions are separate.
The data are reused observed development. Calibrated/held-out efficacy is unestablished.
No further training, sweep or confidence-threshold search is required for this close.

## Matching environment and live demo

Use the verified Python/PyTorch/NumPy environment (local Python 3.11, PyTorch 2.9.1+cu128;
cloud collection used Python 3.13 and PyTorch 2.11.0+cu130). Install compatible PyTorch
for the desired CPU/CUDA platform and NumPy first if this is a fresh environment.
Then install the local code wheel, without replacing those dependencies:

    python -m pip install --no-deps runtime/kit/grast-0.1.0-py3-none-any.whl

From this handoff directory, run the fixed technical prompt:

    {demo_command}

Use --device cpu when using an appropriate CPU environment. This command accepts no
gold answer. evidence/recorded_demo.json is the first preselected cloud greedy question,
not a new live timing or a prompt searched for presentation success. Declare it recorded
if used instead of a live demonstration.

## Reproduce the final tables without generating tokens

Extract source/repository.zip into source/repository/. Then, from this handoff root:

    {audit_command}

Use a fresh output directory. This verifies all three banks, repeat proofs, replay and
separate references and regenerates the report/tables with zero model forward calls.
The runtime kit is exact: do not add files inside runtime/kit/. demo_assets.json lives
outside it deliberately. The bank API exposes gold-free ordered prefixes; scoring
references remain outside each bank. Offline token costs are not online latency savings.

To rebuild documents, install source/repository/reports/paper/requirements-docs.txt and
follow review/closure.md. Rebuilding documents does not reopen experiment collection.

manifest.json lists SHA-256 and size for every payload. The adjacent handoff receipt
records the full ZIP checksum. All output stays local.
""",
        encoding="utf-8",
        newline="\n",
    )
    files["README.md"] = guide
    manifest = {
        "source_commit": commit,
        "source_tag": TAG,
        "status": "research_closed_human_delivery_pending",
        "contains_private_weights": True,
        "files": {
            name: {"sha256": file_sha256(path), "bytes": path.stat().st_size}
            for name, path in sorted(files.items())
        },
    }
    manifest_path = stage / "manifest.json"
    write_json(manifest_path, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 7, 0, 0, 0))
            info.compress_type = (
                zipfile.ZIP_STORED if path.suffix in (".zip", ".whl") else zipfile.ZIP_DEFLATED
            )
            with (
                path.open("rb") as source_stream,
                z.open(info, "w", force_zip64=True) as destination,
            ):
                while chunk := source_stream.read(8 * 1024**2):
                    destination.write(chunk)
        z.write(manifest_path, "manifest.json")
    with zipfile.ZipFile(output) as z:
        if (
            set(z.namelist()) != set(files) | {"manifest.json"}
            or len(z.namelist()) != len(files) + 1
        ):
            raise ValueError("Handoff file inventory mismatch")
        for name, expected in manifest["files"].items():
            digest = hashlib.sha256()
            with z.open(name) as stream:
                while chunk := stream.read(8 * 1024**2):
                    digest.update(chunk)
            if digest.hexdigest() != expected["sha256"]:
                raise ValueError("Handoff payload hash mismatch: " + name)
    receipt = {
        "status": "local_final_handoff_verified_not_submitted",
        "source_commit": commit,
        "source_tag": TAG,
        "archive": output.relative_to(ROOT).as_posix(),
        "archive_sha256": file_sha256(output),
        "archive_bytes": output.stat().st_size,
        "payload_files": len(files),
        "all_payload_hashes_rechecked": True,
        "contains_private_weights": True,
        "model_forward_calls": 0,
        "external_publication_performed": False,
    }
    write_json(output.with_suffix(".receipt.json"), receipt)
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "dist/grast-stage1-final-20261207.zip")
    a = p.parse_args()
    freeze(a.output)
