"""Freeze a metadata-selected development panel and package a private GPU inference kit."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.research.bank_schema import validate_questions
from llm_scratch.utils.config import config_digest
from llm_scratch.utils.environment import package_fingerprint
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "temperature_worker", ROOT / "scripts/run_context_temperature_pilot.py"
)
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)
DEFAULT = ROOT / "configs/experiments/context_temperature_pilot.json"


def choose_core(references, seed):
    base = [r for r in references if r["operator"] == "+" and r["template"] == "r1"]
    bands = sorted({r["regime"].removesuffix("-add") for r in base})
    forms = sorted({r["template"] for r in references}, key=lambda f: config_digest([seed, f]))
    if len(bands) != 6 or len(forms) != 12 or len(base) != 24 or len(references) != 576:
        raise ValueError("Expected the frozen six-band, 24-pair, twelve-form gate")
    pairs = [[], []]
    for band in bands:
        for ascending in (False, True):
            pool = sorted(
                [
                    r
                    for r in base
                    if r["regime"] == band + "-add"
                    and (r["operands"][0] < r["operands"][1]) == ascending
                    and r["operands"][0] != r["operands"][1]
                ],
                key=lambda r: config_digest([seed, band, r["operands"]]),
            )
            if len(pool) != 2:
                raise ValueError("Expected exactly two pairs per band/direction")
            for i, r in enumerate(pool):
                pairs[i].append(r)
    index = {(tuple(r["operands"]), r["operator"], r["template"]): r for r in references}
    if len(index) != len(references):
        raise ValueError("Duplicate question metadata")
    return [
        index[tuple(r["operands"]), op, forms[(i + shift) % 12]]
        for i, r in enumerate(pairs[0] + pairs[1])
        for op, shift in (("+", 0), ("-", 6))
    ]


def features(ref):
    a, b = ref["operands"]
    if ref["operator"] == "+":
        state = count = 0
        for p in (1, 10, 100):
            state = int((a // p % 10) + (b // p % 10) + state >= 10)
            count += state
    else:
        high, low = max(a, b), min(a, b)
        state = count = 0
        for p in (1, 10, 100):
            state = int((high // p % 10) - (low // p % 10) - state < 0)
            count += state
    gap = abs(a - b)
    return {
        "direction": "ascending" if a < b else "descending" if a > b else "equal",
        "carry_or_borrow_count": count,
        "gap_bin": "0-9" if gap < 10 else "10-99" if gap < 100 else "100+",
    }


def public_question(ref):
    return {
        "question_id": "context-pilot-" + config_digest(ref["question_id"])[:32],
        "question": ref["prompt"],
        "source": "context-development-pilot",
        "split": "validation",
        "difficulty": ref["regime"],
        "operation_count": 1,
        "reasoning_steps": 1,
        "prompt_length": ref["prompt_length"],
        "prompt_word_count": len(ref["prompt"].split()),
    }


def verify_wheel(path, expected):
    with zipfile.ZipFile(path) as z:
        files = {
            n.removeprefix("llm_scratch/"): hashlib.sha256(z.read(n)).hexdigest()
            for n in z.namelist()
            if n.startswith("llm_scratch/") and n.endswith(".py")
        }
    if config_digest(files) != expected:
        raise ValueError("Wheel library fingerprint differs; build the current wheel first")


def build(config, output, wheel):
    cfg, output = worker.read(config), Path(output).resolve()
    if cfg["budget"] != {
        "full_candidates": 4992,
        "full_greedy": 52,
        "full_repeat_probes": 96,
        "full_completions": 5140,
        "full_max_generated_tokens": 1973760,
        "smoke_completions": 50,
    }:
        raise ValueError("Frozen experiment budget differs")
    if package_fingerprint()["sha256"] != cfg["package_fingerprint"]:
        raise ValueError("Source library differs")
    verify_wheel(wheel, cfg["package_fingerprint"])
    assets_path = ROOT / cfg["assets"]
    assets = worker.read(assets_path)
    checkpoint = (assets_path.parent / assets["checkpoint"]["path"]).resolve()
    codec_path = (assets_path.parent / assets["tokenizer"]["path"]).resolve()
    codec = ByteBPETokenizer.load(codec_path)
    if (
        file_sha256(checkpoint) != worker.CHECKPOINT_SHA
        or codec.fingerprint != assets["tokenizer"]["fingerprint"]
    ):
        raise ValueError("Selected400 checkpoint/tokenizer differs")
    prepared, previous_path = ROOT / cfg["prepared"], ROOT / cfg["previous_freeze"]
    data_meta, previous = worker.read(prepared / "manifest.json"), worker.read(previous_path)
    if data_meta["fingerprint"] != cfg["dataset_fingerprint"]:
        raise ValueError("Source dataset differs")
    for name in ("gate.jsonl", "offset_gate.jsonl"):
        if file_sha256(prepared / name) != data_meta["splits"][name]["sha256"]:
            raise ValueError("Source question data checksum differs")
    core = choose_core(worker.rows(prepared / "gate.jsonl"), cfg["selection_seed"])
    old_core = {
        r["original_question_id"] for r in previous["selection"] if r["panel"] == "metadata_core"
    }
    if {r["question_id"] for r in core[:24]} != old_core:
        raise ValueError("Previously locked 24 core prompts were not retained exactly")
    offset = {r["question_id"]: r for r in worker.rows(prepared / "offset_gate.jsonl")}
    diagnostics = [
        offset[r["original_question_id"]]
        for r in previous["selection"]
        if r["panel"] == "targeted_offset_regressions"
    ]
    if len(diagnostics) != 4:
        raise ValueError("Regression suite differs")
    qs, refs = [], []
    for panel, values in zip(worker.PANELS, (core, diagnostics), strict=True):
        for i, ref in enumerate(values):
            q = public_question(ref)
            qs.append(q)
            keep = {
                k: v
                for k, v in ref.items()
                if k
                not in {
                    "input_ids",
                    "attention_mask",
                    "labels",
                    "supervision",
                    "curriculum_features",
                }
            }
            refs.append(
                keep
                | {
                    "original_question_id": ref["question_id"],
                    "question_id": q["question_id"],
                    "panel": panel,
                    "cohort": (
                        "regression"
                        if panel != "metadata_core"
                        else "retained_core"
                        if i < 24
                        else "added_core"
                    ),
                    "strata": features(ref),
                }
            )
    validate_questions(qs)
    groups = {r["group"] for r in refs}
    exclusions = {
        k: len(groups & set(data_meta[k]))
        for k in ("train_allowed_groups", "evaluation_forbidden_groups", "legacy_confidence_groups")
    }
    if len(qs) != 52 or any(exclusions.values()):
        raise ValueError("Question count or protected/training group exclusions differ")
    # Smoke exercises both operations in the largest operand band, chosen only by metadata.
    smoke_ids = [
        next(
            r["question_id"]
            for r in refs
            if r["panel"] == "metadata_core" and r["regime"] == f"three-three-{suffix}"
        )
        for suffix in ("add", "sub")
    ]
    output.mkdir(parents=True, exist_ok=False)
    kit = output / "kit"
    kit.mkdir()
    shutil.copyfile(ROOT / "scripts/run_context_temperature_pilot.py", kit / "worker.py")
    shutil.copyfile(checkpoint, kit / "source_model.pt")
    shutil.copyfile(wheel, kit / "grast-0.1.0-py3-none-any.whl")
    codec.save(kit / "tokenizer")
    write_json(kit / "protocol.json", cfg)
    worker.write_rows(kit / "questions.jsonl", qs)
    worker.write_rows(kit / "references.jsonl", refs)
    frozen = {
        "scope": "reused_observed_development_not_heldout_no_calibration",
        "protocol_sha256": file_sha256(kit / "protocol.json"),
        "questions_sha256": file_sha256(kit / "questions.jsonl"),
        "references_sha256": file_sha256(kit / "references.jsonl"),
        "worker_sha256": file_sha256(kit / "worker.py"),
        "tokenizer_fingerprint": codec.fingerprint,
        "dataset_fingerprint": cfg["dataset_fingerprint"],
        "source_inputs": {
            p.relative_to(ROOT).as_posix(): file_sha256(p)
            for p in (
                prepared / "manifest.json",
                prepared / "gate.jsonl",
                prepared / "offset_gate.jsonl",
                previous_path,
            )
        },
        "question_ids": [q["question_id"] for q in qs],
        "smoke_question_ids": smoke_ids,
        "unique_numeric_groups": len(groups),
        "forbidden_group_overlaps": exclusions,
        "selection": [
            {
                k: r[k]
                for k in (
                    "question_id",
                    "original_question_id",
                    "panel",
                    "cohort",
                    "operands",
                    "operator",
                    "regime",
                    "template",
                    "strata",
                )
            }
            for r in refs
        ],
        "core_stratum_counts": {
            k: dict(Counter(str(r[k]) for r in refs if r["panel"] == "metadata_core"))
            for k in ("regime", "operator", "template", "cohort")
        },
    }
    write_json(kit / "frozen.json", frozen)
    manifest = {
        "schema_version": 1,
        "scope": "development_temperature_inference_only",
        "files": {name: file_sha256(kit / name) for name in sorted(worker.KIT_FILES)},
    }
    manifest["fingerprint"] = config_digest(manifest)
    write_json(kit / "bundle_manifest.json", manifest)
    worker.verify_kit(kit)
    archive = output / "grast-context-temperature-pilot-v1.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(kit.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(kit).as_posix())
    receipt = {
        "kit_fingerprint": manifest["fingerprint"],
        "kit_sha256": file_sha256(archive),
        "manifest_sha256": file_sha256(kit / "bundle_manifest.json"),
        "kit_filename": archive.name,
        "kit_bytes": archive.stat().st_size,
        "source_model_sha256": worker.CHECKPOINT_SHA,
        "budget": cfg["budget"],
        "actual_full_run": False,
    }
    write_json(output / "build_receipt.json", receipt)
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT)
    p.add_argument("--output", type=Path, default=ROOT / "dist/context-temperature-pilot-v1")
    p.add_argument("--wheel", type=Path, default=ROOT / "dist/grast-0.1.0-py3-none-any.whl")
    a = p.parse_args()
    print(json.dumps(build(a.config, a.output, a.wheel), sort_keys=True), flush=True)
