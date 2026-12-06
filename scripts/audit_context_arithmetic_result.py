"""Audit contextual arithmetic results and replay frozen original batches without changing gates."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from statistics import mean

from llm_scratch.context_arithmetic.data import GATE_FORMS, Corpus
from llm_scratch.context_arithmetic.runner import audit_parts, rank, score
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.runner import load_recipe
from llm_scratch.reasoning.formatting import encode_reasoning_prompt
from llm_scratch.utils.config import canonical_json, config_digest
from llm_scratch.utils.environment import inspect_environment, package_fingerprint
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "balanced_result_common", ROOT / "scripts/audit_balanced_arithmetic_result.py"
)
COMMON = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMMON)
read, emit, equivalent = COMMON.read, COMMON.emit, COMMON.equivalent
verify_operator_exposure = COMMON.verify_operator_exposure
offset_counts, paired_changes = COMMON.offset_counts, COMMON.paired_changes
error_analysis = COMMON.error_analysis
gate_config_is_fp32 = COMMON.gate_config_is_fp32


def gate_hashes_match_report(report, gate):
    for label, digest in (
        ("baseline", report["source_sha256"]),
        ("selected", report["selected_sha256"]),
    ):
        if (
            gate["results"][label]["checkpoint_sha256"] != digest
            or gate["reused_offset"][label]["summary"]["checkpoint_sha256"] != digest
        ):
            return False
    return True


def verify_curriculum_exposure(history, events, corpus, require_complete):
    from collections import Counter

    indexed = {}
    for e in events:
        if e.get("event") != "data_window_committed":
            continue
        if e["attempt"] in indexed:
            raise ValueError("Duplicate curriculum window")
        indexed[e["attempt"]] = e
    if set(indexed) - {h["attempt"] for h in history} or (
        require_complete and len(indexed) != len(history)
    ):
        raise ValueError("Missing or unknown curriculum windows")
    total = Counter()
    covered = 0
    for row in history:
        reported = row.get("curriculum_slots", {})
        if (
            not reported
            or set(reported) - {"whole", "stress", "atomic", "balance"}
            or any(type(v) is not int or v < 0 for v in reported.values())
        ):
            raise ValueError("Invalid curriculum history")
        if row["attempt"] in indexed:
            e = indexed[row["attempt"]]
            if e["batch_sha256"] != row["batch_sha256"] or e["step"] != row["step"]:
                raise ValueError("Curriculum window identity differs")
            indices = [i for b in e["block_indices"] for i in b]
            if any(type(i) is not int or not 0 <= i < len(corpus.slot_kinds) for i in indices):
                raise ValueError("Invalid curriculum index")
            if reported != dict(Counter(corpus.slot_kinds[i] for i in indices)):
                raise ValueError("Curriculum counts differ from consumed indices")
            covered += 1
        if not row["skipped"]:
            total.update(reported)
    return {
        "attempts": len(history),
        "windows_reconstructed": covered,
        "windows_absent_from_exported_log": len(history) - covered,
        "optimized_slot_counts": dict(total),
    }


def validate_arm(report, contract, arm):
    if (
        arm != "context"
        or report.get("arm") != arm
        or contract.get("arm") != arm
        or contract.get("kind") != "context-arithmetic-v1"
    ):
        raise ValueError("Result and contract must match the requested context arm")


def verify_prompts(predictions, references, codec):
    refs = {r["question_id"]: r for r in references}
    if len(predictions) != len(refs) or {p["question_id"] for p in predictions} != refs.keys():
        raise ValueError("Expected every raw-question input exactly once")
    for p in predictions:
        r = refs[p["question_id"]]
        if p["question"] != r["prompt"] or p["prompt_ids_sha256"] != config_digest(
            encode_reasoning_prompt(codec, r["prompt"])
        ):
            raise ValueError("Model prompt is not the native raw-question prefix")


def replay_rows(references, plan, partition, size):
    if plan is None:
        return references
    ids = plan["batches"][partition]
    if (
        not ids
        or ids != sorted(set(ids))
        or any(type(i) is not int or i < 0 or i * size >= len(references) for i in ids)
    ):
        raise ValueError("Invalid frozen replay batch indices")
    return [r for i in ids for r in references[i * size : (i + 1) * size]]


def audit(
    archive,
    model_path,
    prepared,
    output,
    regenerate,
    *,
    arm="context",
    review_date="2026-12-06",
    replay_plan=None,
):
    import torch

    datetime.strptime(review_date, "%Y-%m-%d")
    if arm != "context":
        raise ValueError("Expected context arm")
    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if (
            len(infos) != len({n.casefold() for n in z.namelist()})
            or sum(i.file_size for i in infos) > 256 * 1024**2
            or any(
                PurePosixPath(i.filename).is_absolute()
                or ".." in PurePosixPath(i.filename).parts
                or any(p.endswith((".", " ")) for p in PurePosixPath(i.filename).parts)
                or "\\" in i.filename
                or ":" in i.filename
                or (i.external_attr >> 16) & 0o170000 == 0o120000
                for i in infos
            )
            or z.testzip() is not None
        ):
            raise ValueError("Unsafe, duplicate or corrupt result archive")
        # Only inert result payloads are extracted; no downloaded code is executed.
        extracted = output / "summary"
        z.extractall(extracted)
    art = extracted / "artifacts"
    report, config = read(art / "context_report.json"), read(extracted / "config.json")
    contract, history = read(art / "training_contract.json"), read(art / "history.json")
    metadata, kit = read(extracted / "metadata.json"), read(extracted / "kit_manifest.json")
    lifecycle = read(extracted / "run.json")
    expected = read(ROOT / "experiments/context_arithmetic_validation_20261206.json")
    assert report["status"] == lifecycle["status"] == "completed"
    validate_arm(report, contract, arm)
    assert report["step"] == report["planned_steps"] == 2000
    assert report["source_sha256"] == expected["source_checkpoint_sha256"]
    assert contract["source_sha256"] == report["source_sha256"]
    fingerprint = package_fingerprint()
    assert metadata["package_source"] == fingerprint
    assert fingerprint["sha256"] == expected["implementation_package_fingerprint"]
    for path, value in contract["implementation"].items():
        assert (
            hashlib.sha256(
                (ROOT / "src/llm_scratch" / path).read_text(encoding="utf-8").encode()
            ).hexdigest()
            == value
        )
    with zipfile.ZipFile(ROOT / expected["kit"]["path"].replace("\\", "/")) as z:
        assert kit == json.loads(z.read("bundle_manifest.json"))
    original = load_recipe(ROOT / "configs/training/context_arithmetic.toml").data
    for key in (
        "model",
        "data",
        "runner",
        "reproducibility",
        "evaluation",
        "gate",
        "initialization",
    ):
        assert config[key] == original[key]
    training = dict(config["training"])
    actual_precision = training.pop("precision")
    original_training = dict(original["training"])
    original_training.pop("precision")
    assert actual_precision == "float16"
    assert training == original_training
    for key, value in contract["recipe"].items():
        assert value == config[key]
    codec = ByteBPETokenizer.load(art / "tokenizer")
    parts = {
        name: Corpus(prepared, name, codec, arm)
        for name in ("train", "selection", "gate", "offset_gate")
    }
    audit_parts(parts)
    assert read(art / "dataset_manifest.json") == parts["train"].meta
    assert report["dataset_fingerprint"] == parts["train"].meta["fingerprint"]
    assert contract["selection_ids"] == [r["question_id"] for r in parts["selection"].examples]
    assert file_sha256(model_path) == report["selected_sha256"]
    model, selected_meta = load_selected(model_path, codec, report["selected_sha256"])
    assert selected_meta["selection"] == report["best"]
    assert selected_meta["contract"] == contract
    assert model.parameter_counts()["total"] == 46148096
    assert config["execution"]["device"] == "cuda"
    assert gate_config_is_fp32(config)
    assert gate_hashes_match_report(report, read(art / "gate_report.json"))
    train = history["train"]
    assert len(train) == report["attempts"] == 2000
    seen = optimized = step = 0
    for attempt, r in enumerate(train, 1):
        step += not r["skipped"]
        seen += r["loss_tokens"]
        optimized += 0 if r["skipped"] else r["loss_tokens"]
        assert r["attempt"] == attempt and r["step"] == step
        assert r["tokens_seen"] == seen and r["tokens_optimized"] == optimized
        assert math.isfinite(r["loss"]) and r["loss_tokens"] > 0
    assert report["amp_skips"] == len(train) - step == 0
    checkpoints = list(range(0, 2001, 400))
    generated = read(art / "generated_selection.json")
    assert [r["step"] for r in generated] == checkpoints
    assert [r["step"] for r in history["validation"]] == checkpoints
    scored_count = 0
    roundoff = []
    for r in generated:
        verify_prompts(r["predictions"], parts["selection"].examples, codec)
        _, summary = score(r["predictions"], parts["selection"].examples, codec)
        equivalent(summary, r["summary"], f"selection/{r['step']}", roundoff)
        scored_count += len(r["predictions"])
    winner = max(generated, key=lambda r: rank(r["summary"]))
    assert winner["step"] == report["best"]["step"]
    assert winner["summary"] == report["best"]["summary"]
    assert report["gate_evaluated"]
    gate = read(art / "gate_report.json")
    assert gate == report["gate"]
    assert gate["scope"] == "reused_observed_development_only"
    assert set(gate["results"]["selected"]["by_template"]) == set(GATE_FORMS)
    gate_predictions = {}
    offset_predictions = {}
    for name in ("baseline", "selected"):
        stored = [
            json.loads(s)
            for s in (art / f"gate-{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        verify_prompts(stored, parts["gate"].examples, codec)
        rescored, summary = score(stored, parts["gate"].examples, codec)
        assert canonical_json(rescored) == canonical_json(stored)
        equivalent(
            summary,
            {k: v for k, v in gate["results"][name].items() if k != "checkpoint_sha256"},
            f"gate/{name}",
            roundoff,
        )
        gate_predictions[name] = stored
        scored_count += len(stored)
        offset_stored = [
            json.loads(s)
            for s in (art / f"offset-{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        verify_prompts(offset_stored, parts["offset_gate"].examples, codec)
        offset_scored, offset_stats = score(offset_stored, parts["offset_gate"].examples, codec)
        assert canonical_json(offset_scored) == canonical_json(offset_stored)
        equivalent(
            offset_stats,
            {
                k: v
                for k, v in gate["reused_offset"][name]["summary"].items()
                if k != "checkpoint_sha256"
            },
            f"offset/{name}",
            roundoff,
        )
        assert (
            offset_counts(offset_scored, parts["offset_gate"].examples)
            == gate["reused_offset"][name]["correct_by_operator_and_view"]
        )
        offset_predictions[name] = offset_stored
        scored_count += len(offset_stored)
    assert not gate["gate_selects_checkpoint"]
    passed = all(
        r["correct"] >= config["gate"]["minimum_final_accuracy"]
        and r["verified"] >= config["gate"]["minimum_verified_accuracy"]
        for r in gate["results"]["selected"]["by_regime"].values()
    )
    assert passed == gate["per_regime_screen_passed"]
    heldout_passed = all(
        v["correct"] >= config["gate"]["minimum_final_accuracy"]
        and v["verified"] >= config["gate"]["minimum_verified_accuracy"]
        for k, v in gate["results"]["selected"]["by_template"].items()
    )
    assert heldout_passed == gate["development_form_screen_passed"]
    assert (passed and heldout_passed) == gate["joint_screen_passed"]
    events = [
        json.loads(s)
        for s in (extracted / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    exposure = verify_operator_exposure(
        train, events, parts["train"], require_complete=config["execution"]["resume"] is None
    )

    emit("archive_scoring_verified", predictions=scored_count, selected_step=winner["step"])
    curriculum = verify_curriculum_exposure(
        train, events, parts["train"], config["execution"]["resume"] is None
    )
    local = {}
    plan = None if replay_plan is None else read(replay_plan)
    if plan is not None:
        assert (
            config_digest({k: v for k, v in plan.items() if k != "fingerprint"})
            == plan["fingerprint"]
        )
        assert plan["dataset_fingerprint"] == report["dataset_fingerprint"]
        assert plan["selected_model_sha256"] == report["selected_sha256"]
        assert plan["archive_sha256"] == file_sha256(archive)
        assert plan["batch_size"] == config["evaluation"]["batch_size"]

    if regenerate:
        seed_everything(42, deterministic=True, num_threads=1)
        assert torch.cuda.is_available()
        for label, path, names in (
            ("selected", model_path, ("selection", "gate", "offset_gate")),
            (
                "baseline",
                ROOT
                / "artifacts/checkpoints/operator-binding-2000-selected-1600/selected_model.pt",
                ("gate", "offset_gate"),
            ),
        ):
            expected_sha = (
                report["source_sha256"] if label == "baseline" else report["selected_sha256"]
            )
            evaluated, _ = load_selected(path, codec, expected_sha)
            evaluated.to(device="cuda", dtype=torch.float32).eval()
            for name in names:
                replay = replay_rows(
                    parts[name].examples, plan, name, config["evaluation"]["batch_size"]
                )
                predictions = generate_validation(
                    evaluated, codec, replay, config["evaluation"], emit
                )
                verify_prompts(predictions, replay, codec)
                scored, summary = score(predictions, replay, codec)
                stored = (
                    winner["predictions"]
                    if name == "selection"
                    else gate_predictions[label]
                    if name == "gate"
                    else offset_predictions[label]
                )
                old_ids = {r["question_id"]: r["generated_ids"] for r in stored}
                matches = sum(r["generated_ids"] == old_ids[r["question_id"]] for r in predictions)
                (output / f"local-{label}-{name}.jsonl").write_text(
                    "".join(canonical_json(r) + "\n" for r in scored),
                    encoding="utf-8",
                    newline="\n",
                )
                local[label + "/" + name] = {
                    "questions": len(predictions),
                    "exact_generated_ids": matches,
                    "summary": summary,
                }
                emit(
                    "local_regeneration_finished",
                    checkpoint=label,
                    partition=name,
                    exact_ids=matches,
                    total=len(predictions),
                )
            del evaluated
        local["environment"] = inspect_environment("cuda")
    numeric = [r["numeric_diagnostics"] for r in generated]
    receipt = {
        "date": review_date,
        "arm": arm,
        "status": "user_training_completed_artifact_verified",
        "archive_sha256": file_sha256(archive),
        "selected_model_sha256": file_sha256(model_path),
        "source_checkpoint_sha256": report["source_sha256"],
        "tokenizer_fingerprint": codec.fingerprint,
        "seed": config["reproducibility"]["seed"],
        "implementation_package_fingerprint": fingerprint["sha256"],
        "dataset_fingerprint": report["dataset_fingerprint"],
        "selected_step": winner["step"],
        "model_parameters": model.parameter_counts()["total"],
        "updates": step,
        "attempts": len(train),
        "amp_skips": report["amp_skips"],
        "target_tokens_optimized": optimized,
        "operator_exposure": exposure,
        "curriculum_exposure": curriculum,
        "selected_target_tokens_optimized": sum(
            r["loss_tokens"] for r in train if not r["skipped"] and r["step"] <= winner["step"]
        ),
        "precision": actual_precision,
        "cloud_environment": read(art / "environment.json"),
        "run_elapsed_seconds": (
            datetime.fromisoformat(lifecycle["finished_at"])
            - datetime.fromisoformat(lifecycle["started_at"])
        ).total_seconds(),
        "resume_source": config["execution"]["resume"],
        "validation_loss_initial": history["validation"][0]["loss"],
        "validation_loss_final": history["validation"][-1]["loss"],
        "mean_last100_train_loss": mean(r["loss"] for r in train[-100:]),
        "numeric_result_nll_initial": numeric[0]["result"]["mean_nll"],
        "numeric_result_nll_final": numeric[-1]["result"]["mean_nll"],
        "selection_initial": generated[0]["summary"],
        "selection_selected": winner["summary"],
        "gate": gate,
        "gate_error_analysis": error_analysis(gate_predictions["selected"], parts["gate"].examples),
        "paired_changes": paired_changes(
            gate_predictions["baseline"], gate_predictions["selected"]
        ),
        "selection_balanced_scores": [
            {
                "step": r["step"],
                "balanced_min_final": r["summary"]["balanced_min_final"],
                "correct": r["summary"]["correct"],
            }
            for r in generated
        ],
        "predictions_independently_rescored": scored_count,
        "float_aggregation_roundoff": roundoff,
        "earliest_best_selection_verified": True,
        "source_recipe_data_and_implementation_verified": True,
        "local_regeneration": local,
        "local_regeneration_scope": "full" if plan is None else "frozen_original_batch_subset",
        "tied_best_selection_steps": [
            g["step"] for g in generated if rank(g["summary"]) == rank(winner["summary"])
        ],
        "replay_plan_sha256": None if replay_plan is None else file_sha256(replay_plan),
        "all_archived_prompt_prefixes_verified": True,
        "full_optimizer_checkpoint_supplied": False,
        "exact_training_resume_verified_here": False,
        "new_training": False,
        "old_reserved_confidence_payloads_opened": False,
        "calibration_or_threshold_selection": False,
        "scope": "reused_observed_development_only_not_heldout_confidence",
        "control_arm_available": False,
    }
    (output / "audit.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    emit(
        "context_result_verified",
        arm=arm,
        selected_step=winner["step"],
        gate_correct=gate["results"]["selected"]["correct"],
        gate_total=gate["results"]["selected"]["questions"],
        per_regime_screen=passed,
    )
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "model", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument(
        "--prepared", type=Path, default=ROOT / "artifacts/context-arithmetic-v1/data-paired-final"
    )
    p.add_argument("--regenerate", action="store_true")
    p.add_argument("--replay-plan", type=Path)
    p.add_argument("--review-date", default="2026-12-06")
    a = p.parse_args()
    audit(
        a.archive,
        a.model,
        a.prepared,
        a.output,
        a.regenerate,
        review_date=a.review_date,
        replay_plan=a.replay_plan,
    )
