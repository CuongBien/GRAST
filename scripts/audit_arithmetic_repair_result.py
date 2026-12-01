"""Audit downloaded repair summaries and independently reload/regenerate selected weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath
from statistics import mean

from llm_scratch.arithmetic_repair.data import Corpus
from llm_scratch.arithmetic_repair.runner import audit_parts, rank, score
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.easy_recovery.runner import load_recipe
from llm_scratch.utils.config import canonical_json
from llm_scratch.utils.environment import inspect_environment, package_fingerprint
from llm_scratch.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
EQUATION = re.compile(r"R1\s*=\s*(-?\d+)\s*([+-])\s*(-?\d+)\s*=\s*(-?\d+)")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def equivalent(actual, expected, path="", roundoff=None):
    """Keep discrete scores exact; tolerate only tiny floating aggregation differences."""
    if isinstance(actual, dict):
        assert isinstance(expected, dict) and actual.keys() == expected.keys(), path
        for key in actual:
            equivalent(actual[key], expected[key], f"{path}/{key}", roundoff)
    elif isinstance(actual, list):
        assert isinstance(expected, list) and len(actual) == len(expected), path
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            equivalent(a, b, f"{path}/{i}", roundoff)
    elif isinstance(actual, float):
        assert isinstance(expected, float) and math.isclose(
            actual, expected, rel_tol=1e-12, abs_tol=1e-12
        ), path
        if actual != expected and roundoff is not None:
            roundoff.append({"path": path, "local": actual, "archived": expected})
    else:
        assert type(actual) is type(expected) and actual == expected, path


def decimal_feature(a, b, op):
    """Reference difficulty feature; does not identify the model's internal algorithm."""
    if op == "+":
        carry = 0
        while a or b:
            carry = int(a % 10 + b % 10 + carry >= 10)
            if carry:
                return "carry"
            a, b = a // 10, b // 10
        return "no_carry"
    high, low = max(a, b), min(a, b)
    while high or low:
        if high % 10 < low % 10:
            return "magnitude_borrow"
        high, low = high // 10, low // 10
    return "no_magnitude_borrow"


def error_analysis(predictions, references):
    refs = {r["question_id"]: r for r in references}
    rows = []
    for p in predictions:
        ref = refs[p["question_id"]]
        a, b = ref["operands"]
        match = EQUATION.search(p["generated_text"])
        values = None if match is None else match.groups()
        preserved = bool(
            values and (int(values[0]), values[1], int(values[2])) == (a, ref["operator"], b)
        )
        local_correct = bool(
            values
            and (
                int(values[0]) + int(values[2])
                if values[1] == "+"
                else int(values[0]) - int(values[2])
            )
            == int(values[3])
        )
        failure = (
            "unparsed_trace"
            if not values
            else "operand_or_operator_changed"
            if not preserved
            else "arithmetic_error"
            if not local_correct
            else "final_error_after_correct_equation"
            if not p["correct"]
            else "correct"
        )
        rows.append(
            {
                "question_id": ref["question_id"],
                "group": ref["group"],
                "regime": ref["regime"],
                "template": ref["template"],
                "operator": ref["operator"],
                "sign": "negative" if int(ref["final_answer"]) < 0 else "nonnegative",
                "decimal_feature": decimal_feature(a, b, ref["operator"]),
                "operands_preserved": preserved,
                "failure": failure,
                "correct": p["correct"],
                "verified": p["verified"],
            }
        )
    groups = defaultdict(list)
    for r in rows:
        for key in ("operator", "sign", "decimal_feature"):
            groups[(key, r[key])].append(r)
    return {
        "first_failure": dict(Counter(r["failure"] for r in rows)),
        "operands_preserved": sum(r["operands_preserved"] for r in rows),
        "features": [
            {
                "factor": key,
                "value": value,
                "questions": len(rs),
                "correct": sum(r["correct"] for r in rs),
                "unique_fact_groups": len({r["group"] for r in rs}),
            }
            for (key, value), rs in sorted(groups.items())
        ],
        "limit": "Repeated templates share facts; difficulty association is not causal evidence.",
    }


def audit(archive, model_path, prepared, output, regenerate):
    import torch

    output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        if (
            len(infos) != len(set(z.namelist()))
            or sum(i.file_size for i in infos) > 256 * 1024**2
            or any(
                PurePosixPath(i.filename).is_absolute()
                or ".." in PurePosixPath(i.filename).parts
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
    report, config = read(art / "repair_report.json"), read(extracted / "config.json")
    contract, history = read(art / "training_contract.json"), read(art / "history.json")
    metadata, kit = read(extracted / "metadata.json"), read(extracted / "kit_manifest.json")
    lifecycle = read(extracted / "run.json")
    expected = read(ROOT / "experiments/arithmetic_repair_validation_20261201.json")
    assert report["status"] == lifecycle["status"] == "completed"
    assert report["arm"] == "repair" and report["step"] == report["planned_steps"] == 2000
    assert report["source_sha256"] == expected["source_checkpoint_sha256"]
    assert contract["kind"] == "arithmetic-repair-v1" and contract["arm"] == "repair"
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
    original = load_recipe(ROOT / "configs/training/arithmetic_repair.toml").data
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
    assert training == original_training
    for key, value in contract["recipe"].items():
        assert value == config[key]
    codec = ByteBPETokenizer.load(art / "tokenizer")
    parts = {name: Corpus(prepared, name, codec) for name in ("train", "selection", "gate")}
    audit_parts(parts)
    assert read(art / "dataset_manifest.json") == parts["train"].meta
    assert report["dataset_fingerprint"] == parts["train"].meta["fingerprint"]
    assert contract["selection_ids"] == [r["question_id"] for r in parts["selection"].examples]
    assert file_sha256(model_path) == report["selected_sha256"]
    model, selected_meta = load_selected(model_path, codec, report["selected_sha256"])
    assert selected_meta["selection"] == report["best"]
    assert selected_meta["contract"] == contract
    assert model.parameter_counts()["total"] == 46148096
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
    checkpoints = list(range(0, 2001, 200))
    generated = read(art / "generated_selection.json")
    assert [r["step"] for r in generated] == checkpoints
    assert [r["step"] for r in history["validation"]] == checkpoints
    scored_count = 0
    roundoff = []
    for r in generated:
        _, summary = score(r["predictions"], parts["selection"].examples, codec)
        equivalent(summary, r["summary"], f"selection/{r['step']}", roundoff)
        scored_count += len(r["predictions"])
    winner = max(generated, key=lambda r: rank(r["summary"]))
    assert winner["step"] == report["best"]["step"]
    assert winner["summary"] == report["best"]["summary"]
    assert report["gate_evaluated"]
    gate = read(art / "gate_report.json")
    assert gate == report["gate"]
    gate_predictions = {}
    for name in ("baseline", "selected"):
        stored = [
            json.loads(s)
            for s in (art / f"gate-{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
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
    passed = all(
        r["correct"] >= config["gate"]["minimum_final_accuracy"]
        and r["verified"] >= config["gate"]["minimum_verified_accuracy"]
        for r in gate["results"]["selected"]["by_regime"].values()
    )
    assert passed == gate["per_regime_screen_passed"]
    emit("archive_scoring_verified", predictions=scored_count, selected_step=winner["step"])
    local = {}
    if regenerate:
        seed_everything(42, deterministic=True, num_threads=1)
        model.to(device="cuda", dtype=torch.float32).eval()
        assert torch.cuda.is_available()
        for name in ("selection", "gate"):
            predictions = generate_validation(
                model, codec, parts[name].examples, config["evaluation"], emit
            )
            scored, summary = score(predictions, parts[name].examples, codec)
            stored = winner["predictions"] if name == "selection" else gate_predictions["selected"]
            old_ids = {r["question_id"]: r["generated_ids"] for r in stored}
            matches = sum(r["generated_ids"] == old_ids[r["question_id"]] for r in predictions)
            (output / f"local-{name}.jsonl").write_text(
                "".join(canonical_json(r) + "\n" for r in scored), encoding="utf-8", newline="\n"
            )
            local[name] = {
                "questions": len(predictions),
                "exact_generated_ids": matches,
                "summary": summary,
            }
            emit(
                "local_regeneration_finished",
                partition=name,
                exact_ids=matches,
                total=len(predictions),
            )
        local["environment"] = inspect_environment("cuda")
        from llm_scratch.arithmetic_repair.runner import numeric_diagnostics

        local["numeric_diagnostics"] = numeric_diagnostics(model, parts["selection"], 8)
    numeric = [r["numeric_diagnostics"] for r in generated]
    receipt = {
        "date": "2026-12-01",
        "status": "user_training_completed_artifact_verified",
        "archive_sha256": file_sha256(archive),
        "selected_model_sha256": file_sha256(model_path),
        "implementation_package_fingerprint": fingerprint["sha256"],
        "dataset_fingerprint": report["dataset_fingerprint"],
        "selected_step": winner["step"],
        "model_parameters": model.parameter_counts()["total"],
        "updates": step,
        "attempts": len(train),
        "amp_skips": report["amp_skips"],
        "target_tokens_optimized": optimized,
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
        "predictions_independently_rescored": scored_count,
        "float_aggregation_roundoff": roundoff,
        "earliest_best_selection_verified": True,
        "source_recipe_data_and_implementation_verified": True,
        "local_regeneration": local,
        "full_optimizer_checkpoint_supplied": False,
        "exact_training_resume_verified_here": False,
        "new_training": False,
        "old_reserved_confidence_payloads_opened": False,
        "calibration_or_threshold_selection": False,
        "scope": "development_only_not_heldout_confidence_efficacy",
        "control_arm_available": False,
    }
    (output / "audit.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    emit(
        "repair_result_verified",
        selected_step=winner["step"],
        gate_correct=gate["results"]["selected"]["correct"],
        gate_total=gate["results"]["selected"]["questions"],
        per_regime_screen=passed,
    )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--prepared", type=Path, default=ROOT / "artifacts/arithmetic-repair-v1/data-v2"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regenerate", action="store_true")
    a = parser.parse_args()
    audit(a.archive, a.model, a.prepared, a.output, a.regenerate)
