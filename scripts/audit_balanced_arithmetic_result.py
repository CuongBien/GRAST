"""Audit downloaded balanced-arithmetic results and independently regenerate predictions."""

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

from llm_scratch.balanced_arithmetic.data import Corpus
from llm_scratch.balanced_arithmetic.runner import audit_parts, rank, score
from llm_scratch.curriculum.evaluation import generate_validation, load_selected
from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import steps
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


def gate_config_is_fp32(config):
    return config["evaluation"]["precision"] == "float32"


def gate_hashes_match_report(report, gate):
    for label, digest in (
        ("baseline", report["source_sha256"]),
        ("selected", report["selected_sha256"]),
    ):
        if (
            gate["results"][label]["checkpoint_sha256"] != digest
            or gate["fresh_offset"][label]["summary"]["checkpoint_sha256"] != digest
        ):
            return False
    return True


def paired_changes(baseline, selected):
    old = {r["question_id"]: r for r in baseline}
    new = {r["question_id"]: r for r in selected}
    assert len(old) == len(baseline) == len(new) == len(selected) and old.keys() == new.keys()
    names = {
        (False, False): "both_wrong",
        (False, True): "newly_correct",
        (True, False): "regressed",
        (True, True): "both_correct",
    }
    counts = Counter(names[(old[k]["correct"], new[k]["correct"])] for k in old)
    return {v: counts[v] for v in names.values()}


def column_analysis(predictions, references):
    """Localize the first visible column mismatch; this is not internal-causality evidence."""
    refs = {r["question_id"]: r for r in references}
    first, mismatches = Counter(), Counter()
    traced = correct = total = 0
    for p in predictions:
        ref = refs[p["question_id"]]
        if ref["operator"] != "-":
            continue
        total += 1
        a, b = ref["operands"]
        s = steps(a, b)
        u, t = s["units"], s["tens"]
        text = p["generated_text"]
        header = re.search(r"S\s*=\s*([+-]);\s*H\s*=\s*(\d+);\s*L\s*=\s*(\d+)\.", text)
        if header is None:
            first["one_line_or_missing_column_trace"] += 1
            continue
        traced += 1
        correct += p["correct"]
        checks = {
            "sign_and_order": header.groups()
            == ("-" if s["negative"] else "+", str(s["high"]), str(s["low"]))
        }
        patterns = {
            "units": (
                r"B1\s*=\s*(\d);\s*U\s*=\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d)\s*=\s*(\d)\.",
                (u["borrow"], u["augmented"], u["right"], 0, u["digit"]),
            ),
            "tens": (
                r"B2\s*=\s*(\d);\s*T\s*=\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d)\s*=\s*(\d)\.",
                (t["borrow"], t["augmented"], t["right"], t["incoming"], t["digit"]),
            ),
            "hundreds": (
                r"C\s*=\s*(\d)\s*-\s*(\d)\s*-\s*(\d)\s*=\s*(\d)\.",
                (s["high"] // 100, s["low"] // 100, t["borrow"], s["hundreds"]),
            ),
            "recomposition": (
                r"Digits\s*=\s*(\d)\s+(\d)\s+(\d);\s*V\s*=\s*(\d+)\.",
                (s["hundreds"], t["digit"], u["digit"], s["magnitude"]),
            ),
            "final_equation": (r"R1\s*=\s*(\d+)\s*-\s*(\d+)\s*=\s*(-?\d+)\.", (a, b, a - b)),
        }
        for name, (pattern, expected) in patterns.items():
            match = re.search(pattern, text)
            checks[name] = match is not None and tuple(map(int, match.groups())) == expected
        checks["native_final"] = p["correct"]
        failures = [name for name, ok in checks.items() if not ok]
        first[failures[0] if failures else "all_visible_fields_correct"] += 1
        mismatches.update(failures)
    return {
        "subtraction_questions": total,
        "column_traces": traced,
        "correct_finals_with_column_trace": correct,
        "first_visible_mismatch": dict(first),
        "all_stage_mismatches_among_column_traces": dict(mismatches),
        "limit": (
            "Reference-aligned visible output analysis; "
            "not internal causality or independent probes."
        ),
    }


def validate_arm(report, contract, arm):
    if (
        arm != "balanced"
        or report.get("arm") != arm
        or contract.get("arm") != arm
        or contract.get("kind") != "balanced-arithmetic-v1"
    ):
        raise ValueError("Result and checkpoint contract must match the requested arm")


def offset_counts(scored, references):
    refs = {r["question_id"]: r for r in references}
    return {
        op: {
            view: sum(
                r["correct"]
                for r in scored
                if refs[r["question_id"]]["operator"] == op
                and refs[r["question_id"]]["probe_view"] == view
            )
            for view in ("nn", "hh", "hn", "nh")
        }
        for op in ("+", "-")
    }


def verify_operator_exposure(history, events, corpus, *, require_complete):
    windows = [e for e in events if e.get("event") == "data_window_committed"]
    indexed = {e["attempt"]: e for e in windows}
    if len(indexed) != len(windows) or set(indexed) - {r["attempt"] for r in history}:
        raise ValueError("Duplicate or unknown consumed-window attempts")
    if require_complete and len(indexed) != len(history):
        raise ValueError("Missing consumed windows for an uninterrupted run")
    cache = [(r["operator"], sum(v != -100 for v in r["labels"])) for r in corpus.examples]
    totals = {op: 0 for op in ("+", "-")}
    covered = 0
    for r in history:
        reported = r.get("target_tokens_by_operator", {})
        if (
            set(reported) != {"+", "-"}
            or any(type(v) is not int or v < 0 for v in reported.values())
            or sum(reported.values()) != r["loss_tokens"]
        ):
            raise ValueError("Invalid per-operator history accounting")
        if r["attempt"] in indexed:
            event = indexed[r["attempt"]]
            if event["step"] != r["step"] or event["batch_sha256"] != r["batch_sha256"]:
                raise ValueError("Consumed-window identity differs from checkpoint-owned history")
            counts = {op: 0 for op in ("+", "-")}
            for batch in event["block_indices"]:
                for i in batch:
                    if type(i) is not int or not 0 <= i < len(cache):
                        raise ValueError("Consumed index outside the prepared corpus")
                    op, n = cache[i]
                    counts[op] += n
            if counts != reported:
                raise ValueError("Operator counts do not match independently reconstructed labels")
            covered += 1
        if not r["skipped"]:
            for op, n in reported.items():
                totals[op] += n
    return {
        "attempts": len(history),
        "windows_reconstructed": covered,
        "windows_absent_from_exported_log": len(history) - covered,
        "optimized_tokens_by_operator": totals,
        "addition_share": totals["+"] / sum(totals.values()),
    }


def audit(
    archive, model_path, prepared, output, regenerate, *, arm="balanced", review_date="2026-12-04"
):
    import torch

    datetime.strptime(review_date, "%Y-%m-%d")
    if arm != "balanced":
        raise ValueError("Expected balanced arm")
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
    report, config = read(art / "balanced_report.json"), read(extracted / "config.json")
    contract, history = read(art / "training_contract.json"), read(art / "history.json")
    metadata, kit = read(extracted / "metadata.json"), read(extracted / "kit_manifest.json")
    lifecycle = read(extracted / "run.json")
    expected = read(ROOT / "experiments/balanced_arithmetic_validation_20261204.json")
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
    original = load_recipe(ROOT / "configs/training/balanced_arithmetic.toml").data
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
    offset_predictions = {}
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
        offset_stored = [
            json.loads(s)
            for s in (art / f"offset-{name}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        offset_scored, offset_stats = score(offset_stored, parts["offset_gate"].examples, codec)
        assert canonical_json(offset_scored) == canonical_json(offset_stored)
        equivalent(
            offset_stats,
            {
                k: v
                for k, v in gate["fresh_offset"][name]["summary"].items()
                if k != "checkpoint_sha256"
            },
            f"offset/{name}",
            roundoff,
        )
        assert (
            offset_counts(offset_scored, parts["offset_gate"].examples)
            == gate["fresh_offset"][name]["correct_by_operator_and_view"]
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
        if k.startswith("heldout_")
    )
    assert heldout_passed == gate["heldout_wording_screen_passed"]
    assert (passed and heldout_passed) == gate["joint_screen_passed"]
    for kind in ("seen", "heldout"):
        metrics = [
            v
            for k, v in gate["results"]["selected"]["by_template"].items()
            if k.startswith("heldout_") == (kind == "heldout")
        ]
        actual = sum(v["correct"] * v["questions"] for v in metrics) / sum(
            v["questions"] for v in metrics
        )
        equivalent(actual, gate[kind + "_wording_accuracy"], kind + "_wording_accuracy", roundoff)
    events = [
        json.loads(s)
        for s in (extracted / "logs/events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    exposure = verify_operator_exposure(
        train, events, parts["train"], require_complete=config["execution"]["resume"] is None
    )

    emit("archive_scoring_verified", predictions=scored_count, selected_step=winner["step"])
    local = {}
    if regenerate:
        seed_everything(42, deterministic=True, num_threads=1)
        assert torch.cuda.is_available()
        for label, path, names in (
            ("selected", model_path, ("selection", "gate", "offset_gate")),
            (
                "baseline",
                ROOT
                / "artifacts/checkpoints/digit-subtraction-2000-selected-2000/selected_model.pt",
                ("gate", "offset_gate"),
            ),
        ):
            expected_sha = (
                report["source_sha256"] if label == "baseline" else report["selected_sha256"]
            )
            evaluated, _ = load_selected(path, codec, expected_sha)
            evaluated.to(device="cuda", dtype=torch.float32).eval()
            for name in names:
                predictions = generate_validation(
                    evaluated, codec, parts[name].examples, config["evaluation"], emit
                )
                scored, summary = score(predictions, parts[name].examples, codec)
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
        "column_trace_analysis": column_analysis(
            gate_predictions["selected"], parts["gate"].examples
        ),
        "offset_column_trace_analysis": column_analysis(
            offset_predictions["selected"], parts["offset_gate"].examples
        ),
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
        "balanced_result_verified",
        arm=arm,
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
        "--prepared", type=Path, default=ROOT / "artifacts/balanced-arithmetic-v1/data-final"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--arm", choices=("balanced",), default="balanced")
    parser.add_argument(
        "--review-date",
        default="2026-12-04",
        help="Local review date YYYY-MM-DD; default preserves the original balanced audit",
    )
    a = parser.parse_args()
    audit(
        a.archive, a.model, a.prepared, a.output, a.regenerate, arm=a.arm, review_date=a.review_date
    )
