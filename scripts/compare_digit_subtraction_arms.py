"""Compare audited digit/control runs on the original shared development cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_scratch.data.datasets import file_sha256
from llm_scratch.data.tokenizer import ByteBPETokenizer
from llm_scratch.digit_subtraction.data import Corpus
from llm_scratch.utils.io import write_json

ROOT = Path(__file__).resolve().parents[1]
SHARED_CONFIG = (
    "model",
    "initialization",
    "training",
    "data",
    "runner",
    "reproducibility",
    "evaluation",
    "gate",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def match_configs(digit, control):
    for name in SHARED_CONFIG:
        if digit[name] != control[name]:
            raise ValueError(f"Unmatched experiment setting: {name}")


def index_predictions(predictions, references):
    refs = {r["question_id"] for r in references}
    indexed = {r["question_id"]: r for r in predictions}
    if len(indexed) != len(predictions) or len(refs) != len(references) or indexed.keys() != refs:
        raise ValueError("Compare every shared question exactly once")
    for r in predictions:
        if (
            type(r["correct"]) is not bool
            or type(r["verified"]) is not bool
            or (r["verified"] and not r["correct"])
        ):
            raise ValueError("Invalid discrete correctness flags")
    return indexed


def metric(predictions):
    if not predictions:
        raise ValueError("Cannot compare an empty cohort")
    n = len(predictions)
    correct = sum(r["correct"] for r in predictions)
    verified = sum(r["verified"] for r in predictions)
    return {
        "questions": n,
        "correct": correct,
        "verified": verified,
        "accuracy": correct / n,
        "verified_accuracy": verified / n,
    }


def paired_wins(digit, control, references):
    d, c = (index_predictions(p, references) for p in (digit, control))
    return {
        "questions": len(d),
        "both_correct": sum(d[k]["correct"] and c[k]["correct"] for k in d),
        "digit_only_correct": sum(d[k]["correct"] and not c[k]["correct"] for k in d),
        "control_only_correct": sum(c[k]["correct"] and not d[k]["correct"] for k in d),
        "both_wrong": sum(not d[k]["correct"] and not c[k]["correct"] for k in d),
    }


def factor_table(predictions, references, factor):
    refs = {r["question_id"]: r for r in references}
    return {
        value: {
            label: metric([r for r in ps if refs[r["question_id"]][factor] == value])
            for label, ps in predictions.items()
        }
        for value in sorted({r[factor] for r in references})
    }


def load_review(directory, arm):
    directory = Path(directory)
    receipt = read(directory / "audit.json")
    root = directory / "summary"
    report = read(root / "artifacts/digit_repair_report.json")
    config = read(root / "config.json")
    contract = read(root / "artifacts/training_contract.json")
    metadata = read(root / "metadata.json")
    if (
        receipt["status"] != "user_training_completed_artifact_verified"
        or not receipt["source_recipe_data_and_implementation_verified"]
        or report["arm"] != arm
        or contract["arm"] != arm
        or report["status"] != "completed"
        or receipt["selected_model_sha256"] != report["selected_sha256"]
        or receipt["selected_step"] != report["best"]["step"]
        or receipt["implementation_package_fingerprint"] != metadata["package_source"]["sha256"]
    ):
        raise ValueError("Expected a completed audit for the requested arm")
    return {
        "directory": directory,
        "receipt": receipt,
        "config": config,
        "report": report,
        "contract": contract,
        "metadata": metadata,
        "environment": read(root / "artifacts/environment.json"),
        "kit": read(root / "kit_manifest.json"),
    }


def compare(digit_directory, control_directory, prepared, output, review_date):
    digit, control = (
        load_review(digit_directory, "digit"),
        load_review(control_directory, "control"),
    )
    match_configs(digit["config"], control["config"])
    for field in ("source_sha256", "dataset_fingerprint"):
        if digit["report"][field] != control["report"][field]:
            raise ValueError(f"Unmatched source/data: {field}")
    if digit["kit"] != control["kit"]:
        raise ValueError("The two arms must use the same pinned kit")
    if digit["metadata"]["package_source"] != control["metadata"]["package_source"]:
        raise ValueError("Different executable training implementations")
    if digit["metadata"]["seed"] != control["metadata"]["seed"]:
        raise ValueError("Different initialization seeds")
    for key in (
        "implementation",
        "recipe",
        "evaluation",
        "gate",
        "selection_ids",
        "source_sha256",
        "dataset_fingerprint",
    ):
        if digit["contract"][key] != control["contract"][key]:
            raise ValueError(f"Unmatched training contract: {key}")
    codec = ByteBPETokenizer.load(digit["directory"] / "summary/artifacts/tokenizer")
    if (
        ByteBPETokenizer.load(control["directory"] / "summary/artifacts/tokenizer").fingerprint
        != codec.fingerprint
    ):
        raise ValueError("Different tokenizers")
    corpora = {k: Corpus(prepared, k, codec) for k in ("gate", "offset_gate")}
    if any(
        c.meta["fingerprint"] != digit["report"]["dataset_fingerprint"] for c in corpora.values()
    ):
        raise ValueError("Prepared dataset differs from the audited runs")
    references = {k: c.examples for k, c in corpora.items()}
    predictions, source_matches = {}, {}
    for cohort, filename in (("gate", "gate"), ("offset_gate", "offset")):
        roots = {
            label: run["directory"] / "summary/artifacts"
            for label, run in (("digit", digit), ("control", control))
        }
        ps = {label: rows(root / f"{filename}-selected.jsonl") for label, root in roots.items()}
        old = {label: rows(root / f"{filename}-baseline.jsonl") for label, root in roots.items()}
        for p in (*ps.values(), *old.values()):
            index_predictions(p, references[cohort])
        old_d, old_c = (index_predictions(old[k], references[cohort]) for k in ("digit", "control"))
        exact = sum(old_d[k]["generated_ids"] == old_c[k]["generated_ids"] for k in old_d)
        if exact != len(old_d):
            raise ValueError(
                "Source generation differs between the two runs; investigate before matching"
            )
        source_matches[cohort] = {"questions": len(old_d), "exact_generated_ids": exact}
        predictions[cohort] = {"source": old["digit"], **ps}
    tables = {k: {label: metric(p) for label, p in ps.items()} for k, ps in predictions.items()}
    tables["by_regime"] = factor_table(predictions["gate"], references["gate"], "regime")
    tables["by_template"] = factor_table(predictions["gate"], references["gate"], "template")
    tables["by_operator"] = factor_table(predictions["gate"], references["gate"], "operator")
    tables["by_offset_view"] = factor_table(
        predictions["offset_gate"], references["offset_gate"], "probe_view"
    )
    runtime_differences = {
        key: {"digit": digit["environment"][key], "control": control["environment"][key]}
        for key in ("python", "pytorch_version", "cuda_version", "numpy_version", "selected_device")
        if digit["environment"][key] != control["environment"][key]
    }
    for key in ("name", "compute_capability"):
        if digit["environment"]["gpus"][0][key] != control["environment"]["gpus"][0][key]:
            runtime_differences["gpu_" + key] = {
                label: run["environment"]["gpus"][0][key]
                for label, run in (("digit", digit), ("control", control))
            }
    costs = {
        label: {
            "updates": run["receipt"]["updates"],
            "selected_step": run["receipt"]["selected_step"],
            "target_tokens": run["receipt"]["target_tokens_optimized"],
            "run_elapsed_seconds": run["receipt"]["run_elapsed_seconds"],
            "precision": run["receipt"]["precision"],
        }
        for label, run in (("digit", digit), ("control", control))
    }
    comparisons = {
        k: paired_wins(ps["digit"], ps["control"], references[k]) for k, ps in predictions.items()
    }
    result = {
        "schema_version": 1,
        "date": review_date,
        "timezone": "Asia/Bangkok",
        "scope": "single_seed_update_matched_development_comparison",
        "comparison_script_sha256": file_sha256(Path(__file__)),
        "source_checkpoint_sha256": digit["report"]["source_sha256"],
        "dataset_fingerprint": digit["report"]["dataset_fingerprint"],
        "implementation_package_fingerprint": digit["receipt"][
            "implementation_package_fingerprint"
        ],
        "tables": tables,
        "paired_digit_vs_control": comparisons,
        "source_generation_matches": source_matches,
        "training_costs": costs,
        "digit_to_control_target_token_ratio": costs["digit"]["target_tokens"]
        / costs["control"]["target_tokens"],
        "runtime_differences": runtime_differences,
        "per_regime_screen_passed": {
            label: run["report"]["gate"]["per_regime_screen_passed"]
            for label, run in (("digit", digit), ("control", control))
        },
        "shared_settings_verified": True,
        "equal_compute_or_target_tokens": False,
        "checkpoint_or_budget_changed_after_gates": False,
        "reserved_confidence_payloads_opened": False,
        "new_training": False,
        "limits": [
            "One seed; shared fact groups and offset views are not independent replications.",
            "Equal updates are not equal target tokens or compute; no equal-compute causal claim.",
            (
                "Known development cohorts with documented primitive overlap; "
                "no held-out confidence efficacy."
            ),
        ],
        "input_hashes": {
            str(p): file_sha256(p)
            for run in (digit, control)
            for p in [
                run["directory"] / "audit.json",
                run["directory"] / "summary/config.json",
                run["directory"] / "summary/metadata.json",
                run["directory"] / "summary/kit_manifest.json",
                run["directory"] / "summary/artifacts/environment.json",
                run["directory"] / "summary/artifacts/digit_repair_report.json",
                run["directory"] / "summary/artifacts/training_contract.json",
                *sorted((run["directory"] / "summary/artifacts/tokenizer").glob("*.json")),
                *sorted((run["directory"] / "summary/artifacts").glob("*-*.jsonl")),
            ]
        },
    }
    result["input_hashes"].update(
        {
            str(p): file_sha256(p)
            for p in (
                Path(prepared) / "manifest.json",
                Path(prepared) / "gate.jsonl",
                Path(prepared) / "offset_gate.jsonl",
            )
        }
    )
    write_json(output, result)
    print(
        json.dumps(
            {
                "event": "matched_control_comparison_verified",
                "output": str(output),
                "gate": tables["gate"],
                "offset_gate": tables["offset_gate"],
            }
        ),
        flush=True,
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("digit-audit", "control-audit", "prepared", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--review-date", required=True)
    a = p.parse_args()
    compare(a.digit_audit, a.control_audit, a.prepared, a.output, a.review_date)
